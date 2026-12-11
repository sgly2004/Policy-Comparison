"""模型后端 (Issue #3).

* HttpChatBackend  -- OpenAI 兼容的 chat/completions (管网 GLM / DeepSeek 等)，
  不关闭 TLS 校验，密钥只从环境变量读取，不写日志。
* ScriptedBackend  -- 单元测试用的确定性桩，real=False；实验脚本会拒绝它。

后端必须报告 token 与耗时，实验报告需要这些数字。
"""
from __future__ import annotations

import json
import os
import ssl
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

from .ports import LLMRequest, LLMResponse, LLMUsage


#: 管网网关对单个应用有并行上限 (limitParallel=5)。多个实验脚本同时运行时,
#: 本进程内的并发闸门必须把总量压到上限之下, 否则网关会用
#: 401 "Concurrency limit exceeded" 拒绝请求, 实验结果会被误判成
#: "模型质量差"。这里留一条安全余量。
GATEWAY_MAX_PARALLEL = 4

#: 进程内共享的并发闸门 (跨线程)。
_GATEWAY_SEMAPHORE = threading.BoundedSemaphore(GATEWAY_MAX_PARALLEL)

#: 并发限流时的最大重试次数 (远高于普通瞬时错误)。
CONCURRENCY_RETRY_ATTEMPTS = 8

#: 瞬时连接故障 (SSL EOF / ECONNRESET) 的最大重试次数。
NETWORK_RETRY_ATTEMPTS = 10


def post_gateway_json(
    url: str, body: dict, headers: dict, timeout: float, *, attempts: int = 1,
) -> bytes:
    """Retry narrowly scoped transient errors while keeping TLS verification.

    网关的并发上限用 401 "Concurrency limit exceeded" 表达, 不是鉴权失败。
    因此这里同时做两件事: 用进程内信号量把在途请求压在上限之下, 并对限流
    给予远多于普通瞬时错误的重试次数与更长的退避。
    """
    import http.client

    request = urllib.request.Request(
        url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=headers, method="POST",
    )
    context = ssl_context()
    total_attempts = max(1, int(attempts))
    attempt = 0
    while attempt < total_attempts:
        attempt += 1
        try:
            with _GATEWAY_SEMAPHORE:
                with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
                    return response.read()
        except urllib.error.HTTPError as exc:
            transient = exc.code in {429, 502, 503, 504}
            if exc.code == 401:
                # 管网网关在并发超过 limitParallel 时用 401 回 "Concurrency
                # limit exceeded"。这不是鉴权失败, 而是瞬时限流, 必须重试,
                # 否则整个实验会被误判成"网关不通"。
                try:
                    detail = exc.read()[:400].decode("utf-8", "replace")
                except Exception:  # noqa: BLE001
                    detail = ""
                transient = "Concurrency limit" in detail
                if not transient:
                    raise
                exc.close()
                if attempt >= total_attempts:
                    raise
                total_attempts = max(total_attempts, CONCURRENCY_RETRY_ATTEMPTS)
                time.sleep(min(30.0, 2.0 ** min(attempt, 5)))
                continue
            if not transient or attempt >= total_attempts:
                raise
            exc.close()
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.RemoteDisconnected) as exc:
            reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
            transient = isinstance(reason, (ConnectionError, TimeoutError, ssl.SSLEOFError))
            if not transient:
                raise
            if attempt >= total_attempts:
                raise
            # 网关在持续高压下会直接重置连接 (SSL EOF / ECONNRESET)。这同样是
            # 瞬时故障, 必须给与限流同等的重试次数与更长的退避, 否则整轮
            # 实验会被误判成"模型不可用"。
            total_attempts = max(total_attempts, NETWORK_RETRY_ATTEMPTS)
            time.sleep(min(20.0, 1.5 * (2 ** min(attempt, 4))))
            continue
        time.sleep(2 ** attempt)
    raise ValueError("attempts must be positive")


_SSL_CONTEXT: ssl.SSLContext | None = None
_SSL_CONTEXT_LOCK = threading.Lock()


def ssl_context() -> ssl.SSLContext:
    """显式指定 CA 信任库, 但**不关闭证书校验**。

    本机 Python 发行版自带的 CA bundle 缺少企业网关使用的 DigiCert 根证书,
    直接调用会得到 CERTIFICATE_VERIFY_FAILED。按 certifi -> macOS 系统 bundle
    的顺序挑选可信 CA 文件; 都没有时退回默认上下文。

    **上下文只创建一次并复用**: 每次请求都新建 SSLContext 会在多线程并发
    握手时触发 native 段错误 (E3 臂复现: faulthandler 栈停在
    ``ssl.py`` 的 ``do_handshake``; 单线程调用正常)。一个进程共用同一个
    SSLContext 才是 OpenSSL 支持的用法, 且省掉每请求的 CA 加载开销。

    TLS 校验始终开启, 这里只选信任库, 不改任何校验开关。
    """
    global _SSL_CONTEXT
    if _SSL_CONTEXT is not None:
        return _SSL_CONTEXT
    with _SSL_CONTEXT_LOCK:
        if _SSL_CONTEXT is not None:
            return _SSL_CONTEXT
        candidates: list[str] = []
        try:
            import certifi

            candidates.append(certifi.where())
        except Exception:  # noqa: BLE001 - certifi 可选
            pass
        candidates.append("/etc/ssl/cert.pem")
        context: ssl.SSLContext | None = None
        for ca in candidates:
            if ca and os.path.exists(ca):
                try:
                    context = ssl.create_default_context(cafile=ca)
                    break
                except Exception:  # noqa: BLE001 - 换下一个候选
                    continue
        if context is None:
            context = ssl.create_default_context()
        _SSL_CONTEXT = context
        return _SSL_CONTEXT


def load_dotenv(path: str | Path = ".env") -> None:
    """把 .env 载入 os.environ (不覆盖已有值)。"""
    p = Path(path)
    if not p.is_file():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        value = value.strip().strip('"').strip("'")
        if name and name not in os.environ:
            os.environ[name] = value


class HttpChatBackend:
    """OpenAI 兼容的 HTTP 后端。"""

    real = True

    def __init__(
        self,
        name: str,
        base_url: str,
        model: str,
        api_key: str,
        timeout: float = 120.0,
        extra_headers: Optional[dict[str, str]] = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.extra_headers = extra_headers or {}

    @classmethod
    def from_env(
        cls,
        name: str,
        base_url: str,
        model: str,
        api_key_env: str,
        timeout: float = 120.0,
    ) -> "HttpChatBackend":
        key = os.environ.get(api_key_env, "")
        if not key:
            raise RuntimeError(f"environment variable {api_key_env} is not set")
        return cls(name=name, base_url=base_url, model=model, api_key=key, timeout=timeout)

    def chat(self, request: LLMRequest) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.top_p is not None:
            body["top_p"] = request.top_p
        if request.seed is not None:
            body["seed"] = request.seed
        if request.json_schema is not None:
            body["response_format"] = {
                "type": "json_object",
            }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        headers.update(self.extra_headers)
        started = time.perf_counter()
        try:
            raw = post_gateway_json(
                url, body, headers, self.timeout,
                attempts=3 if request.tag != "gateway-probe" else 1,
            )
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:400].decode("utf-8", "replace")
            raise RuntimeError(f"{self.name} HTTP {exc.code}: {detail}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        data = json.loads(raw.decode("utf-8"))
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"{self.name} returned no choices")
        text = choices[0].get("message", {}).get("content") or ""
        usage_raw = data.get("usage") or {}
        usage = LLMUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
            completion_tokens=int(usage_raw.get("completion_tokens") or 0),
            total_tokens=int(
                usage_raw.get("total_tokens")
                or (int(usage_raw.get("prompt_tokens") or 0) + int(usage_raw.get("completion_tokens") or 0))
            ),
        )
        return LLMResponse(
            text=text,
            model=str(data.get("model") or self.model),
            usage=usage,
            latency_ms=latency_ms,
            raw={"finish_reason": choices[0].get("finish_reason")},
        )


import hashlib

class CachedChatBackend:
    """磁盘缓存包装器: 同一请求体只真正打一次网关 (Issue #3 / R2-02).

    消融实验每个 arm 都会对同一批条款发同样的请求 (E1-E5 各 64 item, 盲测集
    再加五组), 没有缓存时每次重跑都要把全部 token 再烧一遍, 既慢又让
    "重跑" 与 "首次运行" 无法区分。本包装器把响应按
    (backend, model, system, user, schema, 采样参数) 的 SHA-256 落盘, 命中时
    **原样回放**文本与 usage。

    纪律:

    * 缓存只回放**真实后端**的响应; real=False 的桩不缓存也不回放。
    * 回放时 **usage 保持原值**, 因此成本核算仍是真实发生的 token;
      同时在 raw 中标记 ``cached=True``, 实验产物必须单独报告命中数,
      不得把回放当作一次新的模型调用。
    * prompt 版本/温度/模型名任一变化都会换 key, 不会串味。
    """

    def __init__(self, inner, cache_dir: str | Path) -> None:
        self.inner = inner
        self.name = inner.name
        self.model = inner.model
        self.real = getattr(inner, "real", False)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()

    def _key(self, request: LLMRequest) -> str:
        payload = {
            "backend": self.name,
            "model": self.model,
            "system": request.system,
            "user": request.user,
            "json_schema": request.json_schema,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "top_p": request.top_p,
            "seed": request.seed,
            "tag": request.tag,
        }
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def chat(self, request: LLMRequest) -> LLMResponse:
        if not self.real:
            return self.inner.chat(request)
        key = self._key(request)
        path = self.cache_dir / f"{key}.json"
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = None
            if isinstance(data, dict) and "text" in data:
                with self._lock:
                    self.hits += 1
                raw = dict(data.get("raw") or {})
                raw["cached"] = True
                return LLMResponse(
                    text=str(data["text"]),
                    model=str(data.get("model") or self.model),
                    usage=LLMUsage(
                        prompt_tokens=int((data.get("usage") or {}).get("prompt_tokens") or 0),
                        completion_tokens=int((data.get("usage") or {}).get("completion_tokens") or 0),
                        total_tokens=int((data.get("usage") or {}).get("total_tokens") or 0),
                    ),
                    latency_ms=float(data.get("latency_ms") or 0.0),
                    raw=raw,
                )
        response = self.inner.chat(request)
        with self._lock:
            self.misses += 1
        record = {
            "text": response.text,
            "model": response.model,
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            },
            "latency_ms": response.latency_ms,
            "raw": response.raw or {},
            "created_at": time.time(),
        }
        tmp = path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        except OSError:
            pass
        return response

    def stats(self) -> dict:
        return {"cache_hits": self.hits, "cache_misses": self.misses, "cache_dir": str(self.cache_dir)}

class ScriptedBackend:
    """单元测试用的确定性后端。real=False，不得用于实验。"""

    real = False

    def __init__(self, responses: list[str], model: str = "scripted-deterministic") -> None:
        self.name = "scripted"
        self.model = model
        self._responses = list(responses)
        self.calls: list[LLMRequest] = []

    def chat(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        if not self._responses:
            raise RuntimeError("ScriptedBackend exhausted")
        text = self._responses.pop(0)
        return LLMResponse(
            text=text,
            model=self.model,
            usage=LLMUsage(
                prompt_tokens=len(request.user) // 4,
                completion_tokens=len(text) // 4,
                total_tokens=(len(request.user) + len(text)) // 4,
            ),
            latency_ms=1.0,
        )


PIPE_CHINA_GLM = {
    "name": "pipechina-glm",
    "base_url": "https://maas.pipechina.com.cn/openapi/v1/glm-51-pd",
    "model": "glm-pro",
    "api_key_env": "PIPELINE_GLM_PRO_API_KEY",
}

PIPE_CHINA_DEEPSEEK = {
    "name": "pipechina-deepseek",
    "base_url": "https://maas.pipechina.com.cn/openapi/v1/deepseekv4-flash",
    "model": "deepseek",
    "api_key_env": "PIPELINE_DEEPSEEK_API_KEY",
}


def build_pipechina_backends() -> dict[str, HttpChatBackend]:
    """按 Doc/管网AI接口使用.md 构造管网 GLM 与 DeepSeek 后端。"""
    load_dotenv()
    backends = {}
    for spec in (PIPE_CHINA_GLM, PIPE_CHINA_DEEPSEEK):
        key = os.environ.get(spec["api_key_env"], "")
        if not key:
            continue
        backends[spec["name"]] = HttpChatBackend(
            name=spec["name"],
            base_url=spec["base_url"],
            model=spec["model"],
            api_key=key,
        )
    return backends
