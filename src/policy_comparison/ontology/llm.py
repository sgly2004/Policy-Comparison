"""Client for the sanctioned 管网 AI gateway (Issue #2 / M1).

The endpoint format is documented in Doc/管网AI接口使用.md:

* GLM      -> https://maas.pipechina.com.cn/openapi/v1/glm-51-pd/chat/completions
              model "glm-pro", key PIPELINE_GLM_PRO_API_KEY
* DeepSeek -> https://maas.pipechina.com.cn/openapi/v1/deepseekv4-flash/chat/completions
              model "deepseek", key PIPELINE_DEEPSEEK_API_KEY

The key is read from the environment (or from the git-ignored .env file) and
is never written to a log, an artefact or an exception message.  When the
gateway cannot be reached the client raises GatewayUnavailable so that the
caller can record an evidenced unresolved reason instead of silently falling
back to a different judge.
"""
from __future__ import annotations

import json
import os
import re
import ssl
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..compiler.backends import post_gateway_json

GLM_URL = "https://maas.pipechina.com.cn/openapi/v1/glm-51-pd/chat/completions"
DEEPSEEK_URL = (
    "https://maas.pipechina.com.cn/openapi/v1/deepseekv4-flash/chat/completions"
)
PROFILES = {
    "glm": {"url": GLM_URL, "model": "glm-pro", "key": "PIPELINE_GLM_PRO_API_KEY"},
    "deepseek": {
        "url": DEEPSEEK_URL,
        "model": "deepseek",
        "key": "PIPELINE_DEEPSEEK_API_KEY",
    },
}

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


_SSL_CONTEXT: ssl.SSLContext | None = None
_SSL_CONTEXT_LOCK = threading.Lock()


def ssl_context() -> ssl.SSLContext:
    """Explicitly select the CA trust store, but **never disable the check**.

    The Python build on this machine ships a CA bundle that lacks the
    DigiCert root the enterprise gateway uses, so a plain request fails with
    CERTIFICATE_VERIFY_FAILED.  The candidates are tried in the order
    certifi -> /etc/ssl/cert.pem; when none of them can be loaded the default
    context is used.  TLS verification is never turned off.

    Same rule as policy_comparison.compiler.backends.ssl_context.

    **The context is created once and reused**: building a fresh SSLContext
    per request makes concurrent handshakes unstable (native segfault under
    memory pressure); one SSLContext per process is the supported OpenSSL
    usage and also avoids reloading the CA bundle on every call.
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
        except Exception:  # noqa: BLE001 - certifi is optional
            pass
        candidates.append("/etc/ssl/cert.pem")
        context: ssl.SSLContext | None = None
        for ca in candidates:
            if ca and os.path.exists(ca):
                try:
                    context = ssl.create_default_context(cafile=ca)
                    break
                except Exception:  # noqa: BLE001 - try the next candidate
                    continue
        if context is None:
            context = ssl.create_default_context()
        _SSL_CONTEXT = context
        return _SSL_CONTEXT


class GatewayUnavailable(RuntimeError):
    """The gateway could not be reached or refused the request."""


@dataclass
class LLMUsage:
    """Token and time accounting of the gateway calls."""

    calls: int = 0
    failures: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict:
        return {
            "calls": self.calls,
            "failures": self.failures,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "seconds": round(self.seconds, 3),
        }


def load_env(path: Path = Path(".env")) -> None:
    """Load the git-ignored .env into the environment (never logs a value)."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, value = stripped.split("=", 1)
        os.environ.setdefault(
            name.strip(), value.strip().strip('"').strip("'")
        )


def parse_json_object(text: str) -> dict:
    """Parse a JSON object out of a model answer."""
    if not text:
        raise ValueError("empty model answer")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = _JSON_BLOCK.search(text)
        if not match:
            raise ValueError("no JSON object in the model answer")
        return json.loads(match.group(0))


EXTRACT_SYSTEM = (
    "你是企业制度条款的语义单元抽取器。只抽取条款中的最小语义单元，"
    "不要抽取整句。每条输出必须给出原文中的连续片段 surface、其在原文中的"
    "字符起止位置 start/end、kind、definition、role、unresolved。"
    "kind 取值必须是 entity_type/role/object_type/action/event/predicate/"
    "attribute/relation/individual 之一。"
    "输出必须符合提供的 JSON Schema，包含 scope 和可确定的类型签名 signature。无法确定的部分写进 unresolved，不要编造。"
)

JUDGE_SYSTEM = (
    "你是业务概念关系判定器。对给定的两个概念，只能给出六种关系之一："
    "equivalent（等价）、subclass（子类）、implies（蕴含）、disjoint（互斥）、"
    "related（相关）、unknown（无法判定）。"
    "等价要求同类型、同参数语义、同作用域或明确限定条件；单向蕴含不等于等价；"
    "同名不同义不得判为等价。必须给出 grounds（区分依据）、"
    "evidence_quote（原文证据）和 counter_examples（反例或区分点）。"
    "只能输出 JSON。"
)


@dataclass
class GatewayClient:
    """A thin, audited client of the OpenAI-style chat endpoint."""

    provider: str = "glm"
    timeout: float = 120.0
    usage: LLMUsage = field(default_factory=LLMUsage)
    _key: Optional[str] = None
    #: the CA bundle that was actually loaded (for the run report)
    ca_bundle: str = ""

    def __post_init__(self) -> None:
        if self.provider not in PROFILES:
            raise ValueError("unknown provider: " + self.provider)
        load_env()
        self._key = os.environ.get(PROFILES[self.provider]["key"], "") or None
        try:
            import certifi

            self.ca_bundle = certifi.where()
        except Exception:  # noqa: BLE001 - certifi is optional
            self.ca_bundle = ""

    @property
    def available(self) -> bool:
        """True when a key is present; it says nothing about reachability."""
        return bool(self._key)

    def _post(self, messages: list[dict], temperature: float = 0.0) -> str:
        if not self._key:
            raise GatewayUnavailable(
                "no API key for provider "
                + self.provider
                + " (environment variable "
                + PROFILES[self.provider]["key"]
                + " is not set)"
            )
        spec = PROFILES[self.provider]
        body = {
            "model": spec["model"],
            "messages": messages,
            "temperature": temperature,
        }
        headers = {
            "Authorization": "Bearer " + self._key,
            "Content-Type": "application/json",
        }
        started = time.perf_counter()
        try:
            raw = post_gateway_json(spec["url"], body, headers, self.timeout, attempts=3)
        except Exception as exc:  # noqa: BLE001 - the network error must be visible
            self.usage.failures += 1
            self.usage.seconds += time.perf_counter() - started
            raise GatewayUnavailable(
                "gateway "
                + spec["url"]
                + " is not reachable: "
                + type(exc).__name__
                + ": "
                + str(exc)[:200]
            ) from exc
        self.usage.seconds += time.perf_counter() - started
        payload = json.loads(raw)
        self.usage.calls += 1
        usage = payload.get("usage") or {}
        self.usage.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.usage.completion_tokens += int(usage.get("completion_tokens") or 0)
        choices = payload.get("choices") or []
        if not choices:
            raise GatewayUnavailable("gateway answer has no choices")
        return str((choices[0].get("message") or {}).get("content") or "")

    # -- high level ------------------------------------------------------
    def extract_mentions(
        self,
        item,
        *,
        chapter_path: Optional[list[str]] = None,
        scope_hint: Optional[str] = None,
        references: Optional[list[str]] = None,
        definitions: Optional[dict] = None,
        reference_items: Optional[dict] = None,
        schema: Optional[dict] = None,
    ) -> dict:
        """Structured extraction of the minimal semantic units of one Item."""
        prompt = {
            "item_id": item.id,
            "chapter_path": chapter_path or [],
            "scope_hint": scope_hint,
            "references": references or [],
            "reference_text": reference_items or {},
            "definitions": definitions or {},
            "item_context": item.context,
            "text": item.text,
            "output_schema": schema,

        }
        answer = self._post(
            [
                {"role": "system", "content": EXTRACT_SYSTEM},
                {
                    "role": "user",
                    "content": "抽取下列条款的最小语义单元：\n"
                    + json.dumps(prompt, ensure_ascii=False),
                },
            ]
        )
        return parse_json_object(answer)

    def judge_relation(
        self,
        lhs,
        rhs,
        *,
        mention=None,
        extra_context: str = "",
    ) -> dict:
        """Six-class relation judgement for a candidate pair."""
        payload = {
            "concept_a": {
                "id": lhs.id,
                "name": lhs.canonical_name,
                "kind": lhs.kind.value,
                "definition": lhs.definition,
                "scope": lhs.scope,
                "aliases": list(lhs.aliases),
                "signature": (
                    lhs.signature.model_dump(mode="json") if lhs.signature else None
                ),
            },
            "concept_b": {
                "id": rhs.id,
                "name": rhs.canonical_name,
                "kind": rhs.kind.value,
                "definition": rhs.definition,
                "scope": rhs.scope,
                "aliases": list(rhs.aliases),
                "signature": (
                    rhs.signature.model_dump(mode="json") if rhs.signature else None
                ),
            },
            "context": {
                "mention_surface": mention.surface if mention else "",
                "mention_context": mention.context if mention else "",
                "extra": extra_context,
            },
        }
        answer = self._post(
            [
                {"role": "system", "content": JUDGE_SYSTEM},
                {
                    "role": "user",
                    "content": "判定下列两个概念的关系：\n"
                    + json.dumps(payload, ensure_ascii=False),
                },
            ]
        )
        return parse_json_object(answer)
