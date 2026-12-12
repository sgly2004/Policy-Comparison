"""V2 clients: the real LLM gateway and the real semantic service.

Migrated from the V1 ontology/llm.py and ontology/semantic_service.py
(baseline commit 2030a922b20db3970686a6a176162a719386a08e).  The fixes the
V2 contract asks for:

* every request is recorded with its full identity (provider, model,
  messages, temperature, schema version) so that a cached answer can never
  be mistaken for a fresh one;
* a cached answer is replayed only when the request identity matches
  exactly; the cost accounting keeps "new calls" and "replayed calls"
  apart;
* the semantic service is the real Qwen3-Embedding-4B plus
  bge-reranker-v2-m3 on the GPU server.  When it is unreachable the client
  raises; it never falls back to a character hash, because a hashing
  fallback would turn "no semantic model" into "the semantic model is bad";
* a failure is recorded with its raw error text and never silently
  downgraded.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import ssl
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from ..core.records import canonical_json

GLM_URL = "https://maas.pipechina.com.cn/openapi/v1/glm-51-pd/chat/completions"
DEEPSEEK_URL = (
    "https://maas.pipechina.com.cn/openapi/v1/deepseekv4-flash/chat/completions"
)

#: The endpoint of a provider may be overridden with an environment
#: variable.  The authorised environment uses the enterprise gateway;
#: the engineering tests point the same client at a local server that
#: speaks the same protocol.  The override never changes the request
#: format, so the code under test is the production code.
URL_ENV = {
    "glm": "PIPELINE_GLM_URL",
    "deepseek": "PIPELINE_DEEPSEEK_URL",
}

PROFILES = {
    "glm": {
        "url": GLM_URL,
        "model": "glm-pro",
        "key": "PIPELINE_GLM_PRO_API_KEY",
        # the enterprise gateway accepts at most five concurrent requests
        # for this key; a sixth one is refused with HTTP 401.
        "max_concurrent": 5,
    },
    "deepseek": {
        "url": DEEPSEEK_URL,
        "model": "deepseek",
        "key": "PIPELINE_DEEPSEEK_API_KEY",
        # The limit belongs to the key, not to the provider: the two
        # keys of this deployment carry the same credential, so the
        # gateway refuses the sixth concurrent request with HTTP 401
        # whichever endpoint it is sent to.  Measured on the real
        # formalisation requests: eight concurrent requests all
        # succeed, twelve produce one 401 and sixteen produce three.
        "max_concurrent": 5,
    },
}

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)

_SSL_CONTEXT: Optional[ssl.SSLContext] = None
_SSL_LOCK = threading.Lock()


def ssl_context() -> ssl.SSLContext:
    """One reusable SSL context with the CA bundle the gateway uses.

    TLS verification is never disabled.
    """
    global _SSL_CONTEXT
    if _SSL_CONTEXT is not None:
        return _SSL_CONTEXT
    with _SSL_LOCK:
        if _SSL_CONTEXT is not None:
            return _SSL_CONTEXT
        candidates: list = []
        try:
            import certifi

            candidates.append(certifi.where())
        except Exception:  # noqa: BLE001 - certifi is optional
            pass
        candidates.append("/etc/ssl/cert.pem")
        context = None
        for ca in candidates:
            if ca and os.path.exists(ca):
                try:
                    context = ssl.create_default_context(cafile=ca)
                    break
                except Exception:  # noqa: BLE001
                    continue
        if context is None:
            context = ssl.create_default_context()
        _SSL_CONTEXT = context
        return _SSL_CONTEXT


def load_env(path: Path = Path(".env")) -> None:
    """Load the git-ignored .env into the environment; never log a value."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, value = stripped.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))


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


@dataclass
class Usage:
    """Token and time accounting, split into new and replayed calls."""

    calls: int = 0
    failures: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0
    cached_prompt_tokens: int = 0
    cached_completion_tokens: int = 0

    def to_dict(self) -> dict:
        return {
            "calls": self.calls,
            "failures": self.failures,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "seconds": round(self.seconds, 3),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cached_prompt_tokens": self.cached_prompt_tokens,
            "cached_completion_tokens": self.cached_completion_tokens,
            "cached_total_tokens": self.cached_prompt_tokens + self.cached_completion_tokens,
        }


class GatewayUnavailable(RuntimeError):
    """The gateway could not be reached or refused the request."""


@dataclass
class LLMClient:
    """A thin, audited client of the OpenAI-style chat endpoint.

    The client never hides a failure: when the gateway cannot be reached
    it raises, and the caller records an evidenced unresolved reason.
    """

    provider: str = "glm"
    timeout: float = 180.0
    attempts: int = 3
    cache_dir: str = ""
    store: Any = None
    usage: Usage = field(default_factory=Usage)
    max_concurrent: int = 0
    #: The model name that is really sent.  It comes from the
    #: configuration of the role, so that the configuration and the
    #: request can never disagree.
    model_name: str = ""
    #: The temperature that is really sent when a call does not state one.
    temperature: float = 0.0
    _key: Optional[str] = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _semaphore: Optional[threading.Semaphore] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.provider not in PROFILES:
            raise ValueError("unknown provider: " + self.provider)
        load_env()
        self._key = os.environ.get(PROFILES[self.provider]["key"], "") or None
        if self.cache_dir:
            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        limit = self.max_concurrent or int(PROFILES[self.provider].get("max_concurrent") or 0)
        self._semaphore = threading.Semaphore(limit) if limit > 0 else None

    @property
    def model(self) -> str:
        """The model name that the requests really carry."""
        return self.model_name or PROFILES[self.provider]["model"]

    @property
    def endpoint(self) -> str:
        """The URL of the chat endpoint of this provider."""
        override = os.environ.get(URL_ENV.get(self.provider, ""), "").strip()
        return override or PROFILES[self.provider]["url"]

    @property
    def available(self) -> bool:
        return bool(self._key)

    def request_identity(self, messages: list, temperature: float, schema: str = "") -> str:
        """The identity of a request.

        The identity carries the real model, the real temperature and the
        real messages, so that a cached answer can only ever be replayed
        for the very request that produced it.
        """
        payload = {
            "provider": self.provider,
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "schema": schema,
        }
        # Preserve historical identities for the established enterprise
        # endpoint, but never replay its responses against another URL.
        if self.endpoint != PROFILES[self.provider]["url"]:
            payload["endpoint"] = self.endpoint
        return hashlib.sha256(
            canonical_json(payload).encode("utf-8")
        ).hexdigest()

    def _cache_path(self, identity: str) -> Optional[Path]:
        if not self.cache_dir:
            return None
        return Path(self.cache_dir) / (identity + ".json")

    def chat(
        self,
        messages: list,
        *,
        temperature: Optional[float] = None,
        schema: str = "",
        subject: str = "",
        max_retries: Optional[int] = None,
    ) -> dict:
        """Send a chat request and return the parsed JSON answer.

        The raw request and the raw response are stored through the
        RunStore, so the exact bytes that the model produced survive the
        run.
        """
        if temperature is None:
            temperature = self.temperature
        identity = self.request_identity(messages, temperature, schema)
        cache_path = self._cache_path(identity)
        if cache_path is not None and cache_path.is_file():
            try:
                record = json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                record = None
            if isinstance(record, dict) and "text" in record:
                usage = record.get("usage") or {}
                with self._lock:
                    self.usage.cache_hits += 1
                    self.usage.cached_prompt_tokens += int(usage.get("prompt_tokens") or 0)
                    self.usage.cached_completion_tokens += int(usage.get("completion_tokens") or 0)
                if self.store is not None:
                    self.store.write_request(
                        (subject or identity) + ".replay.json",
                        {"identity": identity, "replayed": True, "record": record},
                    )
                return {
                    "answer": record["text"],
                    "parsed": _safe_parse(record["text"]),
                    "identity": identity,
                    "replayed": True,
                    "usage": usage,
                    "model": record.get("model", self.model),
                }

        spec = PROFILES[self.provider]
        if not self._key:
            raise GatewayUnavailable(
                "no API key for provider "
                + self.provider
                + " (environment variable "
                + spec["key"]
                + " is not set)"
            )
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        headers = {
            "Authorization": "Bearer " + self._key,
            "Content-Type": "application/json",
        }
        retries = self.attempts if max_retries is None else max_retries
        last_error = ""
        started = time.perf_counter()
        for attempt in range(1, retries + 1):
            try:
                if self._semaphore is not None:
                    self._semaphore.acquire()
                try:
                    raw = _post_json(self.endpoint, body, headers, self.timeout)
                finally:
                    if self._semaphore is not None:
                        self._semaphore.release()
                payload = json.loads(raw)
                choices = payload.get("choices") or []
                if not choices:
                    raise GatewayUnavailable("the gateway answer has no choices")
                text = str((choices[0].get("message") or {}).get("content") or "")
                usage = payload.get("usage") or {}
                with self._lock:
                    self.usage.calls += 1
                    self.usage.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                    self.usage.completion_tokens += int(usage.get("completion_tokens") or 0)
                    self.usage.cache_misses += 1
                    self.usage.seconds += time.perf_counter() - started
                if cache_path is not None:
                    record = {
                        "text": text,
                        "usage": {
                            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                            "completion_tokens": int(usage.get("completion_tokens") or 0),
                            "total_tokens": int(usage.get("total_tokens") or 0),
                        },
                        "model": self.model,
                        "created_at": time.time(),
                    }
                    tmp = cache_path.with_suffix(".tmp")
                    tmp.write_text(canonical_json(record), encoding="utf-8")
                    os.replace(tmp, cache_path)
                if self.store is not None:
                    self.store.write_request(
                        (subject or identity) + ".request.json",
                        {
                            "identity": identity,
                            "provider": self.provider,
                            "endpoint": self.endpoint,
                            "model": self.model,
                            "temperature": temperature,
                            "schema": schema,
                            "messages": messages,
                            "response": payload,
                        },
                    )
                return {
                    "answer": text,
                    "parsed": _safe_parse(text),
                    "identity": identity,
                    "replayed": False,
                    "usage": usage,
                    "model": self.model,
                }
            except Exception as exc:  # noqa: BLE001 - the error must be visible
                last_error = type(exc).__name__ + ": " + str(exc)[:400]
                if self.store is not None:
                    self.store.event(
                        "llm.error",
                        subject or identity,
                        {"attempt": attempt, "error": last_error, "identity": identity},
                    )
                if attempt < retries:
                    # the gateway refuses an over-quota request with HTTP 401;
                    # a short pause lets the quota window pass.
                    time.sleep(min(3.0 * attempt, 15.0))
        with self._lock:
            self.usage.failures += 1
            self.usage.seconds += time.perf_counter() - started
        raise GatewayUnavailable(
            "gateway " + self.endpoint + " failed after " + str(retries) + " attempts: " + last_error
        )


def _safe_parse(text: str) -> Optional[dict]:
    try:
        return parse_json_object(text)
    except Exception:  # noqa: BLE001 - a non JSON answer is recorded, not guessed
        return None


def _post_json(url: str, body: dict, headers: dict, timeout: float) -> str:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout, context=ssl_context()) as response:
        return response.read().decode("utf-8", "replace")


# ----------------------------------------------------------- semantic service


class SemanticServiceUnavailable(RuntimeError):
    """The real semantic service is unreachable.  Never fall back to hashing."""


DEFAULT_ENDPOINT = "http://127.0.0.1:19011"
ENDPOINT_ENV = "RETRIEVER_ENDPOINT"


@dataclass
class SemanticClient:
    """The real semantic service: Qwen3-Embedding-4B plus bge-reranker-v2-m3.

    The service is reached through an SSH tunnel to the GPU server.  The
    client speaks its retrieve-and-rerank protocol; it does not reimplement
    the model.
    """

    endpoint: str = ""
    timeout: float = 240.0
    max_pool: int = 400
    max_queries: int = 64
    calls: int = 0
    failures: int = 0
    last_model: str = ""
    store: Any = None

    def __post_init__(self) -> None:
        self.endpoint = (self.endpoint or os.environ.get(ENDPOINT_ENV) or DEFAULT_ENDPOINT).rstrip("/")

    # -- health ---------------------------------------------------------

    def available(self) -> bool:
        """Probe the service.  A false result means the service is down."""
        try:
            request = urllib.request.Request(self.endpoint + "/health", method="GET")
            with urllib.request.urlopen(request, timeout=15, context=ssl_context()) as response:
                return response.status == 200
        except Exception:  # noqa: BLE001
            return False

    def health(self) -> dict:
        started = time.perf_counter()
        ok = self.available()
        return {
            "endpoint": self.endpoint,
            "available": ok,
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "model": "Qwen3-Embedding-4B + bge-reranker-v2-m3",
            "source": "remote GPU server (SSH tunnel)",
        }

    # -- retrieval ------------------------------------------------------

    def retrieve(
        self,
        queries: Sequence[str],
        documents: Sequence,
        *,
        instruction: str = "",
    ) -> dict:
        """Score every query against the candidate pool.

        queries are the query texts; documents are (doc_id, text) pairs.
        The result maps each query text to its ranked candidates.
        """
        if not queries or not documents:
            return {"hits": {}, "elapsed_ms": 0.0, "model": self.last_model}
        started = time.perf_counter()
        payload = self._build_corpus(list(queries), list(documents), instruction)
        rows = self._post(payload)
        id_to_query = dict(zip(payload["query_ids"], payload["queries"]))
        hits: dict = {q: [] for q in payload["queries"]}
        for row in rows:
            query_id = str(row.get("query_id", ""))
            doc_id = str(row.get("doc_id", ""))
            query_text = id_to_query.get(query_id, query_id)
            if query_text not in hits or not doc_id:
                continue
            score = row.get("rerank_score")
            if score is None:
                score = row.get("rrf", 0.0)
            hits[query_text].append(
                {"doc_id": doc_id, "score": float(score), "rank": int(row.get("rerank_rank") or 0)}
            )
        for values in hits.values():
            values.sort(key=lambda hit: (-hit["score"], hit["doc_id"]))
        self.calls += 1
        return {
            "hits": hits,
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "model": self.last_model,
        }

    def _build_corpus(self, queries: list, documents: list, instruction: str) -> dict:
        rows: list = []
        query_ids: list = []
        for index, text in enumerate(queries[: self.max_queries]):
            query_id = "q" + format(index, "05d")
            query_ids.append(query_id)
            rows.append(
                {
                    "id": query_id,
                    "side": "lower",
                    "text": text,
                    "doc_name": "query-" + str(index),
                    "node_path": "",
                }
            )
        for doc_id, text in documents[: self.max_pool]:
            rows.append(
                {
                    "id": doc_id,
                    "side": "upper",
                    "text": text,
                    "doc_name": doc_id,
                    "node_path": "",
                }
            )
        import gzip

        blob = gzip.compress(
            "".join(canonical_json(row) + "\n" for row in rows).encode("utf-8")
        )
        return {
            "rows": rows,
            "blob": blob,
            "query_ids": query_ids,
            "queries": list(queries[: self.max_queries]),
            "instruction": instruction,
        }

    def _post(self, payload: dict) -> list:
        boundary = "----policycomparison" + str(int(time.time() * 1000))
        parts: list = []
        parts.append(("--" + boundary + "\r\n").encode("utf-8"))
        parts.append(
            (
                'Content-Disposition: form-data; name="corpus"; filename="corpus.gz"\r\n'
                "Content-Type: application/gzip\r\n\r\n"
            ).encode("utf-8")
        )
        parts.append(payload["blob"])
        parts.append(("\r\n--" + boundary + "--\r\n").encode("utf-8"))
        body = b"".join(parts)
        request = urllib.request.Request(
            self.endpoint + "/v1/retrieve-rerank",
            data=body,
            headers={
                "Content-Type": "multipart/form-data; boundary=" + boundary,
                "Content-Length": str(len(body)),
            },
            method="POST",
        )
        request_id = hashlib.sha256(canonical_json(payload["rows"]).encode("utf-8")).hexdigest()
        if self.store is not None:
            self.store.write_artifact("semantic", request_id + ".input.json", {
                "endpoint": self.endpoint, "rows": payload["rows"], "channel": payload["instruction"],
            })
        try:
            with urllib.request.urlopen(request, timeout=self.timeout, context=ssl_context()) as response:
                raw = response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            if self.store is not None:
                self.store.event("semantic.error", request_id, {"status": exc.code})
            self.failures += 1
            detail = ""
            try:
                detail = exc.read()[:300].decode("utf-8", "replace")
            except Exception:  # noqa: BLE001
                pass
            raise SemanticServiceUnavailable(
                "the semantic service returned HTTP " + str(exc.code) + ": " + detail
            ) from exc
        except Exception as exc:  # noqa: BLE001
            if self.store is not None:
                self.store.event("semantic.error", request_id, {"error": type(exc).__name__ + ": " + str(exc)})
            self.failures += 1
            raise SemanticServiceUnavailable(
                "the semantic service is unreachable: " + type(exc).__name__ + ": " + str(exc)
            ) from exc
        if self.store is not None:
            self.store.write_artifact("semantic", request_id + ".response.json", {"raw": raw})
        rows: list = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SemanticServiceUnavailable("the semantic service returned malformed NDJSON") from exc
        if not rows:
            raise SemanticServiceUnavailable("the semantic service returned no ranking records")
        return rows


def ensure_semantic_endpoint() -> dict:
    """Make sure the semantic service is reachable, establishing the tunnel.

    The status is recorded in the run manifest so that the report states
    which embedding backend actually produced the vectors.
    """
    client = SemanticClient()
    status = client.health()
    if status["available"]:
        status["tunnel"] = "existing"
        return status
    import subprocess

    local_port = client.endpoint.rsplit(":", 1)[-1].split("/")[0]
    remote_port = int(os.environ.get("SEMANTIC_REMOTE_PORT", "18990"))
    target = os.environ.get("SEMANTIC_SSH_TARGET", "lqy@223.71.97.99")
    port = os.environ.get("SEMANTIC_SSH_PORT", "20011")
    if local_port.isdigit():
        command = [
            "ssh",
            "-N",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=20",
            "-L",
            local_port + ":127.0.0.1:" + str(remote_port),
            "-p",
            port,
            target,
        ]
        try:
            subprocess.Popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        except Exception as exc:  # noqa: BLE001
            status["tunnel"] = "failed: " + str(exc)[:120]
            return status
        deadline = time.time() + 30
        while time.time() < deadline:
            probe = SemanticClient().health()
            if probe["available"]:
                status.update(probe)
                status["tunnel"] = "established"
                return status
            time.sleep(1.0)
    status["tunnel"] = "not_available"
    return status
