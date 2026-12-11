"""The deterministic stand-ins for the gateway and the semantic service.

Both servers speak the real protocol of the production client, so the
code under test is the production code: the same request is built, the
same body is sent, the same answer is parsed.

The answers are computed from the request, not replayed from a
transcript: a formalisation answer is derived from the original text of
the clause that the prompt carries, and it quotes that text, so the
compiler accepts it and the evidence really resolves back into the
source.
"""
from __future__ import annotations

import gzip
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

#: The marker that separates the original text in the prompt.
_ORIGINAL_RE = re.compile(r"original_text:\n(.*?)\n\n", re.DOTALL)


def _original_text(prompt: str) -> str:
    """The original text of the clause, read out of the prompt."""
    match = _ORIGINAL_RE.search(prompt or "")
    if match:
        return match.group(1).strip()
    return (prompt or "").strip()


def _quote(text: str, fallback: str = "条款") -> str:
    """A quote that really exists in the text."""
    for line in (text or "").splitlines():
        stripped = line.strip()
        stripped = stripped.lstrip("#").strip()
        if len(stripped) >= 4:
            return stripped[:60]
    return fallback


def formalisation_answer(prompt: str, role: str) -> dict:
    """A valid formalisation answer for one clause.

    The answer declares one entity type and one obligation over it, and
    it quotes the original text, so that the compiler produces a bundle
    with a real backlink instead of a bundle that fails the checks.
    """
    text = _original_text(prompt)
    quote = _quote(text)
    name = (quote or "对象")[:20]
    suffix = "" if role == "A" else "B"
    return {
        "status": "complete",
        "concepts": [
            {
                "id": "c0",
                "kind": "entity_type",
                "name": name + suffix,
                "definition": "本条涉及的" + name + "。",
                "signature": {
                    "params": [{"name": "x", "type": "entity_type"}],
                    "returns": "bool",
                },
                "scope": "",
                "aliases": [],
                "evidence": [{"quote": quote}],
                "unresolved": [],
            },
            {
                "id": "c1",
                "kind": "action",
                "name": "履行" + name + suffix,
                "definition": "按照本条的规定履行" + name + "。",
                "signature": {
                    "params": [{"name": "x", "type": "entity_type"}],
                    "returns": "bool",
                },
                "scope": "",
                "aliases": [],
                "evidence": [{"quote": quote}],
                "unresolved": [],
            },
        ],
        "rules": [
            {
                "id": "r0",
                "kind": "norm",
                "modality": "O",
                "name": "应当履行" + name + suffix,
                "binders": [{"name": "x", "type": "entity_type", "concept": "c0", "quantification": "arbitrary"}],
                "formula": {
                    "op": "implies",
                    "args": [
                        {"op": "lit", "value": True, "type": "bool"},
                        {
                            "op": "apply",
                            "symbol": "c1",
                            "args": [{"op": "var", "name": "x"}],
                        },
                    ],
                },
                "activation": {"op": "lit", "value": True, "type": "bool"},
                "condition": None,
                "consequent": {
                    "op": "apply",
                    "symbol": "c1",
                    "args": [{"op": "var", "name": "x"}],
                },
                "exceptions": [],
                "validity": "",
                "unresolved": [],
                "evidence": [{"quote": quote}],
            }
        ],
        "unresolved": [],
    }


def judge_answer(prompt: str) -> dict:
    """A judge answer that keeps every pair apart.

    The judgement says that the candidates are related but not
    equivalent, so the reconciliation keeps the symbols apart and
    records a pending semantic.
    """
    payload = json.loads(prompt.split("\n", 1)[1])
    pairs = []
    for left, right in payload["candidate_pairs"]:
        pairs.append(
            {
                "a": left,
                "b": right,
                "relation": "related",
                "direction": "na",
                "guard": "",
                "argument_mapping": {},
                "canonical_name": "",
                "canonical_definition": "",
                "evidence_quote": "",
                "reason": "the two symbols are related but not equivalent",
                "confidence": "low",
            }
        )
    return {"pairs": pairs, "no_match": []}


def diagnosis_answer(prompt: str) -> dict:
    """A diagnosis that keeps the difference as a finding.

    The diagnosis of the engineering test says that the difference is a
    real one, so the optimiser keeps it and the run ends with a finding
    rather than with an invented revision.
    """
    return {
        "classification": "real_difference",
        "reason": "内规与外规在该情形下确实存在制度差异，保留为发现。",
        "evidence_quotes": [],
        "affected_rule_ids": [],
        "affected_symbol_ids": [],
        "operations": [],
        "confidence": "medium",
        "needs_user_confirmation": False,
    }


def _chat_answer(messages: list) -> dict:
    """The answer of the fake gateway, chosen by the system prompt."""
    system = ""
    user = ""
    for message in messages or []:
        if message.get("role") == "system":
            system = str(message.get("content") or "")
        elif message.get("role") == "user":
            user = str(message.get("content") or "")
    if "关系判定器" in system:
        payload = judge_answer(user)
    elif "语义诊断器" in system:
        payload = diagnosis_answer(user)
    else:
        clause_prompt = next(message["content"] for message in reversed(messages) if message["role"] == "user" and "original_text:" in message["content"])
        payload = formalisation_answer(clause_prompt, "A")
    return payload


class _Handler(BaseHTTPRequestHandler):
    """The handler of both servers."""

    server_version = "PolicyComparisonTestService/1.0"

    def log_message(self, fmt, *args):  # noqa: A003 - the base class API
        pass

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802 - the base class API
        if self.path == "/health":
            self._send(200, json.dumps({"status": "ok"}).encode("utf-8"), "application/json")
            return
        self._send(404, b"not found", "text/plain")

    def do_POST(self):  # noqa: N802 - the base class API
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        if self.path.endswith("/chat/completions"):
            try:
                request = json.loads(raw.decode("utf-8"))
            except ValueError:
                self._send(400, b"bad request", "text/plain")
                return
            payload = _chat_answer(request.get("messages") or [])
            answer = json.dumps(
                {
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(payload, ensure_ascii=False),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 16,
                        "completion_tokens": 32,
                        "total_tokens": 48,
                    },
                },
                ensure_ascii=False,
            )
            self._send(200, answer.encode("utf-8"), "application/json")
            return
        if self.path.endswith("/v1/retrieve-rerank"):
            self._send(200, self._retrieve(raw), "application/x-ndjson")
            return
        self._send(404, b"not found", "text/plain")

    @staticmethod
    def _retrieve(raw: bytes) -> bytes:
        """The answer of the fake retrieval service.

        The corpus of the request is a gzip blob of JSON lines; every
        line carries an id, a side and a text.  The service answers with
        one line per (query, document) pair, and the score is a
        deterministic function of the two texts, so the retrieval is
        reproducible and the recall is real.
        """
        rows: list = []
        queries: list = []
        try:
            for part, name in _multipart(raw):
                if name != "corpus":
                    continue
                blob = gzip.decompress(part)
                for line in blob.decode("utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if row.get("side") == "lower":
                        queries.append(row)
                    else:
                        rows.append(row)
        except Exception:  # noqa: BLE001 - a malformed request has no hits
            return b""
        out: list = []
        for query in queries:
            query_tokens = set(_tokens(str(query.get("text") or "")))
            for row in rows:
                tokens = set(_tokens(str(row.get("text") or "")))
                overlap = len(query_tokens & tokens)
                score = 0.0 if not query_tokens else overlap / float(len(query_tokens))
                out.append(
                    json.dumps(
                        {
                            "query_id": query.get("id"),
                            "doc_id": row.get("id"),
                            "rrf": score,
                            "rerank_score": score,
                            "rerank_rank": 0,
                        },
                        ensure_ascii=False,
                    )
                )
        return ("\n".join(out) + ("\n" if out else "")).encode("utf-8")


def _multipart(raw: bytes) -> list:
    """The parts of a multipart body, as (content, name) pairs."""
    marker = b"----policycomparison"
    boundary = raw.find(marker)
    if boundary < 0:
        return []
    start = raw.find(b"\r\n\r\n", boundary)
    if start < 0:
        return []
    headers = raw[boundary:start].decode("utf-8", "replace")
    name = ""
    match = re.search(r'name="([^"]+)"', headers)
    if match:
        name = match.group(1)
    end = raw.find(b"\r\n--", start + 4)
    if end < 0:
        end = len(raw)
    return [(raw[start + 4 : end], name)]


def _tokens(text: str) -> list:
    """The character bigrams of a text, for a deterministic overlap."""
    cleaned = "".join(text.split())
    if len(cleaned) < 2:
        return [cleaned] if cleaned else []
    return [cleaned[i : i + 2] for i in range(len(cleaned) - 1)]


class FakeServices:
    """The two servers, started on a free port of the loopback device."""

    def __init__(self) -> None:
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> str:
        """Start the servers and return the base URL."""
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        host, port = self._server.server_address[:2]
        return "http://" + str(host) + ":" + str(port)

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
