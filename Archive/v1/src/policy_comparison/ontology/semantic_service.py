"""真实语义 Embedding 服务的客户端 (Issue #2, R1-01).

上一版项目 (decision-study / waigui-agent) 已经在 GPU 服务器上运行了一个真实
语义检索服务:

* 稠密召回模型: **Qwen3-Embedding-4B** (Qwen3-Embedding 系列, 中文制度语料上的
  真实语义向量, 不是词面哈希);
* 重排模型: **bge-reranker-v2-m3** (交叉编码器);
* 端点: `POST /v1/retrieve-rerank` (multipart 上传 gzip 语料, 返回 ndjson 排序结果),
  `GET /health` 做探活。

本模块只负责**传输与协议**, 不复制模型实现: 服务在服务器上跑, 本机通过 SSH
隧道 (`ssh -L 19011:127.0.0.1:18990 -p 20011 lqy@223.71.97.99`) 访问
`http://127.0.0.1:19011`。

**语义通道与词面基线的界线** (R1-01 明确要求):

* `HashingEncoder` (字符 n-gram 哈希) 是**词法基线**, 只能作对照, 不能当作
  真实语义 Embedding 实验结果;
* 本模块提供的 `RemoteSemanticEncoder` 才是真实语义通道: 向量由服务器上的
  Qwen3-Embedding-4B 产生, 重排由 bge-reranker-v2-m3 完成。

服务不可达时必须**显式失败** (抛 `SemanticServiceUnavailable`), 不得静默退化为
哈希向量 —— 否则实验会把"没有语义模型"误报成"语义模型效果差"。
"""
from __future__ import annotations

import gzip
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

#: 服务器上的服务默认端口与 SSH 隧道本地端口
DEFAULT_ENDPOINT = "http://127.0.0.1:19011"

#: 环境变量名 (与上一版项目保持一致)
ENDPOINT_ENV = "RETRIEVER_ENDPOINT"

#: 服务端固定用 lower 一侧做查询 (见 bidir_run.py --query-side lower)
QUERY_SIDE = "lower"
#: 服务端固定用另一侧做候选池
DOC_SIDE = "upper"


class SemanticServiceUnavailable(RuntimeError):
    """真实语义服务不可达。**不得**退化为哈希词法基线。"""


@dataclass
class SemanticServiceConfig:
    """真实语义服务的连接配置。"""

    endpoint: str = DEFAULT_ENDPOINT
    timeout: float = 180.0
    #: 候选池上限 (服务端 topk=50, 这里只是本地保护)
    max_pool: int = 400
    #: 每次请求的最大查询数
    max_queries: int = 64

    @staticmethod
    def from_env() -> "SemanticServiceConfig":
        return SemanticServiceConfig(
            endpoint=(os.environ.get(ENDPOINT_ENV) or DEFAULT_ENDPOINT).rstrip("/"),
        )


@dataclass
class SemanticHit:
    """一条语义召回命中。"""

    doc_id: str
    score: float
    rank: int = 0

    def to_dict(self) -> dict:
        return {"doc_id": self.doc_id, "score": round(self.score, 6), "rank": self.rank}


@dataclass
class SemanticRetrieval:
    """一批查询的语义召回结果。"""

    hits: dict[str, list[SemanticHit]] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    model: str = ""

    def to_dict(self) -> dict:
        return {
            "hits": {k: [h.to_dict() for h in v] for k, v in self.hits.items()},
            "elapsed_ms": round(self.elapsed_ms, 2),
            "model": self.model,
        }


class RemoteSemanticEncoder:
    """通过服务器真实语义服务做 dense 召回 + 交叉编码重排。

    用法与 `HashingEncoder` 的角色相同 (给检索器提供语义通道), 但向量来自
    真实的 Qwen3-Embedding-4B, 而不是字符哈希。
    """

    def __init__(self, config: Optional[SemanticServiceConfig] = None) -> None:
        self.config = config or SemanticServiceConfig.from_env()
        self.calls = 0
        self.failures = 0
        self.last_model = ""

    # -- 探活 ----------------------------------------------------------
    def available(self) -> bool:
        """探活。**不**吞掉错误: 调用方据此决定 BLOCKED 还是继续。"""
        try:
            request = urllib.request.Request(self.config.endpoint + "/health", method="GET")
            with urllib.request.urlopen(request, timeout=min(10.0, self.config.timeout)) as resp:
                return resp.status == 200
        except Exception:  # noqa: BLE001 - 探活失败就是不可用
            return False

    # -- 语义召回 ------------------------------------------------------
    def retrieve(
        self,
        queries: Sequence[str],
        documents: Sequence[tuple[str, str]],
        *,
        instruction: str = "",
    ) -> SemanticRetrieval:
        """对每个查询返回候选文档的语义排序。

        *queries*    -- 查询文本 (逐概念提及)
        *documents*  -- (文档 id, 文档文本) 组成的候选池 (概念名 + 定义)
        """
        if not queries or not documents:
            return SemanticRetrieval()
        started = time.perf_counter()
        payload = self._build_corpus(queries, documents, instruction)
        rows = self._post(payload)
        # 服务端返回的 query_id 是我们上传时的占位 id, 需要映射回查询文本。
        id_to_query = dict(zip(payload["query_ids"], payload["queries"]))
        hits: dict[str, list[SemanticHit]] = {q: [] for q in payload["queries"]}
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
                SemanticHit(doc_id=doc_id, score=float(score), rank=int(row.get("rerank_rank") or 0))
            )
        for values in hits.values():
            values.sort(key=lambda h: (-h.score, h.doc_id))
        self.calls += 1
        return SemanticRetrieval(
            hits=hits,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            model=self.last_model,
        )

    def _build_corpus(
        self,
        queries: Sequence[str],
        documents: Sequence[tuple[str, str]],
        instruction: str,
    ) -> dict:
        """构造服务端需要的语料结构 (gzip ndjson)。"""
        rows: list[dict] = []
        query_ids: list[str] = []
        for index, text in enumerate(queries[: self.config.max_queries]):
            query_id = f"q{index:05d}"
            query_ids.append(query_id)
            rows.append(
                {
                    "id": query_id,
                    "side": QUERY_SIDE,
                    "text": text,
                    "doc_name": f"query-{index}",
                    "node_path": "",
                }
            )
        for doc_id, text in list(documents)[: self.config.max_pool]:
            rows.append(
                {
                    "id": doc_id,
                    "side": DOC_SIDE,
                    "text": text,
                    "doc_name": doc_id,
                    "node_path": "",
                }
            )
        blob = gzip.compress(
            ("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)).encode("utf-8")
        )
        return {
            "rows": rows,
            "blob": blob,
            "query_ids": query_ids,
            "queries": list(queries[: self.config.max_queries]),
            "instruction": instruction,
        }

    def _post(self, payload: dict) -> list[dict]:
        """上传语料并解析 ndjson 结果。"""
        boundary = "----policycomparison" + str(int(time.time() * 1000))
        parts: list[bytes] = []
        parts.append(("--" + boundary + "\r\n").encode("utf-8"))
        parts.append(
            (
                f'Content-Disposition: form-data; name="corpus"; filename="corpus.gz"\r\n'
                "Content-Type: application/gzip\r\n\r\n"
            ).encode("utf-8")
        )
        parts.append(payload["blob"])
        parts.append(("\r\n--" + boundary + "--\r\n").encode("utf-8"))
        body = b"".join(parts)
        request = urllib.request.Request(
            self.config.endpoint + "/v1/retrieve-rerank",
            data=body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)),
            },
            method="POST",
        )
        self.calls += 1
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout) as response:
                raw = response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            self.failures += 1
            detail = ""
            try:
                detail = exc.read()[:300].decode("utf-8", "replace")
            except Exception:  # noqa: BLE001
                pass
            raise SemanticServiceUnavailable(
                f"语义服务返回 HTTP {exc.code}: {detail}"
            ) from exc
        except Exception as exc:  # noqa: BLE001
            self.failures += 1
            raise SemanticServiceUnavailable(
                f"语义服务不可达: {type(exc).__name__}: {exc}"
            ) from exc
        rows: list[dict] = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows


def semantic_documents(concepts) -> list[tuple[str, str]]:
    """把概念集合变成远程语义服务的候选文档池。

    文档文本 = 规范名 + 别名 + 定义, 与 M1 的概念文档口径一致。

    *concepts* 可以是 Concept 对象序列, 也可以是 (id, text) 二元组序列。
    """
    documents: list[tuple[str, str]] = []
    for concept in concepts:
        if isinstance(concept, tuple):
            documents.append((concept[0], concept[1]))
            continue
        parts = [concept.canonical_name, *concept.aliases]
        if concept.definition:
            parts.append(concept.definition)
        text = " ".join(part for part in parts if part)
        documents.append((concept.id, text))
    return documents


def semantic_recall_for_mentions(
    encoder: "RemoteSemanticEncoder",
    concepts,
    surfaces: Sequence[str],
    *,
    limit: int = 8,
) -> dict[str, list[tuple[str, float]]]:
    """对一个批次里的所有提及做一次远程语义召回。

    远程服务一次请求可以带多个查询, 因此必须**批量**调用: 每个提及单独
    往返一次会把延迟与 GPU 占用放大一个数量级。
    """
    if not surfaces:
        return {}
    documents = semantic_documents(concepts)
    if not documents:
        return {}
    result = encoder.retrieve(list(surfaces), documents)
    return {
        surface: [(hit.doc_id, hit.score) for hit in result.hits.get(surface, [])][:limit]
        for surface in surfaces
    }


#: SSH 隧道参数 (服务端语义服务只监听回环, 必须经隧道访问)
SSH_TARGET_ENV = "SEMANTIC_SSH_TARGET"
SSH_PORT_ENV = "SEMANTIC_SSH_PORT"
REMOTE_PORT_ENV = "SEMANTIC_REMOTE_PORT"
DEFAULT_SSH_TARGET = "lqy@223.71.97.99"
DEFAULT_SSH_PORT = 20011
DEFAULT_REMOTE_PORT = 18990

#: 隧道进程 (同一进程内复用, 避免反复握手)
_TUNNEL: Optional[subprocess.Popen] = None


def _tunnel_command(local_port: int, remote_port: int) -> list[str]:
    return [
        "ssh",
        "-N",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=20",
        "-o", "ServerAliveCountMax=9",
        "-L", f"{local_port}:127.0.0.1:{remote_port}",
        "-p", os.environ.get(SSH_PORT_ENV, str(DEFAULT_SSH_PORT)),
        os.environ.get(SSH_TARGET_ENV, DEFAULT_SSH_TARGET),
    ]


def start_tunnel(local_port: int, remote_port: int, timeout: float = 25.0) -> bool:
    """建立 (或复用) 到语义服务的 SSH 隧道, 返回是否可用。

    服务端只监听 127.0.0.1, 必须经隧道访问。隧道进程用
    `start_new_session=True` 脱离本进程组, 因此不会随父进程退出被回收;
    它随本次实验的生命周期存在。
    """
    global _TUNNEL
    if _TUNNEL is not None and _TUNNEL.poll() is None:
        return True
    command = _tunnel_command(local_port, remote_port)
    try:
        _TUNNEL = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    except Exception:  # noqa: BLE001 - 隧道起不来就是不可用
        return False
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _TUNNEL.poll() is not None:
            return False
        try:
            request = urllib.request.Request(
                f"http://127.0.0.1:{local_port}/health", method="GET"
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                if response.status == 200:
                    return True
        except Exception:  # noqa: BLE001 - 还没起来就继续等
            pass
        time.sleep(1.0)
    return False


def ensure_endpoint(
    config: Optional[SemanticServiceConfig] = None,
    *,
    allow_tunnel: bool = True,
) -> tuple[SemanticServiceConfig, dict]:
    """确保语义服务端点可达, 必要时建立 SSH 隧道。

    返回 (config, status)。status 记录服务是否可用、是否由本进程建立的隧道
    以及模型信息, 供实验产物如实记录。
    """
    config = config or SemanticServiceConfig.from_env()
    status: dict = {
        "endpoint": config.endpoint,
        "model": "Qwen3-Embedding-4B + bge-reranker-v2-m3",
        "source": "远程 GPU 服务器 (SSH 隧道)",
    }
    encoder = RemoteSemanticEncoder(config)
    if encoder.available():
        status.update({"available": True, "tunnel": "existing"})
        return config, status
    local_port = config.endpoint.rsplit(":", 1)[-1].split("/")[0]
    if allow_tunnel and local_port.isdigit() and int(local_port) == 19011:
        remote_port = int(os.environ.get(REMOTE_PORT_ENV, str(DEFAULT_REMOTE_PORT)))
        if start_tunnel(int(local_port), remote_port):
            status.update({"available": True, "tunnel": "established"})
            return config, status
        status.update({"available": False, "tunnel": "failed"})
        return config, status
    status.update({"available": False, "tunnel": "not_applicable"})
    return config, status


def service_probe(config: Optional[SemanticServiceConfig] = None) -> dict:
    """探活并返回可审计的服务信息 (供实验产物记录)。"""
    config = config or SemanticServiceConfig.from_env()
    encoder = RemoteSemanticEncoder(config)
    started = time.perf_counter()
    available = encoder.available()
    return {
        "endpoint": config.endpoint,
        "available": available,
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
        "model": "Qwen3-Embedding-4B + bge-reranker-v2-m3",
        "source": "远程 GPU 服务器 (SSH 隧道)",
    }