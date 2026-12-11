"""真实语义 Embedding 通道的测试 (Issue #2, R1-01).

要点:

* 语义通道必须与字符 n-gram 哈希基线**分开**: 哈希通道不得冒充语义实验;
* 语义服务不可达时必须显式失败 (`SemanticServiceUnavailable`), 不得静默退化;
* 语义命中必须真的参与候选融合, 而不是被过滤掉;
* 批量召回的键映射必须正确 (服务端返回的是占位 query_id, 不是查询文本)。
"""
from __future__ import annotations

import gzip
import io
import json

import pytest

from policy_comparison.ontology.matcher import retrieve_candidates
from policy_comparison.ontology.semantic_service import (
    RemoteSemanticEncoder,
    SemanticServiceConfig,
    SemanticServiceUnavailable,
    semantic_documents,
    semantic_recall_for_mentions,
)
from policy_comparison.ontology.types import Candidate, MentionProposal, RecallChannel
from policy_comparison.schemas import Concept, ConceptKind, InterpretationStatus, SourceSpan


def _concept(cid: str, name: str, definition: str = "") -> Concept:
    return Concept(
        id=cid,
        kind=ConceptKind.PREDICATE,
        canonical_name=name,
        definition=definition,
        status=InterpretationStatus.VALIDATED,
    )


class _FakeEncoder(RemoteSemanticEncoder):
    """不触网的假编码器: 只验证客户端的键映射与批量逻辑。"""

    def __init__(self, rows: dict[str, list[tuple[str, float]]]) -> None:
        super().__init__(SemanticServiceConfig(endpoint="http://127.0.0.1:1"))
        self._rows = rows
        self.last_documents: list[tuple[str, str]] = []
        self.last_queries: list[str] = []

    def retrieve(self, queries, documents, *, instruction=""):  # type: ignore[override]
        self.last_queries = list(queries)
        self.last_documents = list(documents)
        from policy_comparison.ontology.semantic_service import SemanticHit, SemanticRetrieval

        hits = {
            query: [SemanticHit(doc_id=doc, score=score) for doc, score in pairs]
            for query, pairs in self._rows.items()
        }
        return SemanticRetrieval(hits=hits)


def test_semantic_documents_use_name_aliases_and_definition():
    concept = _concept("C_X", "采购", definition="采购活动的总称")
    concept = concept.model_copy(update={"aliases": ("采购业务",)})
    documents = semantic_documents([concept])
    assert documents == [("C_X", "采购 采购业务 采购活动的总称")]


def test_semantic_recall_maps_query_ids_back_to_query_text():
    """服务端返回的是占位 query_id, 客户端必须还原成查询文本。"""
    encoder = _FakeEncoder({"采购金额": [("AT_AMOUNT", 4.8)]})
    out = semantic_recall_for_mentions(
        encoder, [_concept("AT_AMOUNT", "金额")], ["采购金额"]
    )
    assert out == {"采购金额": [("AT_AMOUNT", 4.8)]}


def test_semantic_recall_uses_one_batch_for_all_mentions():
    """多个提及必须合并成一次远程请求。"""
    encoder = _FakeEncoder({"a": [("C1", 1.0)], "b": [("C2", 2.0)]})
    out = semantic_recall_for_mentions(
        encoder, [_concept("C1", "一"), _concept("C2", "二")], ["a", "b"]
    )
    assert out == {"a": [("C1", 1.0)], "b": [("C2", 2.0)]}
    assert encoder.last_queries == ["a", "b"]


def test_semantic_recall_respects_limit():
    encoder = _FakeEncoder({"q": [("C1", 1.0), ("C2", 2.0), ("C3", 3.0)]})
    out = semantic_recall_for_mentions(
        encoder, [_concept("C1", "一"), _concept("C2", "二"), _concept("C3", "三")],
        ["q"], limit=2,
    )
    assert out == {"q": [("C1", 1.0), ("C2", 2.0)]}


def test_unreachable_service_raises_instead_of_falling_back():
    """语义服务不可达必须抛错, 不得静默退回哈希基线。"""
    encoder = RemoteSemanticEncoder(SemanticServiceConfig(endpoint="http://127.0.0.1:1", timeout=1.0))
    with pytest.raises(SemanticServiceUnavailable):
        encoder.retrieve(["q"], [("C1", "一")])


def _proposal(surface: str) -> MentionProposal:
    return MentionProposal(
        id="m1",
        item_id="I1",
        span=SourceSpan(start=0, end=len(surface)),
        surface=surface,
        context=surface,
        kind=ConceptKind.PREDICATE,
    )


def test_semantic_hits_participate_in_candidate_fusion():
    """语义命中必须真的进入候选表并带上 SEMANTIC 通道标记。"""
    from policy_comparison.schemas import RegistrySnapshot

    snapshot = RegistrySnapshot(revision=1, concepts=(_concept("AT_AMOUNT", "金额"),))
    candidates = retrieve_candidates(
        _proposal("采购金额"),
        snapshot,
        channels=[RecallChannel.SEMANTIC],
        semantic_hits=[("AT_AMOUNT", 4.8)],
    )
    assert [c.concept_id for c in candidates] == ["AT_AMOUNT"]
    assert RecallChannel.SEMANTIC in candidates[0].channels


def test_semantic_channel_is_not_enabled_by_default():
    """默认召回不含语义通道, 保证词法基线不被悄悄改变。"""
    from policy_comparison.schemas import RegistrySnapshot

    snapshot = RegistrySnapshot(revision=1, concepts=(_concept("AT_AMOUNT", "金额"),))
    candidates = retrieve_candidates(
        _proposal("采购金额"),
        snapshot,
        semantic_hits=[("AT_AMOUNT", 4.8)],
    )
    assert all(RecallChannel.SEMANTIC not in c.channels for c in candidates)


def test_hash_baseline_and_semantic_are_separate_channels():
    """哈希基线 (EMBEDDING) 与真实语义 (SEMANTIC) 是两个不同的通道。"""
    assert RecallChannel.EMBEDDING != RecallChannel.SEMANTIC
    assert RecallChannel.embedding_only() == (RecallChannel.EMBEDDING,)
    assert RecallChannel.semantic_only() == (RecallChannel.SEMANTIC,)
    assert RecallChannel.SEMANTIC not in RecallChannel.embedding_only()


def test_service_probe_reports_unavailable_without_raising():
    from policy_comparison.ontology.semantic_service import service_probe

    probe = service_probe(SemanticServiceConfig(endpoint="http://127.0.0.1:1", timeout=1.0))
    assert probe["available"] is False
    assert "Qwen3-Embedding-4B" in probe["model"]