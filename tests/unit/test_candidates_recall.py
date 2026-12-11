"""The regression tests of the global candidate recall (issue #10, C-R1).

Three defects are reproduced here:

* the semantic hits were resolved with chunk.index(doc_id), which looks a
  document id up in a list of texts: the ValueError was swallowed and
  every semantic candidate was lost;
* every query was only scored against the shard it belonged to, so a
  synonym in another shard was never found;
* a document id that was never submitted was dropped silently, and an
  unreachable semantic service was presented as a complete result.

The semantic service is a deterministic stand-in here: it speaks the
protocol of the real one (the same retrieve-and-rerank contract) and
answers with the document ids that were submitted.
"""

from __future__ import annotations

from policy_comparison.canonicalize.candidates import CandidateGenerator
from policy_comparison.core.records import LocalConcept
from policy_comparison.core.types import (
    ConceptKind,
    ExprTypeKind,
    ParamSpec,
    Signature,
    SourceRef,
    SourceSpan,
    ValueType,
)


class FakeSemantic:
    """A deterministic stand-in for the real semantic service."""

    def __init__(
        self,
        *,
        synonyms=None,
        available=True,
        unknown_doc_id=None,
        max_pool=4000,
        max_queries=64,
    ) -> None:
        self.synonyms = dict(synonyms or {})
        self._available = available
        self.unknown_doc_id = unknown_doc_id
        self.max_pool = max_pool
        self.max_queries = max_queries
        self.calls: list = []

    def available(self) -> bool:
        return self._available

    def retrieve(self, queries, documents, *, instruction="") -> dict:
        self.calls.append(
            {"queries": list(queries), "documents": [doc for doc, _ in documents]}
        )
        hits: dict = {}
        for query in queries:
            rows: list = []
            for doc_id, text in documents:
                if text == query:
                    score = 0.99
                elif self.synonyms.get(query) == text or self.synonyms.get(text) == query:
                    score = 0.90
                else:
                    score = 0.0
                if score <= 0.0:
                    continue
                rows.append({"doc_id": doc_id, "score": score, "rank": len(rows) + 1})
            if self.unknown_doc_id:
                rows.append(
                    {
                        "doc_id": self.unknown_doc_id,
                        "score": 0.5,
                        "rank": len(rows) + 1,
                    }
                )
            rows.sort(key=lambda row: (-row["score"], row["doc_id"]))
            hits[query] = rows
        return {"hits": hits, "elapsed_ms": 1.0, "model": "fake"}


def _concept(local_id, name, definition="", aliases=()):
    return LocalConcept(
        local_id=local_id,
        item_id=local_id.split("|")[0],
        role="A",
        name=name,
        kind=ConceptKind.PREDICATE,
        definition=definition,
        signature=Signature(
            params=(
                ParamSpec(name="x", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),
            ),
            returns=ValueType(kind=ExprTypeKind.BOOL),
        ),
        aliases=tuple(aliases),
        source_refs=(
            SourceRef(
                doc_id="d",
                item_id=local_id.split("|")[0],
                quote="原文片段",
                span=SourceSpan(start=0, end=4),
            ),
        ),
    )


def _pairs(result):
    return {
        (entry.local_id, entry.target_local_id)
        for entries in result.candidates.values()
        for entry in entries
    }


def test_a_semantic_hit_is_mapped_onto_the_symbol_it_belongs_to():
    # The service answers with the document id that was submitted.  The
    # old code looked that id up in the list of texts, so the candidate
    # was lost.
    client = FakeSemantic(synonyms={"审批": "批准"})
    generator = CandidateGenerator(
        top_k=8, semantic_top_k=8, pool_size=16, query_batch=8, semantic_client=client
    )
    concepts = [
        _concept("i1|A|c0", "审批", "向上级请示并取得批准"),
        _concept("i2|A|c0", "批准", "上级对申请作出批准"),
    ]
    result = generator.build(concepts)
    pairs = _pairs(result)
    assert ("i1|A|c0", "i2|A|c0") in pairs
    entry = [e for e in result.candidates["i1|A|c0"] if e.target_local_id == "i2|A|c0"]
    assert len(entry) == 1
    assert entry[0].scores.get("semantic_name", 0.0) > 0.0


def test_a_synonym_in_another_shard_is_recalled():
    # The pool is split into shards of two texts.  The synonym of the
    # first text sits in the second shard: the old code compared every
    # chunk only with itself and never found it.
    client = FakeSemantic(synonyms={"审批": "批准"})
    generator = CandidateGenerator(
        top_k=8, semantic_top_k=8, pool_size=2, query_batch=2, semantic_client=client
    )
    concepts = [
        _concept("i1|A|c0", "审批", "向上级请示并取得批准"),
        _concept("i2|A|c0", "无关甲", "完全无关的定义"),
        _concept("i3|A|c0", "无关乙", "另一个无关的定义"),
        _concept("i4|A|c0", "批准", "上级对申请作出批准"),
    ]
    result = generator.build(concepts)
    pairs = _pairs(result)
    assert ("i1|A|c0", "i4|A|c0") in pairs
    # A lexical candidate is insufficient: both directions must carry
    # the semantic score, and each query batch must see both shards.
    for source, target in (("i1|A|c0", "i4|A|c0"), ("i4|A|c0", "i1|A|c0")):
        candidate = next(row for row in result.candidates[source] if row.target_local_id == target)
        assert candidate.scores["semantic_name"] == 0.90
    for offset in (0, 4):
        channel_calls = client.calls[offset:offset + 4]
        assert len(channel_calls) == 4
        assert channel_calls[0]["queries"] == channel_calls[2]["queries"]
        assert channel_calls[1]["queries"] == channel_calls[3]["queries"]
        assert channel_calls[0]["documents"] == channel_calls[1]["documents"] == ["d0", "d1"]
        assert channel_calls[2]["documents"] == channel_calls[3]["documents"] == ["d2", "d3"]


def test_a_document_id_that_was_not_submitted_is_an_error():
    client = FakeSemantic(synonyms={"审批": "批准"}, unknown_doc_id="d999")
    generator = CandidateGenerator(
        top_k=8, semantic_top_k=8, pool_size=16, query_batch=8, semantic_client=client
    )
    concepts = [
        _concept("i1|A|c0", "审批", "向上级请示并取得批准"),
        _concept("i2|A|c0", "批准", "上级对申请作出批准"),
    ]
    result = generator.build(concepts)
    assert result.stats["semantic"]["status"] == "failed"
    assert result.stats["blocked"] is True
    assert result.blockers
    assert "not submitted" in result.stats["semantic"]["reason"]


def test_an_unreachable_semantic_service_is_a_blocker():
    client = FakeSemantic(available=False)
    generator = CandidateGenerator(
        top_k=8, semantic_top_k=8, pool_size=16, query_batch=8, semantic_client=client
    )
    concepts = [
        _concept("i1|A|c0", "申请审批", "向上级请示并取得批准"),
        _concept("i2|A|c0", "申请批准", "上级对申请作出批准"),
    ]
    result = generator.build(concepts)
    assert result.stats["semantic"]["status"] == "unavailable"
    assert result.stats["blocked"] is True
    assert result.blockers
    assert "semantic" in result.blockers[0]
    # the lexical channels did run and they report their real counts
    channels = result.stats["channels"]
    assert channels["lexical_name"]["status"] == "ok"
    assert channels["lexical_name"]["pairs"] > 0
    assert channels["semantic_name"]["status"] == "unavailable"


def test_every_channel_reports_its_real_counts():
    client = FakeSemantic(synonyms={"审批": "批准"})
    generator = CandidateGenerator(
        top_k=8, semantic_top_k=8, pool_size=16, query_batch=8, semantic_client=client
    )
    concepts = [
        _concept("i1|A|c0", "审批", "向上级请示并取得批准"),
        _concept("i2|A|c0", "批准", "上级对申请作出批准"),
    ]
    result = generator.build(concepts)
    channels = result.stats["channels"]
    assert set(channels) == {
        "lexical_name",
        "exact_name",
        "lexical_definition",
        "semantic_name",
        "semantic_definition",
    }
    for name, entry in channels.items():
        assert entry["status"] in ("ok", "empty", "unavailable", "failed")
        assert "pairs" in entry
        assert "queries" in entry
    assert channels["semantic_name"]["pairs"] > 0
    assert channels["semantic_name"]["calls"] == 1
