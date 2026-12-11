"""The integration tests of M2: the safe reconciliation."""

from __future__ import annotations

from policy_comparison.canonicalize.candidates import CandidateGenerator, kind_compatible
from policy_comparison.canonicalize.judge import Judgement, RelationJudge
from policy_comparison.canonicalize.reconcile import Reconciler
from policy_comparison.core.records import LocalConcept
from policy_comparison.core.types import ConceptKind, Signature, ParamSpec, ValueType, ExprTypeKind, SourceRef, SourceSpan


def _concept(local_id, name, definition="", kind=ConceptKind.PREDICATE, arity=1, scope=""):
    return LocalConcept(
        local_id=local_id,
        item_id=local_id.split("|")[0],
        role="A",
        name=name,
        kind=kind,
        definition=definition,
        signature=Signature(
            params=tuple(
                ParamSpec(name="x" + str(i), type=ValueType(kind=ExprTypeKind.ENTITY_TYPE))
                for i in range(arity)
            ),
            returns=ValueType(kind=ExprTypeKind.BOOL),
        ),
        scope=scope,
        source_refs=(
            SourceRef(
                doc_id="d",
                item_id="i",
                quote="原文片段",
                span=SourceSpan(start=0, end=4),
            ),
        ),
    )


def _judgement(a, b, relation="equivalent", **kwargs):
    payload = {
        "a": a,
        "b": b,
        "relation": relation,
        "direction": "symmetric",
        "guard": "",
        "argument_mapping": {},
        "canonical_name": "",
        "canonical_definition": "",
        "evidence_quote": "原文片段",
        "reason": "同义",
        "confidence": "high",
        "evidence_verified": True,
        "cluster": "c",
    }
    payload.update(kwargs)
    return Judgement(**payload)


def test_an_unconditional_equivalence_is_merged():
    concepts = {
        "i1|A|c0": _concept("i1|A|c0", "审批"),
        "i2|A|c0": _concept("i2|A|c0", "批准"),
    }
    result = Reconciler().reconcile([_judgement("i1|A|c0", "i2|A|c0")], concepts)
    merged = [m for m in result.local_to_canonical if m.status == "merged"]
    assert len(merged) == 2
    assert merged[0].canonical_id == merged[1].canonical_id


def test_a_same_name_with_a_different_definition_is_not_merged():
    concepts = {
        "i1|A|c0": _concept("i1|A|c0", "审批", "向上级请示审批"),
        "i2|A|c0": _concept("i2|A|c0", "审批", "投标人审批资格"),
    }
    result = Reconciler().reconcile(
        [_judgement("i1|A|c0", "i2|A|c0", relation="related")], concepts
    )
    assert not [m for m in result.local_to_canonical if m.status == "merged"]
    assert result.pending


def test_a_conditional_equivalence_stays_pending():
    concepts = {
        "i1|A|c0": _concept("i1|A|c0", "审批"),
        "i2|A|c0": _concept("i2|A|c0", "批准"),
    }
    result = Reconciler().reconcile(
        [_judgement("i1|A|c0", "i2|A|c0", guard="仅在工程类项目时")], concepts
    )
    assert not [m for m in result.local_to_canonical if m.status == "merged"]
    assert any("guard" in r.get("reason", "") for r in result.rejected)


def test_an_unverified_evidence_is_not_merged():
    concepts = {
        "i1|A|c0": _concept("i1|A|c0", "审批"),
        "i2|A|c0": _concept("i2|A|c0", "批准"),
    }
    result = Reconciler().reconcile(
        [_judgement("i1|A|c0", "i2|A|c0", evidence_verified=False)], concepts
    )
    assert not [m for m in result.local_to_canonical if m.status == "merged"]


def test_the_cluster_conflict_is_refused():
    concepts = {
        "i1|A|c0": _concept("i1|A|c0", "A"),
        "i2|A|c0": _concept("i2|A|c0", "B"),
        "i3|A|c0": _concept("i3|A|c0", "C"),
    }
    judgements = [
        _judgement("i1|A|c0", "i2|A|c0"),
        _judgement("i2|A|c0", "i3|A|c0"),
        _judgement("i1|A|c0", "i3|A|c0", relation="disjoint"),
    ]
    result = Reconciler().reconcile(judgements, concepts)
    assert any("disjoint" in r.get("reason", "") for r in result.rejected)


def test_an_unknown_symbol_is_never_merged():
    concepts = {
        "i1|A|c0": _concept("i1|A|c0", "审批"),
        "i2|A|c0": _concept("i2|A|c0", "审议"),
    }
    result = Reconciler().reconcile(
        [_judgement("i1|A|c0", "i2|A|c0", relation="unknown")], concepts
    )
    assert not [m for m in result.local_to_canonical if m.status == "merged"]


def test_the_kinds_are_filtered():
    # The dangerous case is the same name with a different kind: the pair
    # is always a candidate (V2-C03), and the kind filter has to drop it.
    concepts = {
        "i1|A|c0": _concept("i1|A|c0", "审批", kind=ConceptKind.ACTION),
        "i2|A|c0": _concept("i2|A|c0", "审批", kind=ConceptKind.ATTRIBUTE),
    }
    generator = CandidateGenerator(top_k=8, semantic_client=None)
    result = generator.build(list(concepts.values()))
    assert result.stats["kind_incompatible_pairs"] >= 1
    assert not kind_compatible("action", "attribute")
    # the cross kind pair is never a merge candidate
    for entries in result.candidates.values():
        for entry in entries:
            assert entry.kind_compatible
    pairs = {
        (c.local_id, c.target_local_id)
        for entries in result.candidates.values()
        for c in entries
    }
    assert ("i1|A|c0", "i2|A|c0") not in pairs
    assert ("i2|A|c0", "i1|A|c0") not in pairs
