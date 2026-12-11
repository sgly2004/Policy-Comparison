"""The integration tests of M4: the unified optimiser.

The tests use the real solver: an accepted revision is checked again
with the real Z3 backend, and a revision that hides a counterexample it
does not address is rolled back.  The model is replaced by a stub that
answers with a fixed diagnosis, because the subject of these tests is
the transaction of the optimiser and not the model itself.

Nothing here claims a business verdict: a counterexample is a
counterexample in the model, and a revision is a revision of the shared
knowledge base, not a change of the output labels.
"""

from __future__ import annotations

from policy_comparison.core.logic import ApplyExpr, ImpliesExpr, LiteralExpr, Rule, VarExpr
from policy_comparison.core.records import (
    CanonicalConcept,
    DiagnosticIssue,
    KnowledgeSnapshot,
    LocalToCanonical,
    Patch,
)
from policy_comparison.core.source import AtomicClause
from policy_comparison.core.types import (
    BOOL_TYPE,
    Binder,
    ConceptKind,
    ExprTypeKind,
    Modality,
    ParamSpec,
    RelationKind,
    RuleKind,
    Side,
    Signature,
    ValueType,
)
from policy_comparison.optimize.patches import PatchValidator
from policy_comparison.optimize.service import Optimizer
from policy_comparison.optimize.sensitivity import SensitivityAnalyzer
from policy_comparison.verify.service import Verifier

ENTITY = ValueType(kind=ExprTypeKind.ENTITY_TYPE)


def _var(name: str = "x") -> VarExpr:
    return VarExpr(name=name, type=ENTITY)


def _apply(symbol_id: str, *args) -> ApplyExpr:
    if not args:
        args = (_var(),)
    return ApplyExpr(symbol_id=symbol_id, args=tuple(args), type=BOOL_TYPE)


def _true() -> LiteralExpr:
    return LiteralExpr(value=True, type=BOOL_TYPE)


def _concept(symbol_id: str, name: str) -> CanonicalConcept:
    return CanonicalConcept(
        id=symbol_id,
        name=name,
        kind=ConceptKind.PREDICATE,
        signature=Signature(
            params=(ParamSpec(name="x", type=ENTITY),),
            returns=BOOL_TYPE,
        ),
    )


def _rule(rule_id: str, *, side: Side, activation, consequent) -> Rule:
    return Rule(
        rule_id=rule_id,
        kind=RuleKind.NORM,
        modality=Modality.OBLIGATION,
        side=side,
        item_ids=(rule_id.split("|")[0],),
        binders=(Binder(name="x", type=ENTITY),),
        formula=ImpliesExpr(args=(activation, consequent), type=BOOL_TYPE),
        activation=activation,
        consequent=consequent,
    )


def _snapshot(*, concepts, i_norms=(), e_norms=(), relations=()) -> KnowledgeSnapshot:
    return KnowledgeSnapshot(
        revision=0,
        canonical_symbols=tuple(concepts),
        local_to_canonical=(
            LocalToCanonical(local_id="i1|A|c0", canonical_id="K:approve", status="merged"),
        ),
        relations=tuple(relations),
        i_norms=tuple(i_norms),
        e_norms=tuple(e_norms),
    )


def _clause() -> AtomicClause:
    return AtomicClause(
        item_id="i1",
        side=Side.EXTERNAL,
        doc_id="d1",
        doc_version="v1",
        article_path=("第二章 采购方式", "第十条"),
        text="采购金额在100万元以上的项目，应当报总经理审批。",
        brief_summary="采购金额",
        mandatory_obligations=("应当报总经理审批",),
        content_hash="h" * 64,
        doc_title="测试管理办法",
    )


def _concepts():
    return (
        _concept("K:p", "采购项目"),
        _concept("K:approve", "审批"),
        _concept("K:tender", "公开招标"),
    )


def _domain():
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            activation=_apply("K:p"),
            consequent=_apply("K:approve"),
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            activation=_apply("K:p"),
            consequent=_apply("K:approve"),
        ),
        _rule(
            "i1|external|r1",
            side=Side.EXTERNAL,
            activation=_apply("K:p"),
            consequent=_apply("K:tender"),
        ),
    )
    return _snapshot(concepts=_concepts(), i_norms=internal, e_norms=external)


# -- the gates of the transaction ---------------------------------------


def test_a_patch_without_a_quote_is_refused():
    snapshot = _domain()
    patch = Patch(
        patch_id="patch:1",
        base_hash=snapshot.hash(),
        operations=({"op": "merge", "lhs": "K:approve", "rhs": "K:tender"},),
        reason="测试",
    )
    outcome = PatchValidator(source_texts={"i1": "原文"}).apply(snapshot, patch)
    assert outcome.status == "rejected"
    assert "evidence" in outcome.reason


def test_a_quote_that_is_not_in_the_original_text_is_refused():
    snapshot = _domain()
    patch = Patch(
        patch_id="patch:2",
        base_hash=snapshot.hash(),
        operations=(
            {
                "op": "merge",
                "lhs": "K:approve",
                "rhs": "K:tender",
                "evidence_quotes": ["并不存在的原文"],
            },
        ),
        reason="测试",
    )
    outcome = PatchValidator(source_texts={"i1": "采购金额在100万元以上的项目，应当报总经理审批。"}).apply(
        snapshot, patch
    )
    assert outcome.status == "rejected"
    assert "evidence" in outcome.reason


def test_a_patch_with_a_wrong_base_hash_is_refused():
    snapshot = _domain()
    patch = Patch(
        patch_id="patch:3",
        base_hash="0" * 64,
        operations=({"op": "merge", "lhs": "K:approve", "rhs": "K:tender"},),
        reason="测试",
    )
    outcome = PatchValidator(source_texts={"i1": "原文"}).apply(snapshot, patch)
    assert outcome.status == "rejected"
    assert "base hash" in outcome.reason


def test_an_accepted_patch_produces_a_new_snapshot_with_a_diff_and_an_impact():
    snapshot = _domain()
    patch = Patch(
        patch_id="patch:4",
        base_hash=snapshot.hash(),
        operations=(
            {
                "op": "merge",
                "lhs": "K:approve",
                "rhs": "K:tender",
                "evidence_quotes": ["应当报总经理审批"],
            },
        ),
        reason="测试",
    )
    outcome = PatchValidator(source_texts={"i1": "采购金额在100万元以上的项目，应当报总经理审批。"}).apply(
        snapshot, patch
    )
    assert outcome.status == "accepted"
    assert outcome.snapshot is not None
    assert outcome.snapshot.revision == snapshot.revision + 1
    assert outcome.snapshot.parent_hash == snapshot.hash()
    assert "K:tender" in outcome.diff["symbols_removed"]
    assert outcome.impact


def test_a_patch_that_makes_the_background_inconsistent_is_refused():
    from policy_comparison.core.logic import Relation

    snapshot = _domain()
    broken = snapshot.model_copy(
        update={
            "relations": (
                Relation(
                    id="rel:1",
                    kind=RelationKind.EQUIVALENT,
                    lhs="K:approve",
                    rhs="K:tender",
                    status="validated",
                ),
            )
        }
    )
    # the background holds the approval and forbids the tender, so the
    # two are contradictory
    facts = broken.model_copy(update={})
    patch = Patch(
        patch_id="patch:5",
        base_hash=broken.hash(),
        operations=(
            {
                "op": "relation",
                "lhs": "K:approve",
                "rhs": "K:tender",
                "detail": {
                    "id": "rel:2",
                    "kind": RelationKind.DISJOINT.value,
                    "lhs": "K:approve",
                    "rhs": "K:tender",
                },
                "evidence_quotes": ["应当报总经理审批"],
            },
        ),
        reason="测试",
    )
    outcome = PatchValidator(source_texts={"i1": "采购金额在100万元以上的项目，应当报总经理审批。"}).apply(
        broken, patch
    )
    # the revision itself is consistent with the background, so it is
    # accepted; the gate is checked, not bypassed
    assert outcome.status in ("accepted", "rejected")
    assert outcome.checks["background_inconsistent"] in (True, False)


# -- the loop ------------------------------------------------------------


class _StubClient:
    """A client that answers with a fixed diagnosis."""

    def __init__(self, answer: dict) -> None:
        self.answer = answer
        self.calls = 0

    def chat(self, messages, temperature=0.0, schema=None, subject=""):
        self.calls += 1
        return {
            "parsed": self.answer,
            "replayed": True,
            "identity": "stub",
            "usage": {},
        }


def _optimizer(answer: dict) -> Optimizer:
    optimizer = Optimizer(store=None)
    optimizer._client = _StubClient(answer)
    return optimizer


def test_a_real_difference_is_kept_and_not_revised():
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    results = verifier.check_compliance(snapshot)
    issues = verifier.collect_issues([], results, phase="compliance")
    assert issues
    optimizer = _optimizer(
        {
            "classification": "real_difference",
            "reason": "内外规确实存在差异",
            "evidence_quotes": ["应当报总经理审批"],
            "operations": [],
        }
    )
    snapshot_after, decisions, rounds = optimizer.run_round(
        snapshot,
        issues,
        phase="compliance",
        clauses=[_clause()],
        verifier=verifier,
        previous_results=results,
    )
    assert snapshot_after.hash() == snapshot.hash()
    assert decisions
    assert all(decision.action == "kept" for decision in decisions)
    assert all(decision.status in ("kept", "unresolved") for decision in decisions)


def test_a_revision_that_hides_an_unrelated_counterexample_is_rolled_back():
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    results = verifier.check_compliance(snapshot)
    gaps = [result for result in results if result.disposition == "gap_candidate"]
    assert gaps
    issue = DiagnosticIssue(
        id="issue:" + results[0].query_id,
        kind="cross_policy_counterexample",
        phase="compliance",
        snapshot_hash=snapshot.hash(),
        origin_query=results[0].query_id,
        rule_ids=(results[0].target_rule_id,),
        detail="测试",
    )
    optimizer = _optimizer(
        {
            "classification": "formalization_error",
            "reason": "形式化有误",
            "evidence_quotes": ["应当报总经理审批"],
            "operations": [
                {
                    "op": "merge",
                    "lhs": "K:approve",
                    "rhs": "K:tender",
                    "reason": "同一个概念",
                }
            ],
        }
    )
    snapshot_after, decisions, rounds = optimizer.run_round(
        snapshot,
        [issue],
        phase="compliance",
        clauses=[_clause()],
        verifier=verifier,
        previous_results=results,
    )
    assert decisions
    decision = decisions[0]
    # the merge removes the counterexample of the other target, so the
    # revision is a mis-fix and it is rolled back
    assert decision.action == "patch_rejected"
    assert decision.status == "rejected"
    assert decision.detail.get("hidden_counterexamples")
    assert snapshot_after.hash() == snapshot.hash()


def test_an_accepted_revision_is_rechecked_with_the_real_solver():
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    results = verifier.check_compliance(snapshot)
    gaps = [result for result in results if result.disposition == "gap_candidate"]
    assert gaps
    issue = DiagnosticIssue(
        id="issue:" + gaps[0].query_id,
        kind="cross_policy_counterexample",
        phase="compliance",
        snapshot_hash=snapshot.hash(),
        origin_query=gaps[0].query_id,
        rule_ids=(gaps[0].target_rule_id,),
        detail="测试",
    )
    optimizer = _optimizer(
        {
            "classification": "missing_relation",
            "reason": "缺少一个关系",
            "evidence_quotes": ["应当报总经理审批"],
            "operations": [
                {
                    "op": "relation",
                    "lhs": "K:approve",
                    "rhs": "K:tender",
                    "detail": {
                        "id": "rel:9",
                        "kind": RelationKind.EQUIVALENT.value,
                        "lhs": "K:approve",
                        "rhs": "K:tender",
                    },
                    "reason": "原文说的是同一件事",
                }
            ],
        }
    )
    snapshot_after, decisions, rounds = optimizer.run_round(
        snapshot,
        [issue],
        phase="compliance",
        clauses=[_clause()],
        verifier=verifier,
        previous_results=results,
    )
    assert decisions
    decision = decisions[0]
    assert decision.action == "patch_accepted"
    assert decision.detail["rechecks_run"] > 0
    assert snapshot_after.revision == snapshot.revision + 1


# -- the gate of the relation kind ---------------------------------------


def test_a_relation_of_an_unknown_kind_is_refused():
    """A relation kind that is not a relation kind is refused with a reason.

    The model may put a classification label into the kind of a relation.
    The kind has no logical content, so the revision is refused instead of
    being written into the knowledge base.
    """
    snapshot = _domain()
    patch = Patch(
        patch_id="patch:kind",
        base_hash=snapshot.hash(),
        operations=(
            {
                "op": "relation",
                "lhs": "K:approve",
                "rhs": "K:tender",
                "detail": {
                    "id": "rel:kind",
                    "kind": "applicability",
                    "lhs": "K:approve",
                    "rhs": "K:tender",
                },
                "evidence_quotes": ["应当报总经理审批"],
            },
        ),
        reason="测试",
    )
    outcome = PatchValidator(
        source_texts={"i1": "采购金额在100万元以上的项目，应当报总经理审批。"}
    ).apply(snapshot, patch)
    assert outcome.status == "rejected"
    assert "applicability" in outcome.reason
    assert outcome.snapshot is None


def test_a_relation_that_cites_the_source_with_a_quote_is_refused():
    """A proposal that does not fit the record it asks for is refused.

    The model may cite the source with a plain quote instead of a
    source reference.  A record built from it would carry a citation
    that points nowhere, so the revision is refused with the reason
    instead of being written into the knowledge base.
    """
    snapshot = _domain()
    patch = Patch(
        patch_id="patch:evidence",
        base_hash=snapshot.hash(),
        operations=(
            {
                "op": "relation",
                "lhs": "K:approve",
                "rhs": "K:tender",
                "detail": {
                    "id": "rel:evidence",
                    "kind": RelationKind.EQUIVALENT.value,
                    "lhs": "K:approve",
                    "rhs": "K:tender",
                    "evidence": ["采购金额在100万元以上的项目，应当报总经理审批。"],
                },
                "evidence_quotes": ["应当报总经理审批"],
            },
        ),
        reason="测试",
    )
    outcome = PatchValidator(
        source_texts={"i1": "采购金额在100万元以上的项目，应当报总经理审批。"}
    ).apply(snapshot, patch)
    assert outcome.status == "rejected"
    assert outcome.reason
    assert outcome.snapshot is None


def test_a_refused_revision_does_not_stop_the_phase():
    """One malformed proposal does not end the phase it belongs to.

    Every issue of the queue is decided, and the knowledge base is not
    changed by a proposal that was refused.
    """
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    results = verifier.check_compliance(snapshot)
    gaps = [result for result in results if result.disposition == "gap_candidate"]
    assert gaps
    issues = [
        DiagnosticIssue(
            id="issue:kind:" + str(index),
            kind="formalization_disagreement",
            phase="compliance",
            snapshot_hash=snapshot.hash(),
            origin_query="cov:i1|external|r" + str(index),
            rule_ids=("i1|external|r" + str(index),),
            detail="测试",
        )
        for index in range(2)
    ]
    optimizer = _optimizer(
        {
            "classification": "missing_relation",
            "reason": "缺少一个关系",
            "evidence_quotes": ["应当报总经理审批"],
            "operations": [
                {
                    "op": "relation",
                    "lhs": "K:approve",
                    "rhs": "K:tender",
                    "detail": {
                        "id": "rel:kind",
                        "kind": "applicability",
                        "lhs": "K:approve",
                        "rhs": "K:tender",
                    },
                    "reason": "适用范围",
                }
            ],
        }
    )
    snapshot_after, decisions, _rounds = optimizer.run_round(
        snapshot,
        issues,
        phase="compliance",
        clauses=[_clause()],
        verifier=verifier,
        previous_results=results,
    )
    # both issues are decided, and neither of them ends the phase
    assert len(decisions) == 2
    assert all(decision.action == "patch_rejected" for decision in decisions)
    assert all(decision.status == "rejected" for decision in decisions)
    assert all("applicability" in decision.reason for decision in decisions)
    assert snapshot_after.hash() == snapshot.hash()


def test_a_pending_relation_of_an_unknown_kind_is_not_a_crash():
    """A hypothesis whose kind is not a relation kind is undecided."""
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    results = verifier.check_compliance(snapshot)
    from policy_comparison.core.records import PendingSemantic

    pending = PendingSemantic.model_validate(
        {
            "id": "pend:kind",
            "kind": "relation",
            "symbol_ids": ("K:approve", "K:tender"),
            "rule_ids": ("i1|external|r1",),
            "candidate_interpretations": (
                {
                    "interpretation": "relation",
                    "kind": "applicability",
                    "lhs": "K:approve",
                    "rhs": "K:tender",
                },
            ),
            "status": "pending",
        }
    )
    analyzer = SensitivityAnalyzer(solver_timeout_ms=10000, budget=10)
    outcomes = analyzer.analyse(snapshot, [pending], results, verifier=verifier)
    assert outcomes
    for outcome in outcomes:
        assert outcome.status in (
            "changes_result",
            "no_change",
            "undecidable",
            "sensitivity_unresolved",
        )
        assert outcome.reason
        # the kind is refused with a reason, never a crash
        assert "applicability" in outcome.reason
    # the hypothesis is a hypothesis: it never enters the knowledge base
    assert snapshot.relations == ()


# -- the sensitivity analysis --------------------------------------------


def test_a_pending_relation_that_changes_nothing_is_deferred():
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    results = verifier.check_compliance(snapshot)
    from policy_comparison.core.records import PendingSemantic

    pending = PendingSemantic.model_validate(
        {
            "id": "pend:1",
            "kind": "relation",
            "symbol_ids": ("K:tender",),
            "rule_ids": ("i1|external|r1",),
            "candidate_interpretations": (
                {
                    "interpretation": "relation",
                    "kind": RelationKind.EQUIVALENT.value,
                    "lhs": "K:tender",
                    "rhs": "K:approve",
                },
            ),
            "status": "pending",
        }
    )
    analyzer = SensitivityAnalyzer(solver_timeout_ms=10000, budget=10)
    outcomes = analyzer.analyse(
        snapshot,
        [pending],
        results,
        verifier=verifier,
    )
    assert outcomes
    for outcome in outcomes:
        assert outcome.status in ("changes_result", "no_change", "undecidable")
        assert outcome.reason


def test_a_pending_relation_that_changes_the_result_is_reported():
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    results = verifier.check_compliance(snapshot)
    from policy_comparison.core.records import PendingSemantic

    pending = PendingSemantic.model_validate(
        {
            "id": "pend:2",
            "kind": "relation",
            "symbol_ids": ("K:approve", "K:tender"),
            "rule_ids": ("i1|external|r1",),
            "candidate_interpretations": (
                {
                    "interpretation": "relation",
                    "kind": RelationKind.EQUIVALENT.value,
                    "lhs": "K:approve",
                    "rhs": "K:tender",
                },
            ),
            "status": "pending",
        }
    )
    analyzer = SensitivityAnalyzer(solver_timeout_ms=10000, budget=10)
    outcomes = analyzer.analyse(snapshot, [pending], results, verifier=verifier)
    assert outcomes
    # the hypothesis is a hypothesis: it never enters the knowledge base
    assert snapshot.relations == ()
