"""The regression tests of the M4 defects O-R1 to O-R4.

Every mathematical claim is made with the real Z3 backend.  The model
is replaced by a stub that answers with a fixed diagnosis, because the
subject of these tests is the transaction of the optimiser and not the
model itself.

The tests reproduce the old behaviour first: the sensitivity analysis
drove no decision, the symbols of the queries were the identifiers of
the rules, the trials always asked the compliance questions, a patch
changed the record and not the knowledge, and one evidenced revision
could not repair two false counterexamples.
"""

from __future__ import annotations

import json

import pytest

from policy_comparison.core.logic import (
    AndExpr,
    ApplyExpr,
    CmpExpr,
    ImpliesExpr,
    LiteralExpr,
    NotExpr,
    Rule,
    VarExpr,
)
from policy_comparison.core.records import (
    CanonicalConcept,
    CheckResult,
    DiagnosticIssue,
    KnowledgeSnapshot,
    LocalBundle,
    LocalToCanonical,
    Patch,
    PendingSemantic,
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
from policy_comparison.optimize.sensitivity import (
    SCHEDULE_DEFER,
    SCHEDULE_INVESTIGATE,
    SCHEDULE_UNRESOLVED,
    STATUS_CHANGES,
    STATUS_NO_EFFECT,
    STATUS_UNRESOLVED,
    SensitivityAnalyzer,
)
from policy_comparison.verify.service import Verifier

ENTITY = ValueType(kind=ExprTypeKind.ENTITY_TYPE)

TEXT = "采购金额在100万元以上的项目，应当报总经理审批，也可以公开招标。"

OTHER_TEXT = "供应商应当具备相应资质。"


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


def _rule(rule_id: str, *, side: Side, activation, consequent, modality=Modality.OBLIGATION) -> Rule:
    return Rule(
        rule_id=rule_id,
        kind=RuleKind.NORM,
        modality=modality,
        side=side,
        item_ids=(rule_id.split("|")[0],),
        binders=(Binder(name="x", type=ENTITY),),
        formula=ImpliesExpr(args=(activation, consequent), type=BOOL_TYPE),
        activation=activation,
        consequent=consequent,
    )


def _snapshot(*, concepts, i_norms=(), e_norms=(), relations=(), pending=(), facts=()) -> KnowledgeSnapshot:
    return KnowledgeSnapshot(
        revision=0,
        canonical_symbols=tuple(concepts),
        local_to_canonical=(
            LocalToCanonical(local_id="i1|A|c0", canonical_id="K:approve", status="mapped"),
        ),
        relations=tuple(relations),
        b_facts=tuple(facts),
        pending_semantics=tuple(pending),
        i_norms=tuple(i_norms),
        e_norms=tuple(e_norms),
    )


def _clause(item_id: str = "i1", text: str = TEXT) -> AtomicClause:
    return AtomicClause(
        item_id=item_id,
        side=Side.EXTERNAL,
        doc_id="d1",
        doc_version="v1",
        article_path=("第二章 采购方式", "第十条"),
        text=text,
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
        _concept("K:high", "大额项目"),
        _concept("K:q", "特殊情形"),
        _concept("K:r", "特别批准"),
        _concept("K:s", "中间概念"),
    )


def _domain():
    """The internal system approves, the external system also demands a tender."""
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


def _two_gap_domain():
    """Two external targets that the internal rules do not entail."""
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
        _rule(
            "i1|external|r2",
            side=Side.EXTERNAL,
            activation=_apply("K:p"),
            consequent=_apply("K:r"),
        ),
    )
    return _snapshot(concepts=_concepts(), i_norms=internal, e_norms=external)


def _joint_domain():
    """A target that needs two relations together to be entailed."""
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
            activation=AndExpr(args=(_apply("K:p"), _apply("K:q")), type=BOOL_TYPE),
            consequent=_apply("K:r"),
        ),
    )
    return _snapshot(concepts=_concepts(), i_norms=internal, e_norms=external)


class _StubClient:
    """A client that answers with a fixed diagnosis and records the calls."""

    def __init__(self, answers) -> None:
        self.answers = answers
        self.calls = []

    def chat(self, messages, temperature=0.0, schema=None, subject=""):
        text = messages[-1]["content"]
        payload = json.loads(text.split("诊断下列反例：\n", 1)[-1])
        issue_id = payload["issue"]["id"]
        self.calls.append(issue_id)
        answer = self.answers.get(issue_id, self.answers.get("default"))
        return {"parsed": answer, "replayed": True, "identity": "stub", "usage": {}}


def _optimizer(answers) -> Optimizer:
    optimizer = Optimizer(store=None)
    optimizer._client = _StubClient(answers)
    return optimizer


def _pending(pending_id: str, symbols, interpretations, rules=()) -> PendingSemantic:
    return PendingSemantic.model_validate(
        {
            "id": pending_id,
            "kind": "relation",
            "symbol_ids": tuple(symbols),
            "rule_ids": tuple(rules),
            "candidate_interpretations": tuple(interpretations),
            "status": "pending",
        }
    )


def _equivalent(lhs: str, rhs: str) -> dict:
    return {
        "interpretation": "relation",
        "kind": RelationKind.EQUIVALENT.value,
        "lhs": lhs,
        "rhs": rhs,
        "reason": "the two symbols denote the same concept",
    }


def _implies(lhs: str, rhs: str) -> dict:
    return {
        "interpretation": "relation",
        "kind": RelationKind.IMPLIES.value,
        "lhs": lhs,
        "rhs": rhs,
        "reason": "the first concept implies the second one",
    }


# ---------------------------------------------------------------- O-R1


def test_the_sensitivity_outcome_decides_the_queue_order_and_the_calls():
    """A pending that changes a result is investigated first, an irrelevant
    pending defers its issue, and the calls and the order are observable."""
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    results = verifier.check_compliance(snapshot)
    gaps = [result for result in results if result.disposition == "gap_candidate"]
    assert len(gaps) == 1

    sensitive = _pending("pend:sensitive", ("K:tender",), [_equivalent("K:approve", "K:tender")])
    irrelevant = _pending("pend:irrelevant", ("K:high",), [_equivalent("K:high", "K:tender")])
    analyzer = SensitivityAnalyzer(solver_timeout_ms=10000, budget=20)
    outcomes = analyzer.analyse(snapshot, [sensitive, irrelevant], results, verifier=verifier)
    by_id = {outcome.pending_id: outcome for outcome in outcomes}
    assert by_id["pend:sensitive"].status == STATUS_CHANGES
    assert by_id["pend:sensitive"].scheduling == SCHEDULE_INVESTIGATE
    assert by_id["pend:irrelevant"].status == STATUS_NO_EFFECT
    assert by_id["pend:irrelevant"].scheduling == SCHEDULE_DEFER

    issue_sensitive = DiagnosticIssue(
        id="issue:sensitive",
        kind="cross_policy_counterexample",
        phase="compliance",
        snapshot_hash=snapshot.hash(),
        origin_query=gaps[0].query_id,
        rule_ids=("i1|external|r1",),
        detail="the relation is missing",
    )
    issue_deferred = DiagnosticIssue(
        id="issue:deferred",
        kind="unresolved",
        phase="compliance",
        snapshot_hash=snapshot.hash(),
        origin_query=gaps[0].query_id,
        rule_ids=("i1|external|r2",),
        detail="a symbol of the second version is not bound",
    )
    optimizer = _optimizer(
        {
            "default": {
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
                        "scope": "全部采购项目",
                    }
                ],
            }
        }
    )
    _snapshot_after, decisions, rounds = optimizer.run_round(
        snapshot,
        [issue_deferred, issue_sensitive],
        phase="compliance",
        clauses=[_clause()],
        verifier=verifier,
        sensitivity=outcomes,
        previous_results=results,
    )
    # the deferred issue costs no model call and the sensitive one is
    # investigated first
    assert optimizer._client.calls == ["issue:sensitive"]
    deferred = [d for d in decisions if d.issue_id == "issue:deferred"]
    assert len(deferred) == 1
    assert deferred[0].action == "deferred"
    assert deferred[0].status == "deferred"
    assert "do not change any result" in deferred[0].reason
    # the queue order and the number of the calls are recorded
    assert rounds[0].notes
    assert any("queue:" in note for note in rounds[0].notes)
    assert any("model calls: 1" in note for note in rounds[0].notes)
    sensitive_decision = [d for d in decisions if d.issue_id == "issue:sensitive"][0]
    assert sensitive_decision.queue_position == 0
    assert sensitive_decision.model_calls == 1


def test_an_issue_whose_query_was_not_decided_is_not_deferred():
    """The absence of a calculation is not the evidence that nothing changes.

    An issue whose query carries no result at all waits for no
    sensitivity record: it is investigated, because the sensitivity
    analysis of the pending semantics does not answer it.
    """
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    results = verifier.check_compliance(snapshot)
    irrelevant = _pending("pend:irrelevant", ("K:high",), [_equivalent("K:high", "K:tender")])
    analyzer = SensitivityAnalyzer(solver_timeout_ms=10000, budget=20)
    outcomes = analyzer.analyse(snapshot, [irrelevant], results, verifier=verifier)
    issue = DiagnosticIssue(
        id="issue:undecided",
        kind="unresolved",
        phase="compliance",
        snapshot_hash=snapshot.hash(),
        origin_query="eq:i1:missing",
        rule_ids=("i1|external|r2",),
        detail="the query of this issue was never decided",
    )
    optimizer = _optimizer(
        {
            "default": {
                "classification": "insufficient_evidence",
                "reason": "证据不足",
                "evidence_quotes": ["应当报总经理审批"],
                "operations": [],
            }
        }
    )
    _snapshot_after, decisions, _rounds = optimizer.run_round(
        snapshot,
        [issue],
        phase="compliance",
        clauses=[_clause()],
        verifier=verifier,
        sensitivity=outcomes,
        previous_results=results,
    )
    deferred = [d for d in decisions if d.issue_id == "issue:undecided"]
    assert deferred
    assert deferred[0].action != "deferred", deferred[0].reason
    assert optimizer._client.calls == ["issue:undecided"]


def test_a_direct_logic_error_is_not_swallowed_by_the_sensitivity_analysis():
    """A formalisation difference is investigated even when the pending
    semantics around it change nothing."""
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    results = verifier.check_compliance(snapshot)
    irrelevant = _pending("pend:irrelevant", ("K:high",), [_equivalent("K:high", "K:tender")])
    analyzer = SensitivityAnalyzer(solver_timeout_ms=10000, budget=20)
    outcomes = analyzer.analyse(snapshot, [irrelevant], results, verifier=verifier)
    assert outcomes
    assert all(outcome.scheduling == SCHEDULE_DEFER for outcome in outcomes)

    issue = DiagnosticIssue(
        id="issue:logic",
        kind="formalization_disagreement",
        phase="compliance",
        snapshot_hash=snapshot.hash(),
        origin_query="eq:i1:logic",
        rule_ids=("i1|internal|r0",),
        detail="the two versions are distinguishable",
    )
    optimizer = _optimizer(
        {
            "default": {
                "classification": "real_difference",
                "reason": "内外规确实存在差异",
                "evidence_quotes": ["应当报总经理审批"],
                "operations": [],
            }
        }
    )
    _after, decisions, _rounds = optimizer.run_round(
        snapshot,
        [issue],
        phase="compliance",
        clauses=[_clause()],
        verifier=verifier,
        sensitivity=outcomes,
        previous_results=results,
    )
    assert optimizer._client.calls == ["issue:logic"]
    assert decisions[0].action == "kept"


def test_a_sensitive_pending_without_an_issue_creates_one():
    """The analysis creates the diagnostic issue of a pending semantic
    that changes a result and that no issue covers."""
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    results = verifier.check_compliance(snapshot)
    sensitive = _pending("pend:sensitive", ("K:tender",), [_equivalent("K:approve", "K:tender")])
    analyzer = SensitivityAnalyzer(solver_timeout_ms=10000, budget=20)
    outcomes = analyzer.analyse(snapshot, [sensitive], results, verifier=verifier)
    optimizer = _optimizer(
        {
            "default": {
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
                        "scope": "全部采购项目",
                    }
                ],
            }
        }
    )
    _after, decisions, _rounds = optimizer.run_round(
        snapshot,
        [],
        phase="compliance",
        clauses=[_clause()],
        verifier=verifier,
        sensitivity=outcomes,
        previous_results=results,
    )
    assert optimizer._client.calls == ["issue:sensitivity:pend:sensitive"]
    assert decisions[0].issue_id == "issue:sensitivity:pend:sensitive"


# ---------------------------------------------------------------- O-R2


def test_the_relevant_symbols_are_read_off_the_rules_and_not_the_rule_ids():
    """The pending semantics are matched against the real symbols of the
    rules the queries used, and not against the identifiers of the rules."""
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    results = verifier.check_compliance(snapshot)
    gap = [result for result in results if result.disposition == "gap_candidate"][0]
    assert gap.all_input_rule_ids == ("i1|external|r1", "i1|internal|r0")
    pending = _pending("pend:1", ("K:tender",), [_equivalent("K:approve", "K:tender")])
    analyzer = SensitivityAnalyzer(solver_timeout_ms=10000, budget=20)
    outcomes = analyzer.analyse(snapshot, [pending], results, verifier=verifier)
    assert [outcome.pending_id for outcome in outcomes] == ["pend:1"]
    assert outcomes[0].status == STATUS_CHANGES
    assert gap.query_id in outcomes[0].affected_queries


def test_the_fidelity_phase_asks_the_equivalence_questions_only():
    """The trial of the fidelity phase solves the equivalence queries and
    never the compliance queries."""
    snapshot = _domain()
    internal = _rule(
        "i1|internal|r0",
        side=Side.INTERNAL,
        activation=_apply("K:p"),
        consequent=_apply("K:approve"),
    )
    other = _rule(
        "i1|internal|r0",
        side=Side.INTERNAL,
        activation=_apply("K:p"),
        consequent=_apply("K:tender"),
    )
    bundle_a = LocalBundle(
        item_id="i1",
        side=Side.INTERNAL,
        role="A",
        status="complete",
        concepts=(),
        rules=(internal,),
    )
    bundle_b = LocalBundle(
        item_id="i1",
        side=Side.INTERNAL,
        role="B",
        status="complete",
        concepts=(),
        rules=(other,),
    )
    verifier = Verifier(solver_timeout_ms=10000)
    verifier.set_role_a([bundle_a])
    results = verifier.check_equivalence(snapshot, [bundle_b], mapping={})
    assert results
    assert results[0].type == "equivalence"

    def unexpected_alignment(*args):
        pytest.fail("a sensitivity trial called the formal aligner")

    verifier.set_alignment({}, snapshot=snapshot, bundles_b=[bundle_b])
    verifier.aligner = unexpected_alignment
    calls = []

    class _Recorder:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def check_compliance(self, *args, **kwargs):
            calls.append("compliance")
            return self.inner.check_compliance(*args, **kwargs)

        def check_equivalence(self, *args, **kwargs):
            calls.append("equivalence")
            return self.inner.check_equivalence(*args, **kwargs)

    pending = _pending("pend:1", ("K:tender",), [_equivalent("K:approve", "K:tender")])
    analyzer = SensitivityAnalyzer(
        solver_timeout_ms=10000,
        budget=20,
        verifier_factory=lambda inner, phase: _Recorder(inner),
    )
    outcomes = analyzer.analyse(
        snapshot, [pending], results, verifier=verifier, phase="fidelity"
    )
    assert outcomes
    assert calls, "the fidelity phase did not solve any question"
    assert set(calls) == {"equivalence"}
    assert "compliance" not in calls
    assert all(outcome.phase == "fidelity" for outcome in outcomes)


def test_a_missing_query_result_is_unresolved_and_not_a_missing_effect():
    """A query that the trial does not decide is unresolved, never read as
    "the candidate does not matter"."""
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    results = verifier.check_compliance(snapshot)

    class _Dropping:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def check_compliance(self, *args, **kwargs):
            computed = self.inner.check_compliance(*args, **kwargs)
            return computed[:-1]

    pending = _pending("pend:1", ("K:tender",), [_equivalent("K:approve", "K:tender")])
    analyzer = SensitivityAnalyzer(
        solver_timeout_ms=10000,
        budget=20,
        verifier_factory=lambda inner, phase: _Dropping(inner),
    )
    outcomes = analyzer.analyse(snapshot, [pending], results, verifier=verifier)
    assert outcomes
    outcome = outcomes[0]
    assert outcome.status == STATUS_UNRESOLVED
    assert outcome.scheduling == SCHEDULE_UNRESOLVED
    assert "did not decide" in outcome.reason


def test_an_inconsistent_hypothesis_is_unresolved():
    """A hypothesis that makes the background unsatisfiable is not read as
    "the candidate does not matter"."""
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            activation=_apply("K:p"),
            consequent=_apply("K:approve"),
        ),
        _rule(
            "i1|internal|r1",
            side=Side.INTERNAL,
            activation=_apply("K:p"),
            consequent=NotExpr(args=(_apply("K:tender"),), type=BOOL_TYPE),
            modality=Modality.PROHIBITION,
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            activation=_apply("K:p"),
            consequent=_apply("K:approve"),
        ),
    )
    snapshot = _snapshot(concepts=_concepts(), i_norms=internal, e_norms=external)
    verifier = Verifier(solver_timeout_ms=10000)
    results = verifier.check_compliance(snapshot)
    pending = _pending("pend:1", ("K:tender",), [_equivalent("K:approve", "K:tender")])
    analyzer = SensitivityAnalyzer(solver_timeout_ms=10000, budget=20)
    outcomes = analyzer.analyse(snapshot, [pending], results, verifier=verifier)
    assert outcomes
    assert outcomes[0].status == STATUS_UNRESOLVED
    assert "unsatisfiable" in outcomes[0].reason


def test_leaving_a_candidate_out_is_not_the_same_as_its_negation():
    """The record keeps the baseline, the adopted reading and the negated
    reading apart."""
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    results = verifier.check_compliance(snapshot)
    pending = _pending("pend:1", ("K:tender",), [_equivalent("K:approve", "K:tender")])
    analyzer = SensitivityAnalyzer(solver_timeout_ms=10000, budget=20)
    outcomes = analyzer.analyse(snapshot, [pending], results, verifier=verifier)
    outcome = outcomes[0]
    assert outcome.variant == "adopted"
    assert outcome.baseline_variant == "not_adopted"
    assert outcome.negation["variant"] == "negated"
    assert outcome.negation["status"] in (STATUS_CHANGES, STATUS_NO_EFFECT, STATUS_UNRESOLVED)
    assert outcome.negation["reason"]


def test_two_candidates_that_only_matter_together():
    """Two relations that have no effect on their own can have one
    together."""
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _joint_domain()
    results = verifier.check_compliance(snapshot)
    gaps = [result for result in results if result.disposition == "gap_candidate"]
    assert gaps
    first = _pending("pend:1", ("K:p",), [_implies("K:p", "K:s")])
    second = _pending("pend:2", ("K:s",), [_implies("K:s", "K:r")])
    analyzer = SensitivityAnalyzer(solver_timeout_ms=10000, budget=20)
    outcomes = analyzer.analyse(snapshot, [first, second], results, verifier=verifier)
    singles = [outcome for outcome in outcomes if outcome.combined_with == []]
    joints = [outcome for outcome in outcomes if outcome.combined_with]
    assert len(singles) == 2
    assert all(outcome.status == STATUS_NO_EFFECT for outcome in singles)
    assert len(joints) == 1
    joint = joints[0]
    assert joint.status == STATUS_CHANGES
    assert gaps[0].query_id in joint.affected_queries
    assert joint.combined_with == ["pend:1", "pend:2"]


def test_the_trial_does_not_touch_the_knowledge_base():
    """The hypothesis is tried on a temporary copy and the formal knowledge
    base stays as it was."""
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    results = verifier.check_compliance(snapshot)
    pending = _pending("pend:1", ("K:tender",), [_equivalent("K:approve", "K:tender")])
    analyzer = SensitivityAnalyzer(solver_timeout_ms=10000, budget=20)
    outcomes = analyzer.analyse(snapshot, [pending], results, verifier=verifier)
    assert snapshot.relations == ()
    assert snapshot.b_facts == ()
    assert snapshot.hash() == _domain().hash()
    outcome = outcomes[0]
    assert outcome.trial_snapshot_hash
    assert outcome.trial_snapshot_hash != snapshot.hash()
    assert outcome.snapshot_hash == snapshot.hash()


def test_the_space_that_was_not_covered_is_recorded():
    """A finite number of trials is never presented as a global
    robustness."""
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    results = verifier.check_compliance(snapshot)
    first = _pending("pend:1", ("K:tender",), [_equivalent("K:approve", "K:tender")])
    second = _pending("pend:2", ("K:high",), [_equivalent("K:high", "K:tender")])
    third = _pending("pend:3", ("K:q",), [_equivalent("K:q", "K:tender")])
    analyzer = SensitivityAnalyzer(solver_timeout_ms=10000, budget=1)
    outcomes = analyzer.analyse(snapshot, [first, second, third], results, verifier=verifier)
    assert analyzer.unchecked, "the space that was not covered was not recorded"
    assert any("budget" in str(entry.get("reason")) for entry in analyzer.unchecked)
    assert analyzer.coverage["pairs_total"] == 3
    assert analyzer.coverage["pairs_tested"] == 0
    assert "not a proof of robustness" in analyzer.coverage["note"]


# ---------------------------------------------------------------- O-R3


def _merge_operation(**overrides) -> dict:
    operation = {
        "op": "merge",
        "lhs": "K:tender",
        "rhs": "K:approve",
        "reason": "原文说的是同一个概念",
        "scope": "全部采购项目",
        "evidence_quotes": ["应当报总经理审批"],
        "source_item_ids": ["i1"],
    }
    operation.update(overrides)
    return operation


def test_a_merge_rewrites_the_whole_rule_base_and_the_smt2_changes():
    """The merge rewrites every rule of the two sides and the encoded
    formula really changes."""
    snapshot = _domain()
    verifier = Verifier(solver_timeout_ms=10000)
    before = verifier.check_compliance(snapshot)
    gaps = [result for result in before if result.disposition == "gap_candidate"]
    assert gaps
    patch = Patch(
        patch_id="patch:merge",
        base_hash=snapshot.hash(),
        operations=(_merge_operation(),),
        reason="同一个概念",
    )
    outcome = PatchValidator(source_texts={"i1": TEXT}).apply(snapshot, patch)
    assert outcome.status == "accepted", outcome.reason
    trial = outcome.snapshot
    # every rule of both sides follows the merge
    for rule in list(trial.i_norms) + list(trial.e_norms):
        assert "K:tender" not in rule.formula.model_dump_json()
    assert outcome.checks["smt2_changed"] is True
    assert outcome.diff["symbols_removed"] == ["K:tender"]
    assert outcome.diff["rules_changed"]
    # the merge changes the result of the solver
    after = verifier.check_compliance(trial)
    assert [result.disposition for result in after] != [result.disposition for result in before]


def test_a_split_reassigns_the_local_ids_and_the_usage():
    """The split names the local ids and the rules that use the new symbol
    and rewrites them."""
    snapshot = _domain()
    patch = Patch(
        patch_id="patch:split",
        base_hash=snapshot.hash(),
        operations=(
            {
                "op": "split",
                "lhs": "K:approve",
                "rhs": "K:approve2",
                "detail": {
                    "local_ids": ["i1|A|c0"],
                    "rule_ids": ["i1|external|r0"],
                    "name": "审批方式",
                    "definition": "拆分后的概念",
                },
                "reason": "同名异义",
                "scope": "全部采购项目",
                "evidence_quotes": ["应当报总经理审批"],
                "source_item_ids": ["i1"],
            },
        ),
        reason="同名异义",
    )
    outcome = PatchValidator(source_texts={"i1": TEXT}).apply(snapshot, patch)
    assert outcome.status == "accepted", outcome.reason
    trial = outcome.snapshot
    assert trial.concept("K:approve2") is not None
    assert "i1|A|c0" in trial.concept("K:approve2").local_ids
    assert "i1|A|c0" not in trial.concept("K:approve").local_ids
    mapping = trial.mapping_for("i1|A|c0")
    assert mapping is not None
    assert mapping.canonical_id == "K:approve2"
    assert mapping.status == "split"
    # the named rule uses the new symbol and the other rules do not
    rewritten = [rule for rule in trial.e_norms if rule.rule_id == "i1|external|r0"][0]
    assert "K:approve2" in rewritten.formula.model_dump_json()
    other = [rule for rule in trial.e_norms if rule.rule_id == "i1|external|r1"][0]
    assert "K:approve2" not in other.formula.model_dump_json()


def test_a_rebind_rewrites_the_affected_rules():
    """The rebind rewrites the rules that use the symbol and not only the
    mapping."""
    snapshot = _domain()
    patch = Patch(
        patch_id="patch:rebind",
        base_hash=snapshot.hash(),
        operations=(
            {
                "op": "rebind",
                "lhs": "i1|A|c0",
                "rhs": "K:tender",
                "detail": {"rule_ids": ["i1|external|r0"]},
                "reason": "绑定错了",
                "scope": "全部采购项目",
                "evidence_quotes": ["应当报总经理审批"],
                "source_item_ids": ["i1"],
            },
        ),
        reason="绑定错了",
    )
    outcome = PatchValidator(source_texts={"i1": TEXT}).apply(snapshot, patch)
    assert outcome.status == "accepted", outcome.reason
    trial = outcome.snapshot
    mapping = trial.mapping_for("i1|A|c0")
    assert mapping.canonical_id == "K:tender"
    assert mapping.status == "rebound"
    rewritten = [rule for rule in trial.e_norms if rule.rule_id == "i1|external|r0"][0]
    assert "K:tender" in rewritten.formula.model_dump_json()
    assert outcome.checks["smt2_changed"] is True


def test_a_definition_reaches_the_solver():
    """A definition is not only recorded: it enters the background and
    changes the encoded formula."""
    snapshot = _domain()
    verifier = Verifier(solver_timeout_ms=10000)
    before = verifier.check_compliance(snapshot)
    gaps = [result for result in before if result.disposition == "gap_candidate"]
    assert gaps
    formula = CmpExpr(
        op="eq",
        args=(_apply("K:approve"), _apply("K:tender")),
        type=BOOL_TYPE,
    )
    patch = Patch(
        patch_id="patch:definition",
        base_hash=snapshot.hash(),
        operations=(
            {
                "op": "add_or_revise_definition",
                "lhs": "K:approve",
                "detail": {
                    "id": "def:patch:1",
                    "symbol_id": "K:approve",
                    "formula": formula.model_dump(mode="json"),
                    "direction": "equivalent",
                    "item_id": "i1",
                },
                "reason": "原文定义的同一个概念",
                "scope": "全部采购项目",
                "evidence_quotes": ["应当报总经理审批"],
                "source_item_ids": ["i1"],
            },
        ),
        reason="原文定义的同一个概念",
    )
    outcome = PatchValidator(source_texts={"i1": TEXT}).apply(snapshot, patch)
    assert outcome.status == "accepted", outcome.reason
    trial = outcome.snapshot
    assert len(trial.definitions) == 1
    assert trial.definitions[0].symbol_id == "K:approve"
    assert trial.definitions[0].direction == "equivalent"
    assert outcome.checks["smt2_changed"] is True
    after = verifier.check_compliance(trial)
    assert [result.disposition for result in after] != [result.disposition for result in before]


def test_a_revised_formula_rebuilds_the_internal_fields():
    """The revision of a formula rebuilds the activation and the consequent
    and the rule still passes the validator."""
    from policy_comparison.core.types import ScopedSymbol
    from policy_comparison.core.validate import RuleValidator, SymbolTable

    snapshot = _domain()
    rule = snapshot.e_norms[0]
    new_formula = ImpliesExpr(
        args=(_apply("K:p"), _apply("K:tender")),
        type=BOOL_TYPE,
    )
    patch = Patch(
        patch_id="patch:revise",
        base_hash=snapshot.hash(),
        operations=(
            {
                "op": "revise_norm",
                "lhs": rule.rule_id,
                "detail": {"formula": new_formula.model_dump(mode="json")},
                "reason": "形式化写错了",
                "scope": "全部采购项目",
                "evidence_quotes": ["应当报总经理审批"],
                "source_item_ids": ["i1"],
            },
        ),
        reason="形式化写错了",
    )
    outcome = PatchValidator(source_texts={"i1": TEXT}).apply(snapshot, patch)
    assert outcome.status == "accepted", outcome.reason
    trial = outcome.snapshot
    revised = [r for r in trial.e_norms if r.rule_id == rule.rule_id][0]
    # the internal fields follow the formula
    assert revised.consequent.symbol_id == "K:tender"
    assert revised.revision == rule.revision + 1
    table = SymbolTable()
    for concept in trial.canonical_symbols:
        table.add(
            ScopedSymbol(
                local_id=concept.id,
                name=concept.name,
                kind=concept.kind,
                signature=concept.signature,
            )
        )
    report = RuleValidator(table).validate_rules(list(trial.i_norms) + list(trial.e_norms))
    assert report.ok, [issue.message for issue in report.issues]
    assert outcome.checks["smt2_changed"] is True


def test_an_operation_without_its_own_evidence_is_refused():
    """A quote of another clause does not authorise an operation about
    this one."""
    snapshot = _domain()
    patch = Patch(
        patch_id="patch:no-evidence",
        base_hash=snapshot.hash(),
        operations=(
            _merge_operation(source_item_ids=["i2"]),
        ),
        reason="同一个概念",
    )
    outcome = PatchValidator(
        source_texts={"i1": TEXT, "i2": OTHER_TEXT}
    ).apply(snapshot, patch)
    assert outcome.status == "rejected"
    assert "does not come from the source item it names" in outcome.reason
    assert outcome.snapshot is None
    assert snapshot.hash() == _domain().hash()


def test_an_operation_without_a_scope_is_refused():
    snapshot = _domain()
    operation = _merge_operation()
    operation.pop("scope")
    patch = Patch(
        patch_id="patch:no-scope",
        base_hash=snapshot.hash(),
        operations=(operation,),
        reason="同一个概念",
    )
    outcome = PatchValidator(source_texts={"i1": TEXT}).apply(snapshot, patch)
    assert outcome.status == "rejected"
    assert "scope" in outcome.reason
    assert outcome.snapshot is None


def test_an_unknown_solver_answer_is_not_a_proof_of_consistency(monkeypatch):
    """A solver that cannot decide does not authorise a revision."""
    import z3

    snapshot = _domain()
    monkeypatch.setattr(z3.Solver, "check", lambda self: z3.unknown)
    patch = Patch(
        patch_id="patch:unknown",
        base_hash=snapshot.hash(),
        operations=(_merge_operation(),),
        reason="同一个概念",
    )
    outcome = PatchValidator(source_texts={"i1": TEXT}).apply(snapshot, patch)
    assert outcome.status == "rejected"
    assert outcome.checks["consistency_status"] == "unknown"
    assert outcome.snapshot is None
    assert snapshot.hash() == _domain().hash()


def test_an_inconsistent_background_refuses_the_revision():
    """A revision that makes the background theory unsatisfiable is
    refused and the knowledge base stays as it was."""
    from policy_comparison.core.logic import Fact

    contradictory = Fact(
        id="fact:1",
        expr=_apply("K:approve"),
        source_refs=(),
        scope="",
        status="validated",
    )
    snapshot = _snapshot(
        concepts=_concepts(),
        i_norms=_domain().i_norms,
        e_norms=_domain().e_norms,
        facts=(contradictory,),
    )
    patch = Patch(
        patch_id="patch:inconsistent",
        base_hash=snapshot.hash(),
        operations=(
            {
                "op": "relation",
                "lhs": "K:approve",
                "rhs": "K:tender",
                "detail": {
                    "id": "rel:1",
                    "kind": RelationKind.EQUIVALENT.value,
                    "lhs": "K:approve",
                    "rhs": "K:tender",
                },
                "reason": "原文说的是同一件事",
                "scope": "全部采购项目",
                "evidence_quotes": ["应当报总经理审批"],
                "source_item_ids": ["i1"],
            },
        ),
        reason="同一个概念",
    )
    outcome = PatchValidator(source_texts={"i1": TEXT}).apply(snapshot, patch)
    assert outcome.status == "rejected"
    assert outcome.checks["consistency_status"] in ("inconsistent", "unknown")
    assert outcome.snapshot is None
    assert snapshot.hash() == _snapshot(
        concepts=_concepts(),
        i_norms=_domain().i_norms,
        e_norms=_domain().e_norms,
        facts=(contradictory,),
    ).hash()


def test_a_failed_trial_rolls_back_completely():
    """A refused revision leaves the knowledge base exactly as it was."""
    snapshot = _domain()
    before = snapshot.hash()
    patch = Patch(
        patch_id="patch:rollback",
        base_hash=snapshot.hash(),
        operations=(
            _merge_operation(source_item_ids=["i2"]),
        ),
        reason="同一个概念",
    )
    outcome = PatchValidator(source_texts={"i1": TEXT, "i2": OTHER_TEXT}).apply(snapshot, patch)
    assert outcome.status == "rejected"
    assert outcome.snapshot is None
    assert outcome.checks["rolled_back"] is True
    assert snapshot.hash() == before
    assert snapshot.revision == 0


# ---------------------------------------------------------------- O-R4


def test_one_evidenced_revision_repairs_several_false_counterexamples():
    """A revision with a common root cause may repair several false
    counterexamples, and every affected target is recorded."""
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _two_gap_domain()
    results = verifier.check_compliance(snapshot)
    gaps = [result for result in results if result.disposition == "gap_candidate"]
    assert len(gaps) == 2
    issue = DiagnosticIssue(
        id="issue:" + gaps[0].query_id,
        kind="cross_policy_counterexample",
        phase="compliance",
        snapshot_hash=snapshot.hash(),
        origin_query=gaps[0].query_id,
        rule_ids=(gaps[0].target_rule_id, "i1|external|r2"),
        detail="两个反例同一个根因",
    )
    optimizer = _optimizer(
        {
            "default": {
                "classification": "missing_relation",
                "reason": "两个反例是同一个根因",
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
                        "scope": "全部采购项目",
                    }
                ],
            }
        }
    )
    snapshot_after, decisions, _rounds = optimizer.run_round(
        snapshot,
        [issue],
        phase="compliance",
        clauses=[_clause()],
        verifier=verifier,
        previous_results=results,
    )
    decision = decisions[0]
    assert decision.action == "patch_accepted", decision.reason
    assert snapshot_after.revision == snapshot.revision + 1
    affected = decision.detail["affected_targets"]
    assert affected, "the affected targets were not recorded"
    disappeared = [target for target in affected if target["disappeared"]]
    assert disappeared
    assert all(target["explained"] for target in disappeared)


def test_a_model_difference_is_a_candidate_and_not_a_confirmed_one():
    """The explanation of the model is an evidence-backed candidate.

    A citation that the source really contains says that the model read
    the source; it does not say that its business explanation is right.
    The difference is therefore kept as a candidate and not as a
    confirmed difference, and the protection that remains is the one
    that holds for every counterexample: a revision that removes a
    counterexample it does not address hides it and is rolled back.
    """
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _two_gap_domain()
    results = verifier.check_compliance(snapshot)
    gaps = [result for result in results if result.disposition == "gap_candidate"]
    assert len(gaps) == 2
    real_issue = DiagnosticIssue(
        id="issue:" + gaps[0].query_id,
        kind="cross_policy_counterexample",
        phase="compliance",
        snapshot_hash=snapshot.hash(),
        origin_query=gaps[0].query_id,
        rule_ids=(gaps[0].target_rule_id,),
        detail="真实差异",
    )
    other_issue = DiagnosticIssue(
        id="issue:" + gaps[1].query_id,
        kind="cross_policy_counterexample",
        phase="compliance",
        snapshot_hash=snapshot.hash(),
        origin_query=gaps[1].query_id,
        rule_ids=(gaps[1].target_rule_id,),
        detail="形式化错误",
    )
    optimizer = _optimizer(
        {
            "issue:" + gaps[0].query_id: {
                "classification": "real_difference",
                "reason": "内外规确实存在差异",
                "evidence_quotes": ["应当报总经理审批"],
                "operations": [],
            },
            "default": {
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
                        "scope": "全部采购项目",
                    }
                ],
            },
        }
    )
    snapshot_after, decisions, _rounds = optimizer.run_round(
        snapshot,
        [real_issue, other_issue],
        phase="compliance",
        clauses=[_clause()],
        verifier=verifier,
        previous_results=results,
    )
    kept = [d for d in decisions if d.issue_id == real_issue.id]
    assert kept and kept[0].action == "kept"
    # the difference of the model is a candidate, not a confirmed one
    assert kept[0].detail["confirmation"] == "model_candidate"
    rejected = [d for d in decisions if d.issue_id == other_issue.id]
    assert rejected
    assert rejected[0].action == "patch_rejected"
    assert "hides a counterexample it does not address" in rejected[0].reason
    assert snapshot_after.hash() == snapshot.hash()


def test_an_unexplained_effect_goes_under_review():
    """A revision that changes a target it does not address is not
    accepted and not rejected blindly: it goes under review."""
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _two_gap_domain()
    results = verifier.check_compliance(snapshot)
    gaps = [result for result in results if result.disposition == "gap_candidate"]
    assert len(gaps) == 2
    issue = DiagnosticIssue(
        id="issue:" + gaps[0].query_id,
        kind="cross_policy_counterexample",
        phase="compliance",
        snapshot_hash=snapshot.hash(),
        origin_query=gaps[0].query_id,
        rule_ids=(gaps[0].target_rule_id,),
        detail="只针对一个目标",
    )
    optimizer = _optimizer(
        {
            "default": {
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
                        "scope": "全部采购项目",
                    }
                ],
            }
        }
    )
    snapshot_after, decisions, _rounds = optimizer.run_round(
        snapshot,
        [issue],
        phase="compliance",
        clauses=[_clause()],
        verifier=verifier,
        previous_results=results,
    )
    decision = decisions[0]
    assert decision.action == "patch_under_review"
    assert decision.status == "under_review"
    # no target is dropped: the affected ones are all recorded
    affected = decision.detail["affected_targets"]
    assert affected
    assert any(target["query_id"] == gaps[1].query_id for target in affected)
    assert snapshot_after.hash() == snapshot.hash()


def test_the_next_round_is_generated_from_the_latest_results():
    """After an accepted revision the diagnostics of the phase are
    generated again and the solved issue leaves the queue without a second
    model call."""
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
            "default": {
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
                        "scope": "全部采购项目",
                    }
                ],
            }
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
    assert snapshot_after.revision == snapshot.revision + 1
    # the solved issue is not asked a second time
    assert optimizer._client.calls.count(issue.id) == 1
    # the round records the real hashes
    assert rounds[0].input_snapshot_hash == snapshot.hash()
    assert rounds[0].output_snapshot_hash == snapshot_after.hash()
    assert rounds[0].input_snapshot_hash != rounds[0].output_snapshot_hash
    assert rounds[0].patches_accepted == 1


def test_the_fidelity_phase_does_not_run_a_compliance_check():
    """The fidelity phase asks the equivalence questions only."""
    snapshot = _domain()
    internal = _rule(
        "i1|internal|r0",
        side=Side.INTERNAL,
        activation=_apply("K:p"),
        consequent=_apply("K:approve"),
    )
    other = _rule(
        "i1|internal|r0",
        side=Side.INTERNAL,
        activation=_apply("K:p"),
        consequent=_apply("K:tender"),
    )
    bundle_a = LocalBundle(
        item_id="i1", side=Side.INTERNAL, role="A", status="complete", concepts=(), rules=(internal,)
    )
    bundle_b = LocalBundle(
        item_id="i1", side=Side.INTERNAL, role="B", status="complete", concepts=(), rules=(other,)
    )
    calls = []

    class _Recorder:
        def __init__(self, inner):
            self.inner = inner
            self.bundles_a = []
            self.bundles_b = []
            self.mapping = {}

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def set_role_a(self, bundles):
            self.bundles_a = list(bundles)
            self.inner.set_role_a(bundles)

        def check_compliance(self, *args, **kwargs):
            calls.append("compliance")
            return self.inner.check_compliance(*args, **kwargs)

        def check_equivalence(self, *args, **kwargs):
            calls.append("equivalence")
            return self.inner.check_equivalence(*args, **kwargs)

    inner = Verifier(solver_timeout_ms=10000)
    inner.set_role_a([bundle_a])
    verifier = _Recorder(inner)
    results = inner.check_equivalence(snapshot, [bundle_b], mapping={})
    issue = DiagnosticIssue(
        id="issue:fidelity",
        kind="formalization_disagreement",
        phase="fidelity",
        snapshot_hash=snapshot.hash(),
        origin_query=results[0].query_id,
        rule_ids=("i1|internal|r0",),
        detail="两个版本不一致",
    )
    optimizer = _optimizer(
        {
            "default": {
                "classification": "real_difference",
                "reason": "内外规确实存在差异",
                "evidence_quotes": ["应当报总经理审批"],
                "operations": [],
            }
        }
    )
    optimizer.run_round(
        snapshot,
        [issue],
        phase="fidelity",
        clauses=[_clause()],
        verifier=verifier,
        previous_results=results,
    )
    assert "compliance" not in calls


def test_an_operation_whose_detail_is_a_sentence_is_rejected_and_not_a_crash():
    """A model may state the detail of an operation as a sentence.

    The proposal is then malformed: it has no structured detail and no
    formula.  It is rejected with a reason and the knowledge base stays
    untouched.  A malformed proposal is a rejected proposal and not the
    end of the run.
    """
    snapshot = _domain()
    before = snapshot.hash()
    patch = Patch(
        patch_id="patch:prose-detail",
        base_hash=snapshot.hash(),
        operations=(
            {
                "op": "revise_norm",
                "lhs": "i1|external|r0",
                "rhs": "本单位办公地所在的市区（设区市）或县（市）域范围",
                "detail": "将定义形式化为等式或蕴含式，而非合取式。",
                "reason": "原文是定义句，应形式化为定义等式。",
                "scope": "全部采购项目",
                "evidence_quotes": ["应当报总经理审批"],
                "source_item_ids": ["i1"],
            },
        ),
        reason="形式化错误",
    )
    outcome = PatchValidator(source_texts={"i1": TEXT}).apply(snapshot, patch)
    assert outcome.status != "accepted", outcome.reason
    assert outcome.reason
    # a rejected proposal leaves the knowledge base untouched
    assert outcome.snapshot is None or outcome.snapshot.hash() == before


def test_a_proposal_that_is_not_a_structure_is_dropped_and_not_a_crash():
    """A proposal that is not a mapping cannot be read and cannot be applied."""
    from policy_comparison.optimize.service import _operations_with_evidence

    class _Outcome:
        evidence_quotes = ["应当报总经理审批"]
        operations = ("这不是一个操作", {"op": "mark_unknown", "lhs": "pend:1"})

    class _Item:
        source_item_id = "i1"
        snippet = "应当报总经理审批"

    class _Bundle:
        items = (_Item(),)

    operations = _operations_with_evidence(_Outcome(), _Bundle())
    assert len(operations) == 1
    assert operations[0]["op"] == "mark_unknown"


# -- the deferral of the sensitivity analysis ----------------------------


def test_an_undecided_query_is_not_postponed_by_the_analysis():
    """The absence of a calculation is not the evidence that nothing changes.

    A query that the solver did not decide has no result that a
    pending semantic could have left alone, so the issue is
    investigated and not deferred.
    """
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    irrelevant = _pending("pend:irrelevant", ("K:high",), [_equivalent("K:high", "K:tender")])
    analyzer = SensitivityAnalyzer(solver_timeout_ms=10000, budget=20)
    outcomes = analyzer.analyse(snapshot, [irrelevant], [], verifier=verifier)
    undecided = CheckResult(
        query_id="cov:i1|external|r0",
        type="coverage",
        snapshot_hash=snapshot.hash(),
        status="unsupported",
        disposition="unsupported",
        target_item_ids=("i1",),
    )
    issue = DiagnosticIssue(
        id="issue:undecided",
        kind="unresolved",
        phase="compliance",
        snapshot_hash=snapshot.hash(),
        origin_query="cov:i1|external|r0",
        rule_ids=("i1|external|r0",),
        detail="the fragment of the rule is not supported",
    )
    optimizer = _optimizer(
        {
            "default": {
                "classification": "insufficient_evidence",
                "reason": "证据不足",
                "evidence_quotes": ["应当报总经理审批"],
                "operations": [],
            }
        }
    )
    _after, decisions, _rounds = optimizer.run_round(
        snapshot,
        [issue],
        phase="compliance",
        clauses=[_clause()],
        verifier=verifier,
        sensitivity=outcomes,
        previous_results=[undecided],
    )
    postponed = [d for d in decisions if d.issue_id == "issue:undecided"]
    assert postponed
    assert postponed[0].action != "deferred", postponed[0].reason
    assert optimizer._client.calls == ["issue:undecided"]


def test_a_diagnosed_formalisation_error_is_not_postponed_by_the_analysis():
    """A formalisation error that the text decides is investigated.

    The sensitivity analysis orders the investigation of the unknown
    relations around an issue.  It does not postpone an issue that the
    diagnosis read as a formalisation error with a verified quote of
    the source text, and the deferral of a relation that changed
    nothing stays as it is.
    """
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _domain()
    results = verifier.check_compliance(snapshot)
    irrelevant = _pending("pend:irrelevant", ("K:high",), [_equivalent("K:high", "K:tender")])
    analyzer = SensitivityAnalyzer(solver_timeout_ms=10000, budget=20)
    outcomes = analyzer.analyse(snapshot, [irrelevant], results, verifier=verifier)
    assert outcomes
    assert all(outcome.scheduling == SCHEDULE_DEFER for outcome in outcomes)
    gap = [result for result in results if result.disposition == "gap_candidate"][0]
    issue = DiagnosticIssue(
        id="issue:logic",
        kind="unresolved",
        phase="compliance",
        snapshot_hash=snapshot.hash(),
        origin_query=gap.query_id,
        rule_ids=("i1|external|r1",),
        detail="the two versions of this clause are distinguishable",
    )
    optimizer = Optimizer()
    _queue, schedule, _created = optimizer._schedule(
        [issue], outcomes, snapshot, results, "compliance", set()
    )
    # the query was decided and the relation around the issue changed
    # nothing: the issue waits for the relation
    assert schedule[0]["action"] == "defer"
    assert "do not change any result" in schedule[0]["reason"]
    # the diagnosis read the issue as a formalisation error with a
    # verified quote of the source text: the issue is investigated
    optimizer._diagnoses[issue.id] = {
        "classification": "formalization_error",
        "quoted": True,
    }
    queue, schedule, _created = optimizer._schedule(
        [issue], outcomes, snapshot, results, "compliance", set()
    )
    assert schedule[0]["action"] != "defer"
    assert issue.id in [entry["issue_id"] for entry in schedule]
    assert issue.id in [entry.id for entry in queue]


def test_sensitivity_applies_a_new_permutation_to_the_same_bound_symbol():
    from policy_comparison.core.records import LocalConcept

    signature = Signature(params=(ParamSpec(name="x", type=ENTITY), ParamSpec(name="y", type=ENTITY)))
    approved = _concept("K:approve", "审批").model_copy(update={"signature": signature})
    independent = LocalConcept(
        local_id="i1|B|c0", item_id="i1", role="B", kind=ConceptKind.PREDICATE,
        name="审批", signature=signature,
    )
    binders = (Binder(name="x", type=ENTITY), Binder(name="y", type=ENTITY))
    rule_a = _rule("i1|A|r0", side=Side.INTERNAL, activation=_true(),
                   consequent=_apply(approved.id, _var("x"), _var("y"))).model_copy(update={"binders": binders})
    rule_b = _rule("i1|B|r0", side=Side.INTERNAL, activation=_true(),
                   consequent=_apply(independent.local_id, _var("x"), _var("y"))).model_copy(update={"binders": binders})
    bundle_a = LocalBundle(item_id="i1", side=Side.INTERNAL, role="A", status="complete", rules=(rule_a,))
    bundle_b = LocalBundle(item_id="i1", side=Side.INTERNAL, role="B", status="complete",
                           concepts=(independent,), rules=(rule_b,))
    snapshot = _snapshot(concepts=(approved,), i_norms=(rule_a,))
    verifier = Verifier()
    verifier.set_role_a([bundle_a])
    mapping = {independent.local_id: approved.id}
    maps = {independent.local_id: {"x": "x", "y": "y"}}
    verifier.set_alignment(mapping, maps, snapshot, [bundle_b])
    baseline = verifier.check_equivalence(snapshot, [bundle_b], mapping=mapping, argument_maps=maps)
    assert baseline[0].disposition == "equivalent"

    sensitivity = SensitivityAnalyzer()
    trial = sensitivity._trial_verifier(verifier, "fidelity", snapshot)
    results, error = sensitivity._solve(
        snapshot, baseline, trial, "fidelity",
        {independent.local_id: (approved.id, {"x": "y", "y": "x"})},
    )
    assert not error
    assert results[baseline[0].query_id].disposition != "equivalent"
    assert trial.solver.calls > 0
    assert verifier.argument_maps == maps
