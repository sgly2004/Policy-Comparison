"""The regression test of the whole chain of a completed relation.

The review asked for one test that walks the whole causal chain of a
relation that really changes the mathematical conclusion:

1. the query has a counterexample: the solver answers SAT;
2. the hypothesis makes it UNSAT: the same query, with the relation
   adopted, has no counterexample any more;
3. the hypothesis is revoked: the counterexample is back, because the
   trial never wrote into the knowledge base;
4. a revision with evidence is accepted by the transaction;
5. the formal recheck repairs the counterexample: the query is decided
   again and the difference is gone.

Every step is made with the real solver, the real encoder and the real
transaction.  The model is replaced by a stub, because the subject of
the test is the chain and not the model.
"""

from __future__ import annotations

from policy_comparison.core.logic import ApplyExpr, ImpliesExpr, Rule, VarExpr
from policy_comparison.core.records import (
    CanonicalConcept,
    KnowledgeSnapshot,
    Patch,
    PendingSemantic,
)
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
from policy_comparison.optimize.sensitivity import (
    STATUS_CHANGES,
    SensitivityAnalyzer,
)
from policy_comparison.verify.service import Verifier

ENTITY = ValueType(kind=ExprTypeKind.ENTITY_TYPE)

TEXT = "采购金额在100万元以上的项目，应当报总经理审批，也可以公开招标。"


def _var(name: str = "x") -> VarExpr:
    return VarExpr(name=name, type=ENTITY)


def _apply(symbol_id: str, *args) -> ApplyExpr:
    return ApplyExpr(symbol_id=symbol_id, args=tuple(args) or (_var(),), type=BOOL_TYPE)


def _concept(
    symbol_id: str, name: str, *, kind=ConceptKind.PREDICATE, params=(("x", ENTITY),)
) -> CanonicalConcept:
    return CanonicalConcept(
        id=symbol_id,
        name=name,
        kind=kind,
        signature=Signature(
            params=tuple(ParamSpec(name=n, type=t) for n, t in params),
            returns=BOOL_TYPE if kind is not ConceptKind.ENTITY_TYPE else ENTITY,
        ),
    )


def _rule(rule_id: str, *, side: Side, activation, consequent) -> Rule:
    return Rule(
        rule_id=rule_id,
        kind=RuleKind.NORM,
        modality=Modality.OBLIGATION,
        side=side,
        item_ids=(rule_id.split("|")[0],),
        binders=(Binder(name="x", type=ENTITY, concept_id="K:s"),),
        formula=ImpliesExpr(args=(activation, consequent), type=BOOL_TYPE),
        activation=activation,
        consequent=consequent,
    )


def _concepts() -> tuple:
    return (
        _concept("K:p", "采购项目"),
        _concept("K:s", "供应商", kind=ConceptKind.ENTITY_TYPE, params=()),
        _concept("K:approve", "报总经理审批"),
        _concept("K:tender", "公开招标"),
    )


def _snapshot(*, relations=()) -> KnowledgeSnapshot:
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            activation=_apply("K:p", _var()),
            consequent=_apply("K:approve", _var()),
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            activation=_apply("K:p", _var()),
            consequent=_apply("K:approve", _var()),
        ),
        _rule(
            "i1|external|r1",
            side=Side.EXTERNAL,
            activation=_apply("K:p", _var()),
            consequent=_apply("K:tender", _var()),
        ),
    )
    return KnowledgeSnapshot(
        revision=0,
        canonical_symbols=_concepts(),
        relations=tuple(relations),
        i_norms=internal,
        e_norms=external,
    )


def _relation() -> object:
    """The relation between the approval and the tender."""
    from policy_comparison.core.logic import Relation

    return Relation(
        id="rel:approve:tender",
        kind=RelationKind.EQUIVALENT,
        lhs="K:approve",
        rhs="K:tender",
        status="validated",
    )


def _gaps(results) -> list:
    return [result for result in results if result.disposition == "gap_candidate"]


def test_the_completion_of_a_relation_really_changes_the_conclusion():
    """The whole chain, from the counterexample to the repaired query."""
    verifier = Verifier(solver_timeout_ms=10000)

    # 1. the counterexample: the solver finds a model in which the
    #    internal rules do not entail the external requirement.
    snapshot = _snapshot()
    before = verifier.check_compliance(snapshot)
    gaps = _gaps(before)
    assert len(gaps) == 1, [result.disposition for result in before]
    assert gaps[0].witness is not None
    query_id = gaps[0].query_id

    # 2. the hypothesis: with the relation adopted, the same query has
    #    no counterexample any more.
    with_relation = _snapshot(relations=(_relation(),))
    adopted = verifier.check_compliance(with_relation)
    assert not _gaps(adopted), [result.disposition for result in adopted]
    adopted_gap = next(
        result for result in adopted if result.query_id == query_id
    )
    assert adopted_gap.disposition == "covered", adopted_gap.note

    # 3. the hypothesis is revoked: the trial never wrote into the
    #    knowledge base, so the counterexample is back.
    revoked = verifier.check_compliance(snapshot)
    assert len(_gaps(revoked)) == 1
    assert _gaps(revoked)[0].query_id == query_id

    # 4. the revision with evidence is accepted by the transaction.
    patch = Patch(
        patch_id="patch:relation",
        base_hash=snapshot.hash(),
        operations=(
            {
                "op": "relation",
                "lhs": "K:approve",
                "rhs": "K:tender",
                "detail": {
                    "id": "rel:approve:tender",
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
        reason="原文说的是同一件事",
    )
    outcome = PatchValidator(source_texts={"i1": TEXT}).apply(snapshot, patch)
    assert outcome.status == "accepted", outcome.reason
    repaired = outcome.snapshot
    assert repaired.revision == snapshot.revision + 1
    assert [relation.id for relation in repaired.relations] == ["rel:approve:tender"]
    assert outcome.checks["smt2_changed"] is True

    # 5. the formal recheck repairs the counterexample.
    after = verifier.check_compliance(repaired)
    assert not _gaps(after), [result.disposition for result in after]
    rechecked = next(result for result in after if result.query_id == query_id)
    assert rechecked.disposition == "covered", rechecked.note
    assert rechecked.status == "unsat"


def test_the_analysis_of_the_pending_sees_the_change_the_relation_makes():
    """The pending relation is scheduled first, because it changes a result.

    This is the step that decides the order of the work: a candidate
    that changes the result of a query is investigated before the ones
    that change nothing.
    """
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _snapshot()
    results = verifier.check_compliance(snapshot)
    assert _gaps(results)
    pending = PendingSemantic(
        id="pend:approve:tender",
        kind="relation",
        symbol_ids=("K:approve", "K:tender"),
        candidate_interpretations=(
            {
                "interpretation": "relation",
                "kind": RelationKind.EQUIVALENT.value,
                "lhs": "K:approve",
                "rhs": "K:tender",
                "reason": "the two symbols denote the same concept",
            },
        ),
        status="pending",
    )
    analyzer = SensitivityAnalyzer(solver_timeout_ms=10000, budget=20)
    outcomes = analyzer.analyse(snapshot, [pending], results, verifier=verifier)
    assert outcomes
    outcome = outcomes[0]
    assert outcome.status == STATUS_CHANGES, outcome.reason
    assert outcome.affected_queries
    # the trial never wrote into the knowledge base
    assert snapshot.relations == ()
