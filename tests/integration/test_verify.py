"""The integration tests of M3: the mathematical verification.

These tests use the real Z3 backend, not a mock of it: the contract
asks for a real solver, a replayable witness and a real distinction
between the outcomes.  The business rules are constructed here, so that
every direction, every modality and every failure mode is decided by the
solver and not by a hard coded answer.

The cases are the ones the Issues name: direction, AND/OR, threshold,
several obligations, exception, permission, same name with a different
meaning, non applicability, an inconsistent background, an unknown, a
false empty truth, and the fact that a different input produces a
different formula and a different conclusion.
"""

from __future__ import annotations

import pytest

from policy_comparison.core.logic import (
    AndExpr,
    ApplyExpr,
    CmpExpr,
    ImpliesExpr,
    LiteralExpr,
    NotExpr,
    OrExpr,
    Rule,
    VarExpr,
)
from policy_comparison.core.records import (
    CanonicalConcept,
    Fact,
    KnowledgeSnapshot,
    LocalBundle,
    LocalConcept,
    LocalToCanonical,
)
from policy_comparison.core.types import (
    BOOL_TYPE,
    Binder,
    ConceptKind,
    ExprTypeKind,
    Modality,
    ParamSpec,
    RuleKind,
    Side,
    Signature,
    SourceRef,
    SourceSpan,
    ValueType,
)
from policy_comparison.verify.compliance import check_compliance
from policy_comparison.verify.equivalence import check_equivalence
from policy_comparison.verify.solver import Z3Solver

ENTITY = ValueType(kind=ExprTypeKind.ENTITY_TYPE)
RATIONAL = ValueType(kind=ExprTypeKind.RATIONAL, unit="fen")


def _var(name: str = "x") -> VarExpr:
    return VarExpr(name=name, type=ENTITY)


def _apply(symbol_id: str, *args) -> ApplyExpr:
    """The application of a predicate.

    The concepts of the fixture are unary predicates over an entity, so
    an application without an explicit argument gets the case variable
    of the clause.  This is the shape the compiler produces, and it is
    the shape the arity check of the encoder expects.
    """
    if not args:
        args = (_var(),)
    return ApplyExpr(symbol_id=symbol_id, args=tuple(args), type=BOOL_TYPE)


def _amount(symbol_id: str) -> ApplyExpr:
    return ApplyExpr(
        symbol_id=symbol_id,
        args=(_var(),),
        type=RATIONAL,
    )


def _true() -> LiteralExpr:
    return LiteralExpr(value=True, type=BOOL_TYPE)


def _false() -> LiteralExpr:
    return LiteralExpr(value=False, type=BOOL_TYPE)


def _concept(symbol_id: str, name: str, *, kind=ConceptKind.PREDICATE, params=(("x", ENTITY),), returns=BOOL_TYPE) -> CanonicalConcept:
    return CanonicalConcept(
        id=symbol_id,
        name=name,
        kind=kind,
        signature=Signature(
            params=tuple(ParamSpec(name=n, type=t) for n, t in params),
            returns=returns,
        ),
    )


def _rule(
    rule_id: str,
    *,
    side: Side,
    modality: Modality = Modality.OBLIGATION,
    activation=None,
    consequent=None,
    formula=None,
    binders=(),
    item_ids=("i1",),
    source_refs=(),
) -> Rule:
    if formula is None:
        formula = ImpliesExpr(args=(activation or _true(), consequent or _true()), type=BOOL_TYPE)
    return Rule(
        rule_id=rule_id,
        kind=RuleKind.NORM,
        modality=modality,
        side=side,
        item_ids=tuple(item_ids),
        binders=tuple(binders),
        formula=formula,
        activation=activation,
        consequent=consequent,
        source_refs=tuple(source_refs),
    )


def _snapshot(
    *,
    concepts=(),
    i_norms=(),
    e_norms=(),
    facts=(),
    local_to_canonical=(),
) -> KnowledgeSnapshot:
    return KnowledgeSnapshot(
        revision=0,
        canonical_symbols=tuple(concepts),
        local_to_canonical=tuple(local_to_canonical),
        b_facts=tuple(facts),
        i_norms=tuple(i_norms),
        e_norms=tuple(e_norms),
    )


def _solver() -> Z3Solver:
    return Z3Solver(timeout_ms=10000, keep_smt2=False)


# -- the compliance task ------------------------------------------------


def test_a_missing_internal_obligation_is_a_gap_candidate():
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:approve", "审批"),
        _concept("K:tender", "公开招标"),
    )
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
            consequent=_apply("K:tender"),
        ),
    )
    results = check_compliance(
        _snapshot(concepts=concepts, i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    assert len(results) == 1
    result = results[0]
    assert result.status == "sat"
    assert result.disposition == "gap_candidate"
    assert result.witness is not None
    assert result.replay_status == "replayed"


def test_an_entailed_requirement_is_covered():
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:approve", "审批"),
    )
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
    )
    results = check_compliance(
        _snapshot(concepts=concepts, i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    assert results[0].status == "unsat"
    assert results[0].disposition == "covered"


def test_a_threshold_is_a_comparison_and_not_an_implication():
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:amount", "采购金额", returns=RATIONAL),
        _concept("K:tender", "公开招标"),
    )
    threshold = CmpExpr(
        op="gt",
        args=(
            _amount("K:amount"),
            LiteralExpr(value=100000000, type=RATIONAL),
        ),
        type=BOOL_TYPE,
    )
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            activation=AndExpr(args=(threshold, _apply("K:p")), type=BOOL_TYPE),
            consequent=_apply("K:tender"),
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            activation=_apply("K:p"),
            consequent=_apply("K:tender"),
        ),
    )
    results = check_compliance(
        _snapshot(concepts=concepts, i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    # the internal rule only binds the obligation above the threshold,
    # so the target is not entailed: the threshold is really a
    # comparison and it really restricts the obligation
    assert results[0].status == "sat"
    assert results[0].disposition == "gap_candidate"
    assert results[0].witness is not None
    assert results[0].witness is not None
    assert results[0].witness.assignments


def test_a_prohibition_is_not_an_obligation():
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:split", "拆分采购"),
    )
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            modality=Modality.PROHIBITION,
            activation=_apply("K:p"),
            consequent=_apply("K:split"),
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            modality=Modality.PROHIBITION,
            activation=_apply("K:p"),
            consequent=_apply("K:split"),
        ),
    )
    results = check_compliance(
        _snapshot(concepts=concepts, i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    assert results[0].status == "unsat"
    assert results[0].disposition == "covered"


def test_a_permission_is_not_treated_as_an_obligation():
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:split", "拆分采购"),
    )
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            modality=Modality.PERMISSION,
            activation=_apply("K:p"),
            consequent=_apply("K:split"),
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            modality=Modality.PERMISSION,
            activation=_apply("K:p"),
            consequent=_apply("K:split"),
        ),
    )
    results = check_compliance(
        _snapshot(concepts=concepts, i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    # a permission is not an obligation: it is never a gap
    assert results[0].disposition not in ("gap_candidate", "conflict")
    # no internal prohibition speaks about the permitted action, so the
    # permission can neither be confirmed nor refuted: it stays undecided
    # instead of claiming that the right is protected
    assert results[0].disposition == "permission_unverified"
    assert results[0].status == "unknown"


def test_a_permission_that_the_internal_system_forbids_is_restricted():
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:split", "拆分采购"),
    )
    # the internal system forbids the split for every project
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            modality=Modality.PROHIBITION,
            activation=_true(),
            consequent=_apply("K:split"),
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            modality=Modality.PERMISSION,
            activation=_apply("K:p"),
            consequent=_apply("K:split"),
        ),
    )
    results = check_compliance(
        _snapshot(concepts=concepts, i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    # the internal system forbids what the external rule permits: this
    # is a difference of its own kind and not an obligation gap
    assert results[0].disposition == "permission_restricted"
    # the scenario in which the permission is used is one that the
    # internal rules exclude
    assert results[0].status == "sat"
    assert results[0].witness is not None


def test_a_target_that_the_background_empties_is_not_applicable():
    """The activation is empty in the background alone.

    The background states that no project is a procurement project, so
    the activation of the target can never hold.  The target itself does
    not apply, and the two reasons are kept apart: this is not the
    internal system rejecting an applicable scenario.
    """
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:approve", "审批"),
    )
    facts = (
        Fact(id="bg1", expr=NotExpr(args=(_apply("K:p"),), type=BOOL_TYPE)),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            activation=_apply("K:p"),
            consequent=_apply("K:approve"),
        ),
    )
    results = check_compliance(
        _snapshot(concepts=concepts, facts=facts, e_norms=external),
        solver=_solver(),
    )
    assert results[0].disposition == "not_applicable"
    assert results[0].status == "unsat"


def test_the_internal_rules_that_exclude_the_applicable_scenario_are_a_finding():
    """The activation holds in the background but not with the internal rules.

    The internal system forbids the split, so every applicable scenario
    is excluded by the internal system.  That is a finding about the
    internal system, and it is NOT the same as a target that does not
    apply: the two reasons are decided separately.
    """
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:split", "拆分采购"),
        _concept("K:tender", "公开招标"),
    )
    # the internal system forbids the split for every project
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            modality=Modality.PROHIBITION,
            activation=_true(),
            consequent=_apply("K:split"),
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            activation=AndExpr(args=(_apply("K:p"), _apply("K:split")), type=BOOL_TYPE),
            consequent=_apply("K:tender"),
        ),
    )
    results = check_compliance(
        _snapshot(concepts=concepts, i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    assert results[0].disposition == "excluded_by_internal"
    assert results[0].status == "unsat"
    # the rule that takes part is recorded, not only the target
    assert "i1|internal|r0" in results[0].all_input_rule_ids
    assert "i1|external|r0" in results[0].all_input_rule_ids


def test_an_inconsistent_background_is_reported_and_not_covered():
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:approve", "审批"),
    )
    facts = (
        Fact(id="bg1", expr=_apply("K:p")),
        Fact(id="bg2", expr=NotExpr(args=(_apply("K:p"),), type=BOOL_TYPE)),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            activation=_apply("K:p"),
            consequent=_apply("K:approve"),
        ),
    )
    results = check_compliance(
        _snapshot(concepts=concepts, facts=facts, e_norms=external),
        solver=_solver(),
    )
    assert results[0].disposition == "inconsistent_background"
    assert results[0].status == "unsat"


def test_an_inconsistent_internal_system_is_reported_and_not_covered():
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:approve", "审批"),
    )
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            activation=_true(),
            consequent=_apply("K:approve"),
        ),
        _rule(
            "i1|internal|r1",
            side=Side.INTERNAL,
            modality=Modality.PROHIBITION,
            activation=_true(),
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
    )
    results = check_compliance(
        _snapshot(concepts=concepts, i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    assert results[0].disposition == "inconsistent_internal"


def test_one_unsupported_rule_does_not_collapse_the_whole_domain():
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:approve", "审批"),
        _concept("K:tender", "公开招标"),
    )
    # a rule with a symbol that the concept library does not contain
    broken = _rule(
        "i1|external|rbroken",
        side=Side.EXTERNAL,
        activation=_apply("K:missing"),
        consequent=_apply("K:tender"),
    )
    good = _rule(
        "i1|external|r0",
        side=Side.EXTERNAL,
        activation=_apply("K:p"),
        consequent=_apply("K:tender"),
    )
    results = check_compliance(
        _snapshot(concepts=concepts, e_norms=(broken, good)),
        solver=_solver(),
    )
    # every target keeps its own result
    assert len(results) == 2
    by_rule = {r.target_rule_id: r for r in results}
    assert by_rule["i1|external|rbroken"].status == "unsupported"
    assert by_rule["i1|external|r0"].status in ("sat", "unsat")


def test_the_and_or_direction_is_decided_by_the_solver():
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:a", "条件甲"),
        _concept("K:b", "条件乙"),
        _concept("K:approve", "审批"),
    )
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            activation=AndExpr(args=(_apply("K:a"), _apply("K:b")), type=BOOL_TYPE),
            consequent=_apply("K:approve"),
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            activation=OrExpr(args=(_apply("K:a"), _apply("K:b")), type=BOOL_TYPE),
            consequent=_apply("K:approve"),
        ),
    )
    results = check_compliance(
        _snapshot(concepts=concepts, i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    # an OR in the target is wider than an AND in the internal rule:
    # the target is not entailed, and the solver decides it
    assert results[0].disposition == "gap_candidate"
    # the other way round the target is entailed, because the internal
    # rule binds every case of the target
    internal_or = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            activation=OrExpr(args=(_apply("K:a"), _apply("K:b")), type=BOOL_TYPE),
            consequent=_apply("K:approve"),
        ),
    )
    external_and = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            activation=AndExpr(args=(_apply("K:a"), _apply("K:b")), type=BOOL_TYPE),
            consequent=_apply("K:approve"),
        ),
    )
    other = check_compliance(
        _snapshot(concepts=concepts, i_norms=internal_or, e_norms=external_and),
        solver=_solver(),
    )
    assert other[0].disposition == "covered"


def test_a_different_threshold_produces_a_different_conclusion():
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:amount", "采购金额", returns=RATIONAL),
        _concept("K:tender", "公开招标"),
    )

    def run(limit: int):
        threshold = CmpExpr(
            op="gt",
            args=(_amount("K:amount"), LiteralExpr(value=limit, type=RATIONAL)),
            type=BOOL_TYPE,
        )
        internal = (
            _rule(
                "i1|internal|r0",
                side=Side.INTERNAL,
                activation=threshold,
                consequent=_apply("K:tender"),
            ),
        )
        external = (
            _rule(
                "i1|external|r0",
                side=Side.EXTERNAL,
                activation=_apply("K:p"),
                consequent=_apply("K:tender"),
            ),
        )
        results = check_compliance(
            _snapshot(concepts=concepts, i_norms=internal, e_norms=external),
            solver=_solver(),
        )
        return results[0]

    assert run(100000000).disposition == "gap_candidate"
    # with no threshold at all the obligation binds every project
    concepts_only = (
        _concept("K:p", "采购项目"),
        _concept("K:tender", "公开招标"),
    )
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            activation=_true(),
            consequent=_apply("K:tender"),
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            activation=_apply("K:p"),
            consequent=_apply("K:tender"),
        ),
    )
    covered = check_compliance(
        _snapshot(concepts=concepts_only, i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    assert covered[0].disposition == "covered"


# -- the equivalence task ----------------------------------------------


def _bundle(role: str, rule: Rule, symbol: str) -> LocalBundle:
    concept = LocalConcept(
        local_id="i1|" + role + "|c0",
        item_id="i1",
        role=role,
        name="审批",
        kind=ConceptKind.PREDICATE,
        signature=Signature(
            params=(ParamSpec(name="x", type=ENTITY),),
            returns=BOOL_TYPE,
        ),
        source_refs=(
            SourceRef(
                doc_id="d",
                item_id="i1",
                quote="原文片段",
                span=SourceSpan(start=0, end=4),
            ),
        ),
    )
    return LocalBundle(
        item_id="i1",
        side=Side.EXTERNAL,
        role=role,
        concepts=(concept,),
        rules=(rule,),
    )


def _equiv_snapshot() -> KnowledgeSnapshot:
    return _snapshot(
        concepts=(_concept("K:c0", "审批"),),
        local_to_canonical=(
            LocalToCanonical(
                local_id="i1|A|c0",
                canonical_id="K:c0",
                status="merged",
            ),
        ),
    )


def test_two_identical_formalisations_are_equivalent():
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        activation=_apply("i1|A|c0"),
        consequent=_apply("i1|A|c0"),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        activation=_apply("i1|B|c0"),
        consequent=_apply("i1|B|c0"),
    )
    results = check_equivalence(
        _equiv_snapshot(),
        [_bundle("A", rule_a, "i1|A|c0")],
        [_bundle("B", rule_b, "i1|B|c0")],
        mapping={"i1|B|c0": "K:c0"},
        solver=_solver(),
    )
    assert len(results) == 1
    assert results[0].status == "unsat"
    assert results[0].disposition == "equivalent"


def test_two_different_formalisations_are_not_equivalent():
    concepts = (
        _concept("K:c0", "审批"),
        _concept("K:c1", "批准"),
    )
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        activation=_apply("i1|A|c0"),
        consequent=_apply("i1|A|c0"),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        activation=_apply("i1|B|c0"),
        consequent=_apply("i1|B|c1"),
    )
    snapshot = KnowledgeSnapshot(
        revision=0,
        canonical_symbols=concepts,
        local_to_canonical=(
            LocalToCanonical(local_id="i1|A|c0", canonical_id="K:c0", status="merged"),
            LocalToCanonical(local_id="i1|A|c1", canonical_id="K:c1", status="merged"),
        ),
    )
    results = check_equivalence(
        snapshot,
        [_bundle("A", rule_a, "i1|A|c0")],
        [_bundle("B", rule_b, "i1|B|c0")],
        mapping={"i1|B|c0": "K:c0", "i1|B|c1": "K:c1"},
        solver=_solver(),
    )
    assert results[0].status == "sat"
    assert results[0].disposition == "not_equivalent"
    assert results[0].witness is not None
    assert results[0].replay_status == "replayed"


def test_a_modality_difference_is_reported_as_a_disagreement():
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        activation=_apply("i1|A|c0"),
        consequent=_apply("i1|A|c0"),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        modality=Modality.PROHIBITION,
        activation=_apply("i1|B|c0"),
        consequent=_apply("i1|B|c0"),
    )
    results = check_equivalence(
        _equiv_snapshot(),
        [_bundle("A", rule_a, "i1|A|c0")],
        [_bundle("B", rule_b, "i1|B|c0")],
        mapping={"i1|B|c0": "K:c0"},
        solver=_solver(),
    )
    assert results[0].disposition == "modality_disagreement"
    assert results[0].status == "unknown"


def test_a_symbol_that_is_not_aligned_is_not_comparable():
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        activation=_apply("i1|A|c0"),
        consequent=_apply("i1|A|c0"),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        activation=_apply("i1|B|c0"),
        consequent=_apply("i1|B|c0"),
    )
    results = check_equivalence(
        _equiv_snapshot(),
        [_bundle("A", rule_a, "i1|A|c0")],
        [_bundle("B", rule_b, "i1|B|c0")],
        mapping={},
        solver=_solver(),
    )
    assert results[0].disposition == "not_aligned"
    assert results[0].status == "unsupported"


# -- the scope of a regulation -------------------------------------------


def _scope_domain(*, with_scope: bool = True):
    """A regulation with a scope, an obligation and an internal rule.

    The external regulation applies to the projects of the first class
    and demands that every project of that class is approved.  The
    internal system approves exactly the projects of that class.
    """
    concepts = (
        _concept("K:p", "采购项目", kind=ConceptKind.ENTITY_TYPE),
        _concept("K:reg", "本规范", kind=ConceptKind.ENTITY_TYPE),
        _concept("K:class1", "一类项目"),
        _concept(
            "K:applies",
            "适用",
            kind=ConceptKind.ACTION,
            params=(("norm", ENTITY), ("project", ENTITY)),
        ),
        _concept("K:approve", "审批"),
    )
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            activation=AndExpr(
                args=(_apply("K:class1"), _apply("K:p")), type=BOOL_TYPE
            ),
            consequent=_apply("K:approve"),
            binders=(Binder(name="x", type=ENTITY, concept_id="K:p"),),
        ),
    )
    external = [
        _rule(
            "e1|external|r0",
            side=Side.EXTERNAL,
            modality=Modality.OBLIGATION,
            activation=_apply("K:p"),
            consequent=_apply("K:approve"),
            binders=(Binder(name="x", type=ENTITY, concept_id="K:p"),),
            item_ids=("e1",),
            source_refs=(
                SourceRef(doc_id="d1", item_id="e1", quote="项目应当报总经理审批"),
            ),
        ),
    ]
    if with_scope:
        external.append(
            _rule(
                "e2|external|r0",
                side=Side.EXTERNAL,
                modality=Modality.CONSTITUTIVE,
                activation=_apply("K:class1", _var("p")),
                consequent=_apply("K:applies", _var("n"), _var("p")),
                binders=(
                    Binder(
                        name="n",
                        type=ENTITY,
                        concept_id="K:reg",
                        quantification="definite",
                        referent="本规范",
                    ),
                    Binder(name="p", type=ENTITY, concept_id="K:p"),
                ),
                item_ids=("e2",),
                source_refs=(
                    SourceRef(doc_id="d1", item_id="e2", quote="本规范适用于一类项目"),
                ),
            )
        )
    return _snapshot(concepts=concepts, i_norms=internal, e_norms=tuple(external))


def test_the_scope_of_a_regulation_is_not_a_requirement_of_its_own():
    """The applicability declaration is not a goal of the internal rules.

    The internal rules are not asked to restate the applicability of
    the external regulation: the clause that states it is the
    condition under which the obligations of that regulation take
    effect, and it never becomes a gap of its own.
    """
    results = check_compliance(_scope_domain(), solver=_solver())
    scope_rows = [
        result for result in results if result.target_item_ids == ("e2",)
    ]
    assert len(scope_rows) == 1
    assert scope_rows[0].disposition == "scope_condition"
    assert scope_rows[0].status == "unknown"
    # the scope is not a requirement: there is no gap that asks the
    # internal rules to entail the applicability of the regulation
    assert not [
        result for result in results if result.disposition == "gap_candidate"
        and result.target_item_ids == ("e2",)
    ]
    # the obligation of the same regulation is checked with the scope
    # as its condition
    obligations = [result for result in results if result.target_item_ids == ("e1",)]
    assert len(obligations) == 1
    assert "e2|external|r0" in obligations[0].all_input_rule_ids


def test_the_scope_of_a_regulation_binds_the_obligations_of_that_regulation():
    """The scope is the condition under which the obligation takes effect.

    The internal system approves the projects the regulation applies to.
    With the scope of the regulation the obligation binds exactly
    those projects and is covered; without it the obligation would
    reach every project and would be a gap.
    """
    with_scope = check_compliance(_scope_domain(), solver=_solver())
    obligation = [result for result in with_scope if result.target_item_ids == ("e1",)][0]
    assert obligation.disposition == "covered"

    without_scope = check_compliance(
        _scope_domain(with_scope=False), solver=_solver()
    )
    obligation = [
        result for result in without_scope if result.target_item_ids == ("e1",)
    ][0]
    assert obligation.disposition == "gap_candidate"
