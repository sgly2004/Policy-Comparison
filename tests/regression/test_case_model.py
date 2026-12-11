"""The regression tests of the case model of the verification.

The case model of the run has one object per concept, and the rules of
the domain that bind the same concept speak about the same object of
that case.  A conclusion that is made in this model is a statement about
that case, and every result says so.

The cases are the ones the review named: two versions of a clause that
bind different objects are not comparable, a version whose object is not
in the shared library is not comparable either, a renaming of a variable
does not break the comparison, two binders that the roles cannot tell
apart leave the rule out of the domain, and the merge that the model
performs is audited instead of being silent.

Every case is decided by the real solver and the real compiler.  No
expected answer is hard coded in the implementation.
"""

from __future__ import annotations

from policy_comparison.core.logic import ApplyExpr, ImpliesExpr, Rule, VarExpr
from policy_comparison.core.records import (
    CanonicalConcept,
    KnowledgeSnapshot,
    LocalBundle,
    LocalConcept,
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


def _var(name: str = "x") -> VarExpr:
    return VarExpr(name=name, type=ENTITY)


def _apply(symbol_id: str, *args) -> ApplyExpr:
    return ApplyExpr(symbol_id=symbol_id, args=tuple(args) or (_var(),), type=BOOL_TYPE)


def _concept(
    symbol_id: str, name: str, *, kind=ConceptKind.PREDICATE, params=()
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


def _rule(
    rule_id: str,
    *,
    side: Side,
    modality: Modality = Modality.OBLIGATION,
    guard,
    body,
    binders=(),
) -> Rule:
    formula = ImpliesExpr(args=(guard, body), type=BOOL_TYPE)
    return Rule(
        rule_id=rule_id,
        kind=RuleKind.NORM,
        modality=modality,
        side=side,
        item_ids=(rule_id.split("|")[0],),
        binders=tuple(binders),
        formula=formula,
        activation=guard,
        consequent=body,
    )


def _snapshot(*, concepts=(), i_norms=(), e_norms=()) -> KnowledgeSnapshot:
    return KnowledgeSnapshot(
        revision=0,
        canonical_symbols=tuple(concepts),
        i_norms=tuple(i_norms),
        e_norms=tuple(e_norms),
    )


def _solver() -> Z3Solver:
    return Z3Solver(timeout_ms=10000, keep_smt2=False)


def _bundle(role: str, rule: Rule) -> LocalBundle:
    concept = LocalConcept(
        local_id="i1|" + role + "|c0",
        item_id="i1",
        role=role,
        name="供应商",
        kind=ConceptKind.ENTITY_TYPE,
        signature=Signature(params=(), returns=ENTITY),
        source_refs=(
            SourceRef(doc_id="d", item_id="i1", quote="原文片段", span=SourceSpan(start=0, end=4)),
        ),
    )
    return LocalBundle(
        item_id="i1",
        side=Side.EXTERNAL,
        role=role,
        concepts=(concept,),
        rules=(rule,),
        status="complete",
    )


def _concepts() -> tuple:
    return (
        _concept("K:s", "供应商", kind=ConceptKind.ENTITY_TYPE),
        _concept("K:t", "投标人", kind=ConceptKind.ENTITY_TYPE),
        _concept("K:approve", "审批", params=(("x", ENTITY),)),
    )


# -- the two versions have to bind the same objects ------------------------


def test_two_versions_that_bind_different_objects_are_not_comparable():
    """The versions of a clause that bind different objects do not compare.

    One version speaks about the supplier and the other about the
    bidder.  A verdict computed over them would be a verdict about two
    different situations, so the comparison says that it cannot be made.
    """
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("x")),
        body=_apply("K:approve", _var("x")),
        binders=(Binder(name="x", type=ENTITY, concept_id="K:s"),),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("y")),
        body=_apply("K:approve", _var("y")),
        binders=(Binder(name="y", type=ENTITY, concept_id="K:t"),),
    )
    results = check_equivalence(
        _snapshot(concepts=_concepts(), i_norms=(rule_a,)),
        [_bundle("A", rule_a)],
        [_bundle("B", rule_b)],
        mapping={},
        solver=_solver(),
    )
    assert results[0].disposition == "not_comparable", results[0].note
    assert "different objects" in results[0].note


def test_two_versions_that_bind_the_same_objects_are_compared():
    """The same objects on both sides: the comparison is made.

    This is the counterpart of the case above: the admission condition
    may not swallow the clauses that do bind the same objects.
    """
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("x")),
        body=_apply("K:approve", _var("x")),
        binders=(Binder(name="x", type=ENTITY, concept_id="K:s"),),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("y")),
        body=_apply("K:approve", _var("y")),
        binders=(Binder(name="y", type=ENTITY, concept_id="K:s"),),
    )
    results = check_equivalence(
        _snapshot(concepts=_concepts(), i_norms=(rule_a,)),
        [_bundle("A", rule_a)],
        [_bundle("B", rule_b)],
        mapping={},
        solver=_solver(),
    )
    assert results[0].disposition == "equivalent", results[0].note


def test_a_renamed_variable_does_not_break_the_comparison():
    """The name of a variable is not part of the meaning of a rule.

    The two versions use different names for the same object, and the
    comparison still sees one object.
    """
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("x")),
        body=_apply("K:approve", _var("x")),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("y")),
        body=_apply("K:approve", _var("y")),
    )
    results = check_equivalence(
        _snapshot(concepts=_concepts(), i_norms=(rule_a,)),
        [_bundle("A", rule_a)],
        [_bundle("B", rule_b)],
        mapping={},
        solver=_solver(),
    )
    assert results[0].disposition == "equivalent", results[0].note


def test_an_object_outside_the_shared_library_is_not_comparable():
    """An object the shared library does not contain cannot be compared.

    Both versions bind the same concept, but the concept is not in the
    shared space, so the two sides cannot be linked to one object of the
    case.
    """
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("x")),
        body=_apply("K:approve", _var("x")),
        binders=(Binder(name="x", type=ENTITY, concept_id="K:unknown"),),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("y")),
        body=_apply("K:approve", _var("y")),
        binders=(Binder(name="y", type=ENTITY, concept_id="K:unknown"),),
    )
    results = check_equivalence(
        _snapshot(concepts=_concepts(), i_norms=(rule_a,)),
        [_bundle("A", rule_a)],
        [_bundle("B", rule_b)],
        mapping={},
        solver=_solver(),
    )
    assert results[0].disposition == "not_comparable", results[0].note
    assert "shared concept library" in results[0].note


# -- the case model says what it does --------------------------------------


def test_every_result_states_the_case_model_it_was_decided_in():
    """A conclusion of the single case model is scoped to that case."""
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            guard=_apply("K:approve", _var("x")),
            body=_apply("K:approve", _var("x")),
            binders=(Binder(name="x", type=ENTITY, concept_id="K:s"),),
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            guard=_apply("K:approve", _var("x")),
            body=_apply("K:approve", _var("x")),
            binders=(Binder(name="x", type=ENTITY, concept_id="K:s"),),
        ),
    )
    results = check_compliance(
        _snapshot(concepts=_concepts(), i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    assert results
    for result in results:
        assert any("single case model" in text for text in result.limitations), (
            result.limitations
        )


def test_the_merge_of_the_case_model_is_audited():
    """What the model merges is visible in the result.

    A concept that two clauses bind denotes one actor of the case in
    both of them.  The audit names it, so that the merge is a declared
    assumption and not a silent one.
    """
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            guard=_apply("K:approve", _var("x")),
            body=_apply("K:approve", _var("x")),
            binders=(Binder(name="x", type=ENTITY, concept_id="K:s"),),
        ),
        _rule(
            "i2|internal|r0",
            side=Side.INTERNAL,
            guard=_apply("K:approve", _var("x")),
            body=_apply("K:approve", _var("x")),
            binders=(Binder(name="x", type=ENTITY, concept_id="K:s"),),
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            guard=_apply("K:approve", _var("x")),
            body=_apply("K:approve", _var("x")),
            binders=(Binder(name="x", type=ENTITY, concept_id="K:s"),),
        ),
    )
    results = check_compliance(
        _snapshot(concepts=_concepts(), i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    assert results
    audit = [text for text in results[0].limitations if "bound by more than one clause" in text]
    assert audit, results[0].limitations


def test_two_binders_that_the_roles_cannot_tell_apart_leave_the_domain():
    """A rule without a binding identity does not enter the domain.

    Two binders of the same concept that play the same role are
    interchangeable: the formula does not say which of them is the
    first one.  The rule is left out of the domain and the reason is
    recorded; the domain does not collapse, and the rule does not
    produce a verdict of its own.
    """
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            guard=_apply("K:approve", _var("x")),
            body=_apply("K:approve", _var("y")),
            binders=(
                Binder(name="x", type=ENTITY, concept_id="K:s"),
                Binder(name="y", type=ENTITY, concept_id="K:s"),
            ),
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            guard=_apply("K:approve", _var("x")),
            body=_apply("K:approve", _var("x")),
            binders=(Binder(name="x", type=ENTITY, concept_id="K:s"),),
        ),
    )
    results = check_compliance(
        _snapshot(concepts=_concepts(), i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    assert results
    omitted = [text for text in results[0].limitations if "could not be encoded" in text]
    assert omitted, results[0].limitations
    assert "i1|internal|r0" in omitted[0]
