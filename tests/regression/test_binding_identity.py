"""The regression tests of the binding identity and of the shared knowledge.

The cases are the ones the Issues name: two objects of the same concept
are two objects, an alpha renaming changes nothing, the same object is
shared across the rules, the two independent formalisations are
compared on the same object, a requirement of the external system is
never the premise that proves it, a protected permission is not
respected by one allowed scenario, and a partial formalisation is not
a whole equivalence.

Every case is decided by the real solver and the real compiler.  No
expected answer is hard coded in the implementation.
"""

from __future__ import annotations

from policy_comparison.canonicalize.reconcile import signature_compatible
from policy_comparison.core.logic import (
    AndExpr,
    ApplyExpr,
    CmpExpr,
    ImpliesExpr,
    NotExpr,
    Rule,
    VarExpr,
)
from policy_comparison.core.records import (
    CanonicalConcept,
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
from policy_comparison.verify.encode import Encoder
from policy_comparison.verify.equivalence import check_equivalence
from policy_comparison.verify.solver import Z3Solver

ENTITY = ValueType(kind=ExprTypeKind.ENTITY_TYPE)
INTEGER = ValueType(kind=ExprTypeKind.INT)


def _var(name: str = "x") -> VarExpr:
    return VarExpr(name=name, type=ENTITY)


def _apply(symbol_id: str, *args) -> ApplyExpr:
    return ApplyExpr(symbol_id=symbol_id, args=tuple(args) or (_var(),), type=BOOL_TYPE)


def _concept(symbol_id: str, name: str, *, kind=ConceptKind.PREDICATE, params=()) -> CanonicalConcept:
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
    kind: RuleKind = RuleKind.NORM,
) -> Rule:
    formula = ImpliesExpr(args=(guard, body), type=BOOL_TYPE)
    return Rule(
        rule_id=rule_id,
        kind=kind,
        modality=modality,
        side=side,
        item_ids=(rule_id.split("|")[0],),
        binders=tuple(binders),
        formula=formula,
        activation=guard,
        consequent=body,
    )


def _snapshot(*, concepts=(), i_norms=(), e_norms=(), facts=(), relations=(), local_to_canonical=()) -> KnowledgeSnapshot:
    return KnowledgeSnapshot(
        revision=0,
        canonical_symbols=tuple(concepts),
        relations=tuple(relations),
        b_facts=tuple(facts),
        i_norms=tuple(i_norms),
        e_norms=tuple(e_norms),
        local_to_canonical=tuple(local_to_canonical),
    )


def _solver() -> Z3Solver:
    return Z3Solver(timeout_ms=10000, keep_smt2=False)


def _bundle(role: str, rule: Rule, *, status: str = "complete") -> LocalBundle:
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
        status=status,
    )


# -- the binding identity -------------------------------------------------


def test_two_binders_of_the_same_concept_are_two_objects():
    """The concept is not the identity of a variable.

    A rule that says that two suppliers differ is only satisfiable when
    the two binders are two different objects.  With one shared case
    variable the rule would be empty and the solver would say so.
    """
    concepts = (
        _concept("K:s", "供应商", kind=ConceptKind.ENTITY_TYPE),
        _concept("K:approved", "已批准", params=(("x", ENTITY),)),
    )
    guard = NotExpr(
        args=(
            CmpExpr(
                op="eq",
                args=(_var("x"), _var("y")),
                type=BOOL_TYPE,
            ),
        ),
        type=BOOL_TYPE,
    )
    rule = _rule(
        "i1|A|r0",
        side=Side.INTERNAL,
        guard=guard,
        body=_apply("K:approved", _var("x")),
        binders=(
            Binder(name="x", type=ENTITY, concept_id="K:s"),
            Binder(name="y", type=ENTITY, concept_id="K:s"),
        ),
    )
    snapshot = _snapshot(concepts=concepts)
    encoder = Encoder(snapshot, rules=[rule], name="two-objects")
    query = encoder.build()
    solver = _solver()
    session = solver.session(list(query.assumptions.items()), name="two-objects")
    outcome = session.check("two-objects")
    assert outcome.status == "sat", outcome.reason


def test_an_alpha_renaming_changes_nothing():
    """The name of a variable is not part of the meaning of a rule."""
    concepts = (
        _concept("K:s", "供应商", kind=ConceptKind.ENTITY_TYPE),
        _concept("K:approved", "已批准", params=(("x", ENTITY),)),
    )
    guard = NotExpr(
        args=(
            CmpExpr(op="eq", args=(_var("x"), _var("y")), type=BOOL_TYPE),
        ),
        type=BOOL_TYPE,
    )

    def build(first: str, second: str) -> str:
        rule = _rule(
            "i1|A|r0",
            side=Side.INTERNAL,
            guard=guard,
            body=_apply("K:approved", _var(first)),
            binders=(
                Binder(name=first, type=ENTITY, concept_id="K:s"),
                Binder(name=second, type=ENTITY, concept_id="K:s"),
            ),
        )
        snapshot = _snapshot(concepts=concepts)
        encoder = Encoder(snapshot, rules=[rule], name="renaming")
        query = encoder.build()
        solver = _solver()
        session = solver.session(list(query.assumptions.items()), name="renaming")
        return session.check("renaming").status

    assert build("x", "y") == build("u", "v")


def test_the_same_concept_is_the_same_object_across_the_rules():
    """The object of a chain of rules is one object."""
    concepts = (
        _concept("K:s", "供应商", kind=ConceptKind.ENTITY_TYPE),
        _concept("K:has_cert", "有资质", params=(("x", ENTITY),)),
        _concept("K:approved", "已批准", params=(("x", ENTITY),)),
    )
    binder = (Binder(name="x", type=ENTITY, concept_id="K:s"),)
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            guard=_apply("K:has_cert", _var("x")),
            body=_apply("K:approved", _var("x")),
            binders=binder,
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            guard=_apply("K:has_cert", _var("x")),
            body=_apply("K:approved", _var("x")),
            binders=binder,
        ),
    )
    results = check_compliance(
        _snapshot(
            concepts=concepts,
            i_norms=internal,
            e_norms=external,
        ),
        solver=_solver(),
    )
    assert results[0].disposition == "covered"


def test_the_two_versions_are_compared_on_the_same_object():
    """The binder of the independent version is bound to the same object.

    The binder of the independent version carries a local concept id.
    The alignment has to carry it into the shared symbol space, or the
    two versions would be compared on two different objects.
    """
    concepts = (
        _concept("K:s", "供应商", kind=ConceptKind.ENTITY_TYPE),
        _concept("K:approved", "已批准", params=(("x", ENTITY),)),
    )
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approved", _var("x")),
        body=_apply("K:approved", _var("x")),
        binders=(Binder(name="x", type=ENTITY, concept_id="K:s"),),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        guard=_apply("i1|B|c1", _var("x")),
        body=_apply("i1|B|c1", _var("x")),
        binders=(Binder(name="x", type=ENTITY, concept_id="i1|B|c0"),),
    )
    snapshot = _snapshot(
        concepts=concepts,
        i_norms=(rule_a,),
        local_to_canonical=(
            LocalToCanonical(local_id="i1|A|c0", canonical_id="K:s", status="merged"),
            LocalToCanonical(local_id="i1|A|c1", canonical_id="K:approved", status="merged"),
        ),
    )
    results = check_equivalence(
        snapshot,
        [_bundle("A", rule_a)],
        [_bundle("B", rule_b)],
        mapping={"i1|B|c0": "K:s", "i1|B|c1": "K:approved"},
        solver=_solver(),
    )
    assert results[0].disposition == "equivalent", results[0].note


def test_a_partial_formalisation_is_not_a_whole_equivalence():
    """A partial formalisation only compares the part it compiled."""
    concepts = (_concept("K:approved", "已批准", params=(("x", ENTITY),),),)
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approved"),
        body=_apply("K:approved"),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        guard=_apply("i1|B|c0"),
        body=_apply("i1|B|c0"),
    )
    snapshot = _snapshot(
        concepts=concepts,
        i_norms=(rule_a,),
        local_to_canonical=(
            LocalToCanonical(local_id="i1|A|c0", canonical_id="K:approved", status="merged"),
        ),
    )
    results = check_equivalence(
        snapshot,
        [_bundle("A", rule_a)],
        [_bundle("B", rule_b, status="partial")],
        mapping={"i1|B|c0": "K:approved"},
        solver=_solver(),
    )
    assert results[0].disposition == "equivalent_partial", results[0].note


# -- the shared knowledge -------------------------------------------------


def test_an_external_requirement_is_not_a_premise_of_the_domain():
    """The requirement that is checked is never the premise that proves it.

    The external system states that every supplier is a supplier.  If
    that statement entered the domain, the internal obligation would be
    forced and the target would look covered.  It must not.
    """
    concepts = (
        _concept("K:s", "供应商", kind=ConceptKind.ENTITY_TYPE),
        _concept("K:qualified", "合格", params=(("x", ENTITY),)),
        _concept("K:approved", "已批准", params=(("x", ENTITY),)),
        _concept("K:participate", "参与", params=(("x", ENTITY),)),
    )
    binder = (Binder(name="x", type=ENTITY, concept_id="K:s"),)
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            guard=_apply("K:approved", _var("x")),
            body=_apply("K:participate", _var("x")),
            binders=binder,
        ),
    )
    external_target = _rule(
        "i1|external|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:qualified", _var("x")),
        body=_apply("K:participate", _var("x")),
        binders=binder,
    )
    external_fact = Rule(
        rule_id="i1|external|f0",
        kind=RuleKind.FACT,
        modality=Modality.CONSTITUTIVE,
        side=Side.EXTERNAL,
        item_ids=("i1",),
        binders=binder,
        formula=_apply("K:approved", _var("x")),
    )
    results = check_compliance(
        _snapshot(
            concepts=concepts,
            i_norms=internal,
            e_norms=(external_target, external_fact),
        ),
        solver=_solver(),
    )
    target = [r for r in results if r.target_rule_id == "i1|external|r0"][0]
    # the internal rule does not entail the target: the target is a gap
    assert target.disposition == "gap_candidate", target.note


def test_a_permission_is_restricted_when_the_internal_system_forbids_it():
    """A permission protects a right, and one allowed case is not enough.

    The internal system forbids what the external rule permits, so the
    right is not carried over: the scenario in which the permitted
    action and the forbidden behaviour hold together is a candidate
    finding and not a business verdict.
    """
    concepts = (
        _concept("K:s", "供应商", kind=ConceptKind.ENTITY_TYPE),
        _concept("K:qualified", "合格", params=(("x", ENTITY),)),
        _concept("K:participate", "参与", params=(("x", ENTITY),)),
        _concept("K:beijing", "北京", params=(("x", ENTITY),)),
    )
    binder = (Binder(name="x", type=ENTITY, concept_id="K:s"),)
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            modality=Modality.PROHIBITION,
            guard=_apply("K:participate", _var("x")),
            body=_apply("K:beijing", _var("x")),
            binders=binder,
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            modality=Modality.PERMISSION,
            guard=_apply("K:qualified", _var("x")),
            body=_apply("K:participate", _var("x")),
            binders=binder,
        ),
    )
    results = check_compliance(
        _snapshot(concepts=concepts, i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    assert results[0].disposition == "permission_restricted", results[0].note
    assert results[0].witness is not None


def test_a_permission_the_internal_system_does_not_touch_stays_unverified():
    """A permission that no internal prohibition speaks about is undecided.

    The internal system may forbid the permitted action in words that the
    shared symbol space does not link to it.  The absence of a linked
    prohibition is therefore not a proof that the right is protected:
    the permission stays unverified instead of being reported as
    respected.
    """
    concepts = (
        _concept("K:s", "供应商", kind=ConceptKind.ENTITY_TYPE),
        _concept("K:qualified", "合格", params=(("x", ENTITY),)),
        _concept("K:participate", "参与", params=(("x", ENTITY),)),
        _concept("K:archived", "已归档", params=(("x", ENTITY),)),
    )
    binder = (Binder(name="x", type=ENTITY, concept_id="K:s"),)
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            guard=_apply("K:archived", _var("x")),
            body=_apply("K:archived", _var("x")),
            binders=binder,
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            modality=Modality.PERMISSION,
            guard=_apply("K:qualified", _var("x")),
            body=_apply("K:participate", _var("x")),
            binders=binder,
        ),
    )
    results = check_compliance(
        _snapshot(concepts=concepts, i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    assert results[0].disposition == "permission_unverified", results[0].note
    assert results[0].status == "unknown"


# -- the binding identity is the role, not the order of the conjuncts -------


def _conjunction_rule(
    rule_id: str,
    *,
    side: Side,
    guard_items,
    body,
    binders,
) -> Rule:
    """A rule whose guard is a conjunction of two applications."""
    guard = AndExpr(
        args=tuple(_apply(*item) for item in guard_items),
        type=BOOL_TYPE,
    )
    return Rule(
        rule_id=rule_id,
        kind=RuleKind.NORM,
        modality=Modality.OBLIGATION,
        side=side,
        item_ids=("i1",),
        binders=tuple(binders),
        formula=ImpliesExpr(args=(guard, body), type=BOOL_TYPE),
        activation=guard,
        consequent=body,
    )


def _bundle_of(role: str, rules, *, status: str = "complete") -> LocalBundle:
    """A bundle that carries more than one rule of the same item."""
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
        rules=tuple(rules),
        status=status,
    )


def _role_concepts():
    return (
        _concept("K:s", "供应商", kind=ConceptKind.ENTITY_TYPE),
        _concept("K:approve", "已批准", params=(("x", ENTITY),)),
        _concept("K:review", "已复核", params=(("x", ENTITY),)),
    )


def test_the_order_of_the_conjuncts_does_not_change_the_equivalence():
    """The order of the conjuncts is not a part of the meaning of a rule.

    Two formalisations that state the same rule with the conjuncts in a
    different order have to bind the same objects.  Otherwise the
    comparison of the two versions compares two different objects and
    reports a difference that is not there.
    """
    concepts = _role_concepts()
    rule_a = _conjunction_rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        guard_items=(("K:approve", _var("x")), ("K:review", _var("y"))),
        body=_apply("K:approve", _var("x")),
        binders=(
            Binder(name="x", type=ENTITY, concept_id="K:s"),
            Binder(name="y", type=ENTITY, concept_id="K:s"),
        ),
    )
    rule_b = _conjunction_rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        guard_items=(("K:review", _var("b")), ("K:approve", _var("a"))),
        body=_apply("K:approve", _var("a")),
        binders=(
            Binder(name="a", type=ENTITY, concept_id="K:s"),
            Binder(name="b", type=ENTITY, concept_id="K:s"),
        ),
    )
    snapshot = _snapshot(concepts=concepts, i_norms=(rule_a,))
    results = check_equivalence(
        snapshot,
        [_bundle("A", rule_a)],
        [_bundle("B", rule_b)],
        mapping={},
        solver=_solver(),
    )
    assert results[0].disposition == "equivalent", results[0].note


def test_a_rule_that_is_split_over_two_rules_is_not_comparable():
    """A rule that one side states in one piece and the other in two is
    not comparable.

    The two sides bind a different number of objects of the concept, so
    the comparison would compare two different objects.  The honest
    answer is that the two versions cannot be compared, and not a
    difference that is not there.
    """
    concepts = _role_concepts()
    rule_a = _conjunction_rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        guard_items=(("K:approve", _var("x")), ("K:review", _var("y"))),
        body=_apply("K:approve", _var("x")),
        binders=(
            Binder(name="x", type=ENTITY, concept_id="K:s"),
            Binder(name="y", type=ENTITY, concept_id="K:s"),
        ),
    )
    rule_b0 = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("a")),
        body=_apply("K:approve", _var("a")),
        binders=(Binder(name="a", type=ENTITY, concept_id="K:s"),),
    )
    rule_b1 = _rule(
        "i1|B|r1",
        side=Side.EXTERNAL,
        guard=_apply("K:review", _var("b")),
        body=_apply("K:review", _var("b")),
        binders=(Binder(name="b", type=ENTITY, concept_id="K:s"),),
    )
    snapshot = _snapshot(concepts=concepts, i_norms=(rule_a,))
    results = check_equivalence(
        snapshot,
        [_bundle("A", rule_a)],
        [_bundle_of("B", (rule_b0, rule_b1))],
        mapping={},
        solver=_solver(),
    )
    assert results[0].disposition == "not_comparable", results[0].note


def test_an_obligation_does_not_forbid_the_permitted_action():
    """An obligation constrains the scenario, it does not forbid.

    An internal obligation that the permitted action breaks does not
    forbid the permitted action, so it is not a direct conflict.  It can
    still narrow the permission -- "participating requires a
    registration in Beijing" narrows who may participate -- but that is
    the existence of a legal way to exercise the permission, and the
    fragment does not decide it.  The permission therefore stays
    undecided: it is neither reported as forbidden nor as protected.
    """
    concepts = (
        _concept("K:s", "供应商", kind=ConceptKind.ENTITY_TYPE),
        _concept("K:qualified", "合格", params=(("x", ENTITY),)),
        _concept("K:participate", "参与", params=(("x", ENTITY),)),
        _concept("K:beijing", "北京", params=(("x", ENTITY),)),
    )
    binder = (Binder(name="x", type=ENTITY, concept_id="K:s"),)
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            modality=Modality.OBLIGATION,
            guard=_apply("K:participate", _var("x")),
            body=_apply("K:beijing", _var("x")),
            binders=binder,
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            modality=Modality.PERMISSION,
            guard=_apply("K:qualified", _var("x")),
            body=_apply("K:participate", _var("x")),
            binders=binder,
        ),
    )
    results = check_compliance(
        _snapshot(concepts=concepts, i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    assert results[0].disposition == "permission_unverified", results[0].note


# -- the signature of a symbol --------------------------------------------


def test_the_return_type_of_a_symbol_has_to_agree():
    """A symbol that returns an object and a symbol that returns a truth
    value are not the same symbol."""
    entity = Signature(params=(ParamSpec(name="x", type=ENTITY),), returns=ENTITY)
    boolean = Signature(params=(ParamSpec(name="x", type=ENTITY),), returns=BOOL_TYPE)
    assert not signature_compatible(entity, boolean)
    assert not signature_compatible(boolean, entity)
    assert signature_compatible(boolean, boolean)


def test_the_argument_mapping_is_applied_only_when_it_is_complete():
    """The parameters are compared in the mapped order, but only when the
    mapping is a complete bijection.

    A partial mapping would compare a parameter with the wrong one, and
    a guess would change the meaning of a rule, so an incomplete mapping
    falls back to the order of the two signatures.
    """
    left = Signature(
        params=(ParamSpec(name="x", type=ENTITY), ParamSpec(name="y", type=INTEGER)),
        returns=BOOL_TYPE,
    )
    right = Signature(
        params=(ParamSpec(name="b", type=INTEGER), ParamSpec(name="a", type=ENTITY)),
        returns=BOOL_TYPE,
    )
    # a complete bijection compares the parameters in the mapped order
    assert signature_compatible(left, right, {"x": "a", "y": "b"})
    # without the mapping the positions are compared
    assert not signature_compatible(left, right)
    # a partial mapping is not applied, so the positions are compared
    assert not signature_compatible(left, right, {"x": "a"})
