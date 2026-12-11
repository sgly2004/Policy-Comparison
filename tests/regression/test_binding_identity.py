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

from policy_comparison.core.logic import (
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


def test_a_permission_is_restricted_when_the_internal_system_excludes_a_case():
    """A permission protects a right, and one allowed case is not enough."""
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


def test_a_permission_the_internal_system_does_not_touch_is_respected():
    """A permission that no internal rule speaks about is not narrowed."""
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
    assert results[0].disposition == "permission_respected", results[0].note
