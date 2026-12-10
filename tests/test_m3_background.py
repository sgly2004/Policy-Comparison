"""R3-01: the validated registry relations really enter the background (Issue #4).

The regression these tests guard against is the one the review found: a
validated EQUIVALENT relation was indexed but never became an axiom, so
E = A with I = B still produced a model gap instead of coverage.

Every test goes through the real Z3 backend and the real independent oracle;
nothing here is mocked and no test writes a duplicate hand-made Fact to
stand in for the registry relation.
"""
from __future__ import annotations

from policy_comparison.builder import apply, var
from policy_comparison.hashing import snapshot_hash
from policy_comparison.indexing.oracle import check_query
from policy_comparison.schemas import (
    ArgumentMapping,
    Binder,
    Concept,
    ConceptKind,
    ExprTypeKind,
    InterpretationStatus,
    Modality,
    ModelBounds,
    Norm,
    ParamSpec,
    Relation,
    RelationType,
    RegistrySnapshot,
    Side,
    Signature,
    ValueType,
)
from policy_comparison.solver import SolverQuery, Z3Backend, compare_with_run
from policy_comparison.solver.background import compile_background

from tests.fixtures.m3_queries import (
    BASE,
    CONCEPTS,
    ENTITY,
    _action,
    _scope,
    ev,
    rule,
)

BOOL = ValueType(kind=ExprTypeKind.BOOL)


def _concept(cid: str, name: str, params=(("p", ENTITY),)) -> Concept:
    return Concept(
        id=cid,
        kind=ConceptKind.PREDICATE,
        canonical_name=name,
        signature=Signature(
            params=tuple(ParamSpec(name=n, type=t) for n, t in params),
            returns=BOOL,
        ),
        status=InterpretationStatus.VALIDATED,
    )


EXTRA = (
    _concept("C_GM_SIGNOFF", "总经理签批"),
    _concept("C_FINANCE_SIGN", "财务负责人签批"),
    _concept("C_GUARD", "紧急情形"),
    _concept("C_TWO_A", "双参数甲", (("p", ENTITY), ("q", ENTITY))),
    _concept("C_TWO_B", "双参数乙", (("q", ENTITY), ("p", ENTITY))),
)


def _snapshot(relations=(), concepts=None) -> RegistrySnapshot:
    snap = RegistrySnapshot(
        revision=1,
        concepts=(tuple(concepts) if concepts is not None else CONCEPTS) + EXTRA,
        relations=tuple(relations),
    )
    return snap.model_copy(update={"snapshot_hash": snapshot_hash(snap)})


def _relation(
    rid,
    type_,
    lhs,
    rhs,
    *,
    status=InterpretationStatus.VALIDATED,
    evidence="keep",
    argument_mapping=None,
    guard=None,
) -> Relation:
    return Relation(
        id=rid,
        type=type_,
        lhs=lhs,
        rhs=rhs,
        status=status,
        argument_mapping=argument_mapping,
        guard=guard,
        evidence=(ev("INT-REL-1", 0, 20),) if evidence == "keep" else evidence,
    )


def _external(symbol_id: str, item_id: str):
    """An external obligation: the given predicate must hold."""
    return rule(
        "E_TARGET",
        Side.EXTERNAL,
        Modality.OBLIGATION,
        item_id,
        consequent=_action(symbol_id, item_id, (40, 55)),
    )


def _internal(symbol_id: str, rule_id: str, item_id: str):
    """An internal obligation: the given predicate must hold."""
    return rule(
        rule_id,
        Side.INTERNAL,
        Modality.OBLIGATION,
        item_id,
        consequent=_action(symbol_id, item_id, (40, 55)),
    )


def _plain(
    rule_id,
    side,
    item_id,
    symbol_id,
    *,
    params=("p",),
    scope_symbol="C_PURCHASE",
):
    """A rule built directly, so the test controls binders and scope.

    The scope can be switched off: an internal rule without a scope states
    its consequence unconditionally, which is what the background
    consistency check needs.
    """
    binders = tuple(
        Binder(name=name, type=ENTITY, evidence=(ev(item_id, 0, 5),))
        for name in params
    )
    scope = None
    if scope_symbol is not None:
        scope = apply(
            scope_symbol,
            [var("p", ENTITY, [ev(item_id, 0, 10)])],
            BOOL,
            [ev(item_id, 0, 10)],
        )
    args = tuple(var(name, ENTITY, [ev(item_id, 40, 45)]) for name in params)
    return Norm(
        rule_id=rule_id,
        item_ids=(item_id,),
        side=side,
        modality=Modality.OBLIGATION,
        binders=binders,
        scope=scope,
        condition=None,
        consequent=apply(symbol_id, args, BOOL, [ev(item_id, 40, 55)]),
        evidence=(ev(item_id, 0, 60),),
    )


def _query(target, rules, snapshot, aligned=("p",)):
    return SolverQuery(
        query_id=target.rule_id,
        target=target,
        rules=tuple(rules),
        facts=(),
        snapshot=snapshot,
        bounds=ModelBounds(),
        background_complete=False,
        slice_complete=True,
        aligned_model_slots=tuple(aligned),
    )


def _run(target, rules, snapshot, aligned=("p",)):
    return compare_with_run(_query(target, rules, snapshot, aligned), Z3Backend())


def test_validated_equivalence_relation_enters_the_background():
    """E = A, I = B and a validated A == B must be covered, not a gap."""
    target = _external("C_APPROVED_BY_GM", "EXT-REL-1")
    internal = _internal("C_GM_SIGNOFF", "I_REL_1", "INT-REL-1")
    relation = _relation("REL-1", RelationType.EQUIVALENT, "C_APPROVED_BY_GM", "C_GM_SIGNOFF")
    snapshot = _snapshot([relation])

    background = compile_background(snapshot, (), (target, internal))
    assert len(background.axioms) == 1
    assert background.axioms[0].kind == "equivalence"
    assert background.axioms[0].relation_id == "REL-1"

    result, run = _run(target, (internal,), snapshot)
    assert run.checks["counterexample"].status == "unsat"
    assert result.disposition.value == "covered_in_model"


def test_without_the_relation_the_gap_comes_back():
    """Removing the edge must bring the model gap back (Doc/03 R3-01)."""
    target = _external("C_APPROVED_BY_GM", "EXT-REL-1")
    internal = _internal("C_GM_SIGNOFF", "I_REL_1", "INT-REL-1")
    snapshot = _snapshot([])

    result, run = _run(target, (internal,), snapshot)
    assert run.checks["counterexample"].status == "sat"
    assert result.disposition.value == "model_gap"


def test_a_candidate_relation_produces_no_axiom():
    """Only validated logical edges enter B."""
    target = _external("C_APPROVED_BY_GM", "EXT-REL-1")
    internal = _internal("C_GM_SIGNOFF", "I_REL_1", "INT-REL-1")
    relation = _relation(
        "REL-1",
        RelationType.EQUIVALENT,
        "C_APPROVED_BY_GM",
        "C_GM_SIGNOFF",
        status=InterpretationStatus.CANDIDATE,
    )
    snapshot = _snapshot([relation])

    background = compile_background(snapshot, (), (target, internal))
    assert background.axioms == ()
    result, run = _run(target, (internal,), snapshot)
    assert run.checks["counterexample"].status == "sat"
    assert result.disposition.value == "model_gap"


def test_a_related_relation_produces_no_axiom():
    """``related`` only widens candidate recall; it is never an axiom."""
    target = _external("C_APPROVED_BY_GM", "EXT-REL-1")
    internal = _internal("C_GM_SIGNOFF", "I_REL_1", "INT-REL-1")
    relation = _relation("REL-1", RelationType.RELATED, "C_APPROVED_BY_GM", "C_GM_SIGNOFF")
    snapshot = _snapshot([relation])

    background = compile_background(snapshot, (), (target, internal))
    assert background.axioms == ()
    assert any("no logical content" in reason for _, reason in background.skipped)


def test_a_relation_without_evidence_is_unresolved():
    """A logical edge without source evidence may not enter the solver."""
    target = _external("C_APPROVED_BY_GM", "EXT-REL-1")
    internal = _internal("C_GM_SIGNOFF", "I_REL_1", "INT-REL-1")
    relation = _relation(
        "REL-1",
        RelationType.EQUIVALENT,
        "C_APPROVED_BY_GM",
        "C_GM_SIGNOFF",
        evidence=(),
    )
    snapshot = _snapshot([relation])

    background = compile_background(snapshot, (), (target, internal))
    assert background.axioms == ()
    assert [item.id for item in background.unresolved] == ["relation:REL-1"]

    # the unresolved edge blocks a certification: the verdict becomes unknown
    result, run = _run(target, (internal,), snapshot)
    assert result.disposition.value == "unknown"


def test_implication_is_one_way():
    """A implies B covers E = B with I = A, but not the other way round."""
    target = _external("C_APPROVED_BY_FINANCE", "EXT-REL-2")
    internal = _internal("C_FINANCE_SIGN", "I_REL_2", "INT-REL-2")
    relation = _relation("REL-2", RelationType.IMPLIES, "C_FINANCE_SIGN", "C_APPROVED_BY_FINANCE")
    snapshot = _snapshot([relation])

    result, run = _run(target, (internal,), snapshot)
    assert run.checks["counterexample"].status == "unsat"
    assert result.disposition.value == "covered_in_model"

    # the reverse direction does not hold: the internal rule now provides
    # B, the target demands A, and A -> B does not give B -> A
    reverse_target = _external("C_FINANCE_SIGN", "EXT-REL-2")
    reverse_internal = _internal("C_APPROVED_BY_FINANCE", "I_REL_2B", "INT-REL-2B")
    reverse_result, reverse_run = _run(reverse_target, (reverse_internal,), snapshot)
    assert reverse_run.checks["counterexample"].status == "sat"
    assert reverse_result.disposition.value == "model_gap"


def test_a_predicate_subclass_is_a_one_way_implication():
    """A subclass relation never becomes an equivalence."""
    target = _external("C_APPROVED_BY_FINANCE", "EXT-REL-3")
    internal = _internal("C_FINANCE_SIGN", "I_REL_3", "INT-REL-3")
    relation = _relation("REL-3", RelationType.SUBCLASS, "C_FINANCE_SIGN", "C_APPROVED_BY_FINANCE")
    snapshot = _snapshot([relation])

    background = compile_background(snapshot, (), (target, internal))
    assert [axiom.kind for axiom in background.axioms] == ["implication"]

    reverse_target = _external("C_FINANCE_SIGN", "EXT-REL-3")
    reverse_internal = _internal("C_APPROVED_BY_FINANCE", "I_REL_3B", "INT-REL-3B")
    reverse_result, reverse_run = _run(reverse_target, (reverse_internal,), snapshot)
    assert reverse_run.checks["counterexample"].status == "sat"


def test_a_guard_limits_the_axiom_to_its_scope():
    """The equivalence only holds inside the guard."""
    guard = apply(
        "C_GUARD",
        [var("p", ENTITY, [ev("INT-REL-4", 0, 10)])],
        BOOL,
        [ev("INT-REL-4", 0, 10)],
    )
    target = _plain("E_REL_4", Side.EXTERNAL, "EXT-REL-4", "C_APPROVED_BY_GM")
    internal = _plain("I_REL_4", Side.INTERNAL, "INT-REL-4", "C_GM_SIGNOFF")
    relation = _relation(
        "REL-4",
        RelationType.EQUIVALENT,
        "C_APPROVED_BY_GM",
        "C_GM_SIGNOFF",
        guard=guard,
    )
    snapshot = _snapshot([relation])

    # the guard does not hold, so the equivalence does not apply
    result, run = _run(target, (internal,), snapshot)
    assert run.checks["counterexample"].status == "sat"
    assert result.disposition.value == "model_gap"

    # with the guard established the equivalence holds and the target is covered
    guard_rule = _plain("I_REL_4G", Side.INTERNAL, "INT-REL-4G", "C_GUARD")
    guarded_result, guarded_run = _run(target, (internal, guard_rule), snapshot)
    assert guarded_run.checks["counterexample"].status == "unsat"
    assert guarded_result.disposition.value == "covered_in_model"


def test_the_argument_mapping_permutes_the_parameters():
    """A relation with a parameter permutation connects the right instances."""
    target = _plain(
        "E_TWO", Side.EXTERNAL, "EXT-REL-5", "C_TWO_A", params=("p", "q")
    )
    internal = _plain(
        "I_TWO", Side.INTERNAL, "INT-REL-5", "C_TWO_B", params=("q", "p")
    )
    # the mapping pairs parameter *names*: C_TWO_A's p is C_TWO_B's p, which
    # sits at the second position of C_TWO_B
    mapping = ArgumentMapping(lhs_params=("p", "q"), rhs_params=("p", "q"))
    relation = _relation(
        "REL-5",
        RelationType.EQUIVALENT,
        "C_TWO_A",
        "C_TWO_B",
        argument_mapping=mapping,
    )
    snapshot = _snapshot([relation])

    background = compile_background(snapshot, (), (target, internal))
    assert len(background.axioms) == 1
    result, run = _run(target, (internal,), snapshot, aligned=("p", "q"))
    assert run.checks["counterexample"].status == "unsat"
    assert result.disposition.value == "covered_in_model"

    # without the permutation the two sides do not describe the same case
    plain = _relation("REL-5", RelationType.EQUIVALENT, "C_TWO_A", "C_TWO_B")
    plain_snapshot = _snapshot([plain])
    plain_background = compile_background(plain_snapshot, (), (target, internal))
    assert plain_background.axioms == ()


def test_a_disjoint_relation_makes_the_background_inconsistent():
    """Two internal rules that assert disjoint predicates break the background."""
    target = _plain("E_REL_6", Side.EXTERNAL, "EXT-REL-6", "C_APPROVED_BY_GM")
    first = _plain(
        "I_REL_6A", Side.INTERNAL, "INT-REL-6A", "C_APPROVED_BY_GM", scope_symbol=None
    )
    second = _plain(
        "I_REL_6B", Side.INTERNAL, "INT-REL-6B", "C_GM_SIGNOFF", scope_symbol=None
    )
    relation = _relation(
        "REL-6",
        RelationType.DISJOINT,
        "C_APPROVED_BY_GM",
        "C_GM_SIGNOFF",
    )
    snapshot = _snapshot([relation])

    background = compile_background(snapshot, (), (target, first, second))
    assert [axiom.kind for axiom in background.axioms] == ["disjoint"]

    result, run = _run(target, (first, second), snapshot)
    assert run.checks["internal_consistent"].status == "unsat"
    assert result.disposition.value == "inconsistent"


def test_a_type_level_subclass_is_not_a_propositional_axiom():
    """A type hierarchy constrains typing, not the truth of a proposition."""
    from policy_comparison.builder import apply, var

    type_a = Concept(
        id="C_TYPE_SUB",
        kind=ConceptKind.ENTITY_TYPE,
        canonical_name="子类实体",
        status=InterpretationStatus.VALIDATED,
    )
    type_b = Concept(
        id="C_TYPE_SUP",
        kind=ConceptKind.ENTITY_TYPE,
        canonical_name="父类实体",
        status=InterpretationStatus.VALIDATED,
    )
    relation = _relation("REL-7", RelationType.SUBCLASS, "C_TYPE_SUB", "C_TYPE_SUP")
    snapshot = _snapshot([relation], concepts=CONCEPTS + (type_a, type_b))

    target = _external("C_APPROVED_BY_GM", "EXT-REL-7")
    internal = _internal("C_GM_SIGNOFF", "I_REL_7", "INT-REL-7")
    background = compile_background(snapshot, (), (target, internal))
    assert background.axioms == ()
    assert background.type_hierarchy == (("C_TYPE_SUB", "C_TYPE_SUP"),)
    assert background.unresolved == ()


def test_the_oracle_uses_the_same_background_semantics():
    """The independent oracle must agree with the production backends."""
    target = _external("C_APPROVED_BY_GM", "EXT-REL-8")
    internal = _internal("C_GM_SIGNOFF", "I_REL_8", "INT-REL-8")
    relation = _relation("REL-8", RelationType.EQUIVALENT, "C_APPROVED_BY_GM", "C_GM_SIGNOFF")
    snapshot = _snapshot([relation])

    covered = check_query(target, (internal,), (), snapshot=snapshot)
    assert covered.status == "unsat"
    gap = check_query(target, (internal,), (), snapshot=_snapshot([]))
    assert gap.status == "sat"


def test_the_background_is_part_of_the_query_hash():
    """Two queries that differ only in the background have different hashes."""
    target = _external("C_APPROVED_BY_GM", "EXT-REL-9")
    internal = _internal("C_GM_SIGNOFF", "I_REL_9", "INT-REL-9")
    relation = _relation("REL-9", RelationType.EQUIVALENT, "C_APPROVED_BY_GM", "C_GM_SIGNOFF")

    with_relation = _query(target, (internal,), _snapshot([relation]))
    without_relation = _query(target, (internal,), _snapshot([]))
    assert with_relation.query_hash != without_relation.query_hash
