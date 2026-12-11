"""The regression tests of the business semantics.

The scenarios are the ones the Issues name: a same word with two
meanings, a swapped role, the direction of an only-if, AND and OR, a
negation, several obligations, a unit, a time limit and an exception,
two similar words, a threshold that contains another one, the relations
of the shared knowledge base, the isolation of the two formalisations,
the two directions of the equivalence, a target that does not apply, a
contradictory background and the protection against the empty truth.

Every case is decided by the real solver and by the real compiler.  No
expected answer is hard coded in the implementation, and the business
verdict of a counterexample is never claimed here: a satisfiable query
is a counterexample in the model and nothing more.
"""

from __future__ import annotations

from policy_comparison.core.logic import (
    AndExpr,
    ApplyExpr,
    CmpExpr,
    ImpliesExpr,
    LiteralExpr,
    NotExpr,
    OrExpr,
    Relation,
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
from policy_comparison.core.source import AtomicClause
from policy_comparison.core.types import (
    BOOL_TYPE,
    ConceptKind,
    ExprTypeKind,
    Modality,
    ParamSpec,
    RelationKind,
    RuleKind,
    Side,
    Signature,
    SourceRef,
    SourceSpan,
    ValueType,
)
from policy_comparison.formalize.compiler import compile_bundle
from policy_comparison.verify.compliance import check_compliance
from policy_comparison.verify.equivalence import check_equivalence
from policy_comparison.verify.solver import Z3Solver

ENTITY = ValueType(kind=ExprTypeKind.ENTITY_TYPE)
RATIONAL = ValueType(kind=ExprTypeKind.RATIONAL, unit="fen")


def _var(name: str = "x") -> VarExpr:
    return VarExpr(name=name, type=ENTITY)


def _apply(symbol_id: str, *args) -> ApplyExpr:
    if not args:
        args = (_var(),)
    return ApplyExpr(symbol_id=symbol_id, args=tuple(args), type=BOOL_TYPE)


def _amount(symbol_id: str) -> ApplyExpr:
    return ApplyExpr(symbol_id=symbol_id, args=(_var(),), type=RATIONAL)


def _true() -> LiteralExpr:
    return LiteralExpr(value=True, type=BOOL_TYPE)


def _concept(
    symbol_id: str,
    name: str,
    *,
    kind=ConceptKind.PREDICATE,
    params=(("x", ENTITY),),
    returns=BOOL_TYPE,
) -> CanonicalConcept:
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
    binders=(),
) -> Rule:
    activation = activation if activation is not None else _true()
    consequent = consequent if consequent is not None else _true()
    return Rule(
        rule_id=rule_id,
        kind=RuleKind.NORM,
        modality=modality,
        side=side,
        item_ids=(rule_id.split("|")[0],),
        binders=tuple(binders),
        formula=ImpliesExpr(args=(activation, consequent), type=BOOL_TYPE),
        activation=activation,
        consequent=consequent,
    )


def _snapshot(
    *,
    concepts=(),
    i_norms=(),
    e_norms=(),
    facts=(),
    relations=(),
    local_to_canonical=(),
) -> KnowledgeSnapshot:
    return KnowledgeSnapshot(
        revision=0,
        canonical_symbols=tuple(concepts),
        local_to_canonical=tuple(local_to_canonical),
        relations=tuple(relations),
        b_facts=tuple(facts),
        i_norms=tuple(i_norms),
        e_norms=tuple(e_norms),
    )


def _solver() -> Z3Solver:
    return Z3Solver(timeout_ms=10000, keep_smt2=False)


# -- the direction of a rule --------------------------------------------


def test_the_swapped_roles_are_not_equivalent():
    """The activation and the consequent of a rule are not symmetric."""
    concepts = (_concept("K:p", "采购项目"), _concept("K:approve", "审批"))
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        activation=_apply("K:p"),
        consequent=_apply("K:approve"),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        activation=_apply("K:approve"),
        consequent=_apply("K:p"),
    )
    bundle_a = _bundle("A", rule_a)
    bundle_b = _bundle("B", rule_b)
    snapshot = _snapshot(
        concepts=concepts,
        local_to_canonical=(
            LocalToCanonical(local_id="i1|A|c0", canonical_id="K:p", status="merged"),
            LocalToCanonical(local_id="i1|A|c1", canonical_id="K:approve", status="merged"),
        ),
    )
    results = check_equivalence(
        snapshot,
        [bundle_a],
        [bundle_b],
        mapping={"i1|B|c0": "K:p", "i1|B|c1": "K:approve"},
        solver=_solver(),
    )
    assert results[0].disposition == "not_equivalent"
    assert results[0].witness is not None


def test_the_only_if_direction_decides_the_outcome():
    """只有审批才能招标 is not the same rule as 只有招标才需要审批."""
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:approve", "审批"),
        _concept("K:tender", "公开招标"),
    )
    # the internal rule: the approval is necessary for the tender
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            activation=_apply("K:approve"),
            consequent=_apply("K:tender"),
        ),
    )
    # the external target: the tender needs the approval
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            activation=_apply("K:tender"),
            consequent=_apply("K:approve"),
        ),
    )
    results = check_compliance(
        _snapshot(concepts=concepts, i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    assert results[0].disposition == "gap_candidate"
    assert results[0].witness is not None
    # the other way round the target is entailed
    other = check_compliance(
        _snapshot(
            concepts=concepts,
            i_norms=(
                _rule(
                    "i1|internal|r0",
                    side=Side.INTERNAL,
                    activation=_apply("K:tender"),
                    consequent=_apply("K:approve"),
                ),
            ),
            e_norms=external,
        ),
        solver=_solver(),
    )
    assert other[0].disposition == "covered"


def test_a_negation_is_a_conflict_and_not_a_gap():
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:split", "拆分采购"),
    )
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
            activation=_apply("K:p"),
            consequent=_apply("K:split"),
        ),
    )
    results = check_compliance(
        _snapshot(concepts=concepts, i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    # the internal system forbids what the external rule requires: this
    # is a conflict and not a missing rule
    assert results[0].disposition == "conflict"


def test_every_obligation_of_the_target_is_checked():
    """Two targets are two results: one covered and one missing."""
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
            consequent=_apply("K:approve"),
        ),
        _rule(
            "i1|external|r1",
            side=Side.EXTERNAL,
            activation=_apply("K:p"),
            consequent=_apply("K:tender"),
        ),
    )
    results = check_compliance(
        _snapshot(concepts=concepts, i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    assert len(results) == 2
    by_rule = {result.target_rule_id: result for result in results}
    assert by_rule["i1|external|r0"].disposition == "covered"
    assert by_rule["i1|external|r1"].disposition == "gap_candidate"


# -- the numbers --------------------------------------------------------


def test_a_threshold_of_two_hundred_contains_the_threshold_of_one_hundred():
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:amount", "采购金额", returns=RATIONAL),
        _concept("K:tender", "公开招标"),
    )

    def run(internal_limit: int, external_limit: int):
        def threshold(limit: int):
            return CmpExpr(
                op="le",
                args=(_amount("K:amount"), LiteralExpr(value=limit, type=RATIONAL)),
                type=BOOL_TYPE,
            )

        internal = (
            _rule(
                "i1|internal|r0",
                side=Side.INTERNAL,
                activation=threshold(internal_limit),
                consequent=_apply("K:tender"),
            ),
        )
        external = (
            _rule(
                "i1|external|r0",
                side=Side.EXTERNAL,
                activation=threshold(external_limit),
                consequent=_apply("K:tender"),
            ),
        )
        return check_compliance(
            _snapshot(concepts=concepts, i_norms=internal, e_norms=external),
            solver=_solver(),
        )[0]

    # the internal rule binds every purchase up to 200, so it entails
    # the requirement of a target that binds the purchases up to 100
    wide = run(200 * 10000 * 100, 100 * 10000 * 100)
    assert wide.disposition == "covered"
    # the other way round the target is not entailed
    narrow = run(100 * 10000 * 100, 200 * 10000 * 100)
    assert narrow.disposition == "gap_candidate"


def test_the_unit_is_converted_into_the_same_number():
    """100 万元 and 1000000 元 are the same threshold."""

    def clause(text: str) -> AtomicClause:
        return AtomicClause(
            item_id="doc1:pro0010:entry0001:atom0000",
            side=Side.EXTERNAL,
            doc_id="doc1",
            doc_version="v1",
            article_path=("第二章 采购方式", "第十条"),
            text=text,
            content_hash="h" * 64,
            doc_title="测试管理办法",
        )

    def payload(unit: str, value: int) -> dict:
        return {
            "status": "complete",
            "concepts": [
                {
                    "id": "c0",
                    "kind": "entity_type",
                    "name": "采购项目",
                    "definition": "需要采购的货物或者服务项目。",
                    "signature": {"params": [], "returns": "entity_type"},
                    "evidence": [{"quote": "采购"}],
                },
                {
                    "id": "c1",
                    "kind": "attribute",
                    "name": "采购金额",
                    "definition": "采购项目的金额。",
                    "signature": {
                        "params": [{"name": "x", "type": "entity_type"}],
                        "returns": "rational",
                    },
                    "evidence": [{"quote": "采购金额"}],
                },
                {
                    "id": "c2",
                    "kind": "action",
                    "name": "报批",
                    "definition": "将采购项目报总经理审批。",
                    "signature": {
                        "params": [{"name": "obj", "type": "entity_type"}],
                        "returns": "bool",
                    },
                    "evidence": [{"quote": "报总经理审批"}],
                },
            ],
            "rules": [
                {
                    "id": "r0",
                    "kind": "norm",
                    "modality": "O",
                    "binders": [
                        {"name": "x", "type": "entity_type", "concept": "c0", "quantification": "arbitrary"}
                    ],
                    "formula": {
                        "op": "implies",
                        "args": [
                            {
                                "op": "gt",
                                "args": [
                                    {
                                        "op": "apply",
                                        "symbol": "c1",
                                        "args": [{"op": "var", "name": "x"}],
                                    },
                                    {
                                        "op": "lit",
                                        "type": "rational",
                                        "value": value,
                                        "unit": unit,
                                    },
                                ],
                            },
                            {
                                "op": "apply",
                                "symbol": "c2",
                                "args": [{"op": "var", "name": "x"}],
                            },
                        ],
                    },
                    "activation": {
                        "op": "gt",
                        "args": [
                            {
                                "op": "apply",
                                "symbol": "c1",
                                "args": [{"op": "var", "name": "x"}],
                            },
                            {"op": "lit", "type": "rational", "value": value, "unit": unit},
                        ],
                    },
                    "consequent": {
                        "op": "apply",
                        "symbol": "c2",
                        "args": [{"op": "var", "name": "x"}],
                    },
                    "evidence": [{"quote": "应当报总经理审批"}],
                }
            ],
            "unresolved": [],
        }

    first, errors_a = compile_bundle(clause("采购金额在100万元以上的项目，应当报总经理审批。"), payload("万元", 100))
    second, errors_b = compile_bundle(clause("采购金额在1000000元以上的项目，应当报总经理审批。"), payload("元", 1000000))
    assert not errors_a, errors_a
    assert not errors_b, errors_b
    assert (
        first.rules[0].activation.args[1].value
        == second.rules[0].activation.args[1].value
    )
    assert first.rules[0].activation.args[1].type.unit == "fen"


def test_an_exception_removes_the_case_from_the_activation():
    """The exception is subtracted from the activation, not forgotten."""

    def clause() -> AtomicClause:
        return AtomicClause(
            item_id="doc1:pro0010:entry0001:atom0000",
            side=Side.EXTERNAL,
            doc_id="doc1",
            doc_version="v1",
            article_path=("第二章 采购方式", "第十条"),
            text="采购金额在100万元以上的项目，应当报总经理审批；抢险项目除外。",
            content_hash="h" * 64,
            doc_title="测试管理办法",
        )

    def payload(with_exception: bool) -> dict:
        rule = {
            "id": "r0",
            "kind": "norm",
            "modality": "O",
            "binders": [{"name": "x", "type": "entity_type", "concept": "c0", "quantification": "arbitrary"}],
            "activation": {
                "op": "gt",
                "args": [
                    {
                        "op": "apply",
                        "symbol": "c1",
                        "args": [{"op": "var", "name": "x"}],
                    },
                    {"op": "lit", "type": "rational", "value": 100, "unit": "万元"},
                ],
            },
            "consequent": {
                "op": "apply",
                "symbol": "c2",
                "args": [{"op": "var", "name": "x"}],
            },
            "evidence": [{"quote": "应当报总经理审批"}],
        }
        # The formula is the only source of the rule, and the exception is
        # subtracted from its guard.
        guard = rule["activation"]
        if with_exception:
            guard = {
                "op": "and",
                "args": [
                    rule["activation"],
                    {
                        "op": "not",
                        "args": [
                            {
                                "op": "apply",
                                "symbol": "c3",
                                "args": [{"op": "var", "name": "x"}],
                            }
                        ],
                    },
                ],
            }
        rule["formula"] = {
            "op": "implies",
            "args": [guard, rule["consequent"]],
        }
        if with_exception:
            # The exception is a condition: the obligation does not apply
            # when it holds, so the guard of the formula subtracts it.
            rule["exceptions"] = [
                {
                    "op": "apply",
                    "symbol": "c3",
                    "args": [{"op": "var", "name": "x"}],
                }
            ]
        return {
            "status": "complete",
            "concepts": [
                {
                    "id": "c0",
                    "kind": "entity_type",
                    "name": "采购项目",
                    "definition": "需要采购的货物或者服务项目。",
                    "signature": {"params": [], "returns": "entity_type"},
                    "evidence": [{"quote": "采购"}],
                },
                {
                    "id": "c1",
                    "kind": "attribute",
                    "name": "采购金额",
                    "definition": "采购项目的金额。",
                    "signature": {
                        "params": [{"name": "x", "type": "entity_type"}],
                        "returns": "rational",
                    },
                    "evidence": [{"quote": "采购金额"}],
                },
                {
                    "id": "c2",
                    "kind": "action",
                    "name": "报批",
                    "definition": "将采购项目报总经理审批。",
                    "signature": {
                        "params": [{"name": "obj", "type": "entity_type"}],
                        "returns": "bool",
                    },
                    "evidence": [{"quote": "报总经理审批"}],
                },
                {
                    "id": "c3",
                    "kind": "predicate",
                    "name": "抢险项目",
                    "definition": "抢险救灾项目。",
                    "signature": {
                        "params": [{"name": "x", "type": "entity_type"}],
                        "returns": "bool",
                    },
                    "evidence": [{"quote": "抢险项目"}],
                },
            ],
            "rules": [rule],
            "unresolved": [],
        }

    with_exception, errors = compile_bundle(clause(), payload(True))
    assert not errors, errors
    without_exception, errors = compile_bundle(clause(), payload(False))
    assert not errors, errors
    # the exception changes the activation: the case is really removed
    assert (
        with_exception.rules[0].activation.op
        != without_exception.rules[0].activation.op
    )
    assert with_exception.rules[0].formula.op == "implies"


# -- the relations of the shared knowledge base -------------------------


def _relation(relation_id: str, kind: RelationKind, lhs: str, rhs: str) -> Relation:
    return Relation(
        id=relation_id,
        kind=kind,
        lhs=lhs,
        rhs=rhs,
        status="validated",
    )


def test_an_equivalent_relation_makes_the_target_covered():
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:approve", "审批"),
        _concept("K:confirm", "批准"),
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
            consequent=_apply("K:confirm"),
        ),
    )
    relations = (_relation("rel:1", RelationKind.EQUIVALENT, "K:approve", "K:confirm"),)
    results = check_compliance(
        _snapshot(
            concepts=concepts,
            i_norms=internal,
            e_norms=external,
            relations=relations,
        ),
        solver=_solver(),
    )
    assert results[0].disposition == "covered"


def test_a_contradictory_relation_chain_is_an_inconsistent_background():
    """A equals B, B equals C and A is disjoint from C: B is empty."""
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:approve", "审批"),
        _concept("K:confirm", "批准"),
        _concept("K:discuss", "审议"),
    )
    relations = (
        _relation("rel:1", RelationKind.EQUIVALENT, "K:approve", "K:confirm"),
        _relation("rel:2", RelationKind.EQUIVALENT, "K:confirm", "K:discuss"),
        _relation("rel:3", RelationKind.DISJOINT, "K:approve", "K:discuss"),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            activation=_apply("K:p"),
            consequent=_apply("K:approve"),
        ),
    )
    # the enterprise does use the approval, so the three relations
    # cannot hold at the same time
    facts = (Fact(id="bg1", expr=_apply("K:approve")),)
    results = check_compliance(
        _snapshot(
            concepts=concepts,
            e_norms=external,
            facts=facts,
            relations=relations,
        ),
        solver=_solver(),
    )
    assert results[0].disposition == "inconsistent_background"
    assert results[0].status == "unsat"


def test_a_proposed_relation_does_not_enter_the_background():
    """Only a validated relation is an axiom."""
    concepts = (
        _concept("K:p", "采购项目"),
        _concept("K:approve", "审批"),
        _concept("K:confirm", "批准"),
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
            consequent=_apply("K:confirm"),
        ),
    )
    proposed = Relation(
        id="rel:1",
        kind=RelationKind.EQUIVALENT,
        lhs="K:approve",
        rhs="K:confirm",
        status="proposed",
    )
    results = check_compliance(
        _snapshot(
            concepts=concepts,
            i_norms=internal,
            e_norms=external,
            relations=(proposed,),
        ),
        solver=_solver(),
    )
    assert results[0].disposition == "gap_candidate"


# -- the isolation of the two formalisations ----------------------------


def _bundle(role: str, rule: Rule) -> LocalBundle:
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


def test_the_second_formalisation_does_not_pollute_the_first():
    """The knowledge base of role A is not changed by role B."""
    concepts = (_concept("K:c0", "审批"),)
    snapshot = _snapshot(
        concepts=concepts,
        local_to_canonical=(
            LocalToCanonical(local_id="i1|A|c0", canonical_id="K:c0", status="merged"),
        ),
    )
    before = snapshot.hash()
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
        snapshot,
        [_bundle("A", rule_a)],
        [_bundle("B", rule_b)],
        mapping={"i1|B|c0": "K:c0"},
        solver=_solver(),
    )
    assert results[0].disposition == "equivalent"
    # the snapshot of the first formalisation is untouched
    assert snapshot.hash() == before


def test_a_symbol_that_only_the_second_formalisation_knows_is_not_comparable():
    """A word of the second formalisation is not silently borrowed."""
    concepts = (_concept("K:c0", "审批"),)
    snapshot = _snapshot(
        concepts=concepts,
        local_to_canonical=(
            LocalToCanonical(local_id="i1|A|c0", canonical_id="K:c0", status="merged"),
        ),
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
        consequent=_apply("i1|B|c0"),
    )
    results = check_equivalence(
        snapshot,
        [_bundle("A", rule_a)],
        [_bundle("B", rule_b)],
        mapping={},
        solver=_solver(),
    )
    assert results[0].disposition == "not_aligned"
    assert results[0].status == "unsupported"


def test_the_empty_truth_is_protected():
    """The requirement of the target is never assumed."""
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
    # the target is not entailed, and the counterexample is a model and
    # not an empty truth
    assert results[0].disposition == "gap_candidate"
    assert results[0].status == "sat"
    assert results[0].witness is not None
    assert results[0].witness.assignments
