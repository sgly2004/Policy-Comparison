"""The regression tests of the denotation of an object of the case.

The case model of the run has one actor per concept.  That is an
assumption, and the formalisation of the clause has to say whether it
holds: how a binder denotes its objects, and which particular object a
definite binder names.  The denotation comes from the formalisation and
from nothing else -- never from the name of the variable and never from
the id of the canonical symbol.

The five cases are the ones the review named:

* a binder of an arbitrary participant and a binder of the same type in
  the same business role denote one actor of the case;
* a binder that names one particular object denotes that object, and
  two bindings that name two different objects are two actors;
* a binder of more than one object of a type cannot be carried by the
  single case model, so the rule leaves the domain;
* a binder whose referent the text does not determine leaves the
  comparison open instead of deciding it;
* an entity binder that does not state its denotation is a compile
  error: it is never read as a universal variable.

Every case is decided by the real solver and the real compiler.
"""

from __future__ import annotations

from policy_comparison.core.logic import ApplyExpr, ImpliesExpr, Rule, VarExpr
from policy_comparison.core.source import AtomicClause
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
from policy_comparison.formalize.compiler import compile_bundle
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
            returns=BOOL_TYPE if kind is not ExprTypeKind.ENTITY_TYPE else ENTITY,
        ),
    )


def _concepts() -> tuple:
    return (
        _concept("K:s", "供应商", kind=ConceptKind.ENTITY_TYPE),
        _concept("K:approve", "审批", params=(("x", ENTITY),)),
    )


def _rule(rule_id: str, *, side: Side, guard, body, binders=()) -> Rule:
    formula = ImpliesExpr(args=(guard, body), type=BOOL_TYPE)
    return Rule(
        rule_id=rule_id,
        kind=RuleKind.NORM,
        modality=Modality.OBLIGATION,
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
        status="complete",
    )


# -- the open referent ------------------------------------------------------


def test_an_undetermined_referent_leaves_the_comparison_open():
    """A referent the text does not determine is not decided.

    The identity of the object is an open question, so the two versions
    cannot be compared over it.  The comparison says so instead of
    reporting a difference it did not really measure.
    """
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("x")),
        body=_apply("K:approve", _var("x")),
        binders=(
            Binder(
                name="x",
                type=ENTITY,
                concept_id="K:s",
                quantification="undetermined",
            ),
        ),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("y")),
        body=_apply("K:approve", _var("y")),
        binders=(
            Binder(
                name="y",
                type=ENTITY,
                concept_id="K:s",
                quantification="undetermined",
            ),
        ),
    )
    results = check_equivalence(
        _snapshot(concepts=_concepts(), i_norms=(rule_a,)),
        [_bundle("A", rule_a)],
        [_bundle("B", rule_b)],
        mapping={},
        solver=_solver(),
    )
    assert results[0].disposition == "not_comparable", results[0].note
    assert "referent" in results[0].note


def test_an_undetermined_referent_leaves_the_coverage_open():
    """A coverage verdict that depends on an open referent is not decided."""
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            guard=_apply("K:approve", _var("x")),
            body=_apply("K:approve", _var("x")),
            binders=(
                Binder(
                    name="x",
                    type=ENTITY,
                    concept_id="K:s",
                    quantification="undetermined",
                ),
            ),
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            guard=_apply("K:approve", _var("x")),
            body=_apply("K:approve", _var("x")),
            binders=(
                Binder(
                    name="x",
                    type=ENTITY,
                    concept_id="K:s",
                    quantification="arbitrary",
                ),
            ),
        ),
    )
    results = check_compliance(
        _snapshot(concepts=_concepts(), i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    assert results
    assert results[0].disposition not in ("gap_candidate", "covered"), results[0].note
    assert "referent" in results[0].note


# -- the objects the case model cannot carry --------------------------------


def test_a_rule_that_binds_several_objects_leaves_the_domain():
    """More than one object of a type does not fit the single case model.

    The rule is left out of the domain and the reason is recorded.  It
    never produces a weaker verdict.
    """
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            guard=_apply("K:approve", _var("x")),
            body=_apply("K:approve", _var("x")),
            binders=(
                Binder(
                    name="x",
                    type=ENTITY,
                    concept_id="K:s",
                    quantification="multiple",
                ),
            ),
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            guard=_apply("K:approve", _var("x")),
            body=_apply("K:approve", _var("x")),
            binders=(
                Binder(
                    name="x",
                    type=ENTITY,
                    concept_id="K:s",
                    quantification="arbitrary",
                ),
            ),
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


# -- the particular objects --------------------------------------------------


def test_two_particular_objects_of_one_concept_are_two_actors():
    """Two bindings that name two different objects are not one actor.

    The text names one supplier on one side and another one on the
    other side.  The case model tells them apart, so the two versions
    do not talk about the same object.
    """
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("x")),
        body=_apply("K:approve", _var("x")),
        binders=(
            Binder(
                name="x",
                type=ENTITY,
                concept_id="K:s",
                quantification="definite",
                referent="甲方的供应商",
            ),
        ),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("y")),
        body=_apply("K:approve", _var("y")),
        binders=(
            Binder(
                name="y",
                type=ENTITY,
                concept_id="K:s",
                quantification="definite",
                referent="乙方的供应商",
            ),
        ),
    )
    results = check_equivalence(
        _snapshot(concepts=_concepts(), i_norms=(rule_a,)),
        [_bundle("A", rule_a)],
        [_bundle("B", rule_b)],
        mapping={},
        solver=_solver(),
    )
    assert results[0].disposition == "not_comparable", results[0].note


def test_one_particular_object_is_one_actor():
    """Two bindings that name the same object are one actor.

    This is the counterpart of the case above: the admission condition
    may not swallow the clauses that do bind the same object.
    """
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("x")),
        body=_apply("K:approve", _var("x")),
        binders=(
            Binder(
                name="x",
                type=ENTITY,
                concept_id="K:s",
                quantification="definite",
                referent="甲方的供应商",
            ),
        ),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("y")),
        body=_apply("K:approve", _var("y")),
        binders=(
            Binder(
                name="y",
                type=ENTITY,
                concept_id="K:s",
                quantification="definite",
                referent="甲方的供应商",
            ),
        ),
    )
    results = check_equivalence(
        _snapshot(concepts=_concepts(), i_norms=(rule_a,)),
        [_bundle("A", rule_a)],
        [_bundle("B", rule_b)],
        mapping={},
        solver=_solver(),
    )
    assert results[0].disposition == "equivalent", results[0].note


# -- the business role ------------------------------------------------------


def test_two_roles_of_one_type_are_two_actors():
    """The concept type and the business role are two layers.

    Two subjects of one type that play different roles are two actors
    of the case: they do not share one object, even though the type is
    the same.
    """
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("x")),
        body=_apply("K:approve", _var("x")),
        binders=(
            Binder(
                name="x",
                type=ENTITY,
                concept_id="K:s",
                quantification="arbitrary",
                role="K:winner",
            ),
        ),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("y")),
        body=_apply("K:approve", _var("y")),
        binders=(
            Binder(
                name="y",
                type=ENTITY,
                concept_id="K:s",
                quantification="arbitrary",
                role="K:candidate",
            ),
        ),
    )
    concepts = _concepts() + (
        _concept("K:winner", "中标供应商", kind=ConceptKind.ENTITY_TYPE),
        _concept("K:candidate", "候选供应商", kind=ConceptKind.ENTITY_TYPE),
    )
    results = check_equivalence(
        _snapshot(concepts=concepts, i_norms=(rule_a,)),
        [_bundle("A", rule_a)],
        [_bundle("B", rule_b)],
        mapping={},
        solver=_solver(),
    )
    assert results[0].disposition == "not_comparable", results[0].note


def test_one_role_of_one_type_is_one_actor():
    """Two subjects that play the same role share one object."""
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("x")),
        body=_apply("K:approve", _var("x")),
        binders=(
            Binder(
                name="x",
                type=ENTITY,
                concept_id="K:s",
                quantification="arbitrary",
                role="K:winner",
            ),
        ),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("y")),
        body=_apply("K:approve", _var("y")),
        binders=(
            Binder(
                name="y",
                type=ENTITY,
                concept_id="K:s",
                quantification="arbitrary",
                role="K:winner",
            ),
        ),
    )
    concepts = _concepts() + (
        _concept("K:winner", "中标供应商", kind=ConceptKind.ENTITY_TYPE),
    )
    results = check_equivalence(
        _snapshot(concepts=concepts, i_norms=(rule_a,)),
        [_bundle("A", rule_a)],
        [_bundle("B", rule_b)],
        mapping={},
        solver=_solver(),
    )
    assert results[0].disposition == "equivalent", results[0].note


# -- the objects the case model cannot decide -------------------------------


def test_a_rule_that_requires_the_existence_of_an_object_leaves_the_domain():
    """The existence of an object is not the requirement of an arbitrary
    participant.

    A single case model holds one actor and cannot say whether some
    other object would satisfy the requirement, so the rule leaves the
    domain and the reason is recorded.  The conclusion is not drawn over
    a model that cannot carry it.
    """
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            guard=_apply("K:approve", _var("x")),
            body=_apply("K:approve", _var("x")),
            binders=(
                Binder(
                    name="x",
                    type=ENTITY,
                    concept_id="K:s",
                    quantification="existential",
                ),
            ),
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            guard=_apply("K:approve", _var("x")),
            body=_apply("K:approve", _var("x")),
            binders=(
                Binder(
                    name="x",
                    type=ENTITY,
                    concept_id="K:s",
                    quantification="arbitrary",
                ),
            ),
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


def test_a_role_that_the_shared_library_does_not_know_keeps_the_object_open():
    """A declared role that is not normalised does not fall back to the type.

    Two objects of one type that play different roles are two actors of
    the case.  Sharing them because the role is still unknown is the
    mistake the case model was changed for, so the identity of the
    object stays an open question and the comparison is not decided.
    """
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("x")),
        body=_apply("K:approve", _var("x")),
        binders=(
            Binder(
                name="x",
                type=ENTITY,
                concept_id="K:s",
                quantification="arbitrary",
                role="K:unknown-role",
            ),
        ),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("y")),
        body=_apply("K:approve", _var("y")),
        binders=(
            Binder(
                name="y",
                type=ENTITY,
                concept_id="K:s",
                quantification="arbitrary",
            ),
        ),
    )
    results = check_equivalence(
        _snapshot(concepts=_concepts(), i_norms=(rule_a,)),
        [_bundle("A", rule_a)],
        [_bundle("B", rule_b)],
        mapping={},
        solver=_solver(),
    )
    assert results[0].disposition == "not_comparable", results[0].note
    assert "referent" in results[0].note or "identity" in results[0].note


def test_the_representative_and_the_named_object_are_not_one_object():
    """The text does not say that the named object is the representative.

    An arbitrary participant of a type and one particular object of that
    type are two actors of the case unless the text says they are one,
    so they are not forced to share one object.
    """
    rule_a = _rule(
        "i1|A|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("x")),
        body=_apply("K:approve", _var("x")),
        binders=(
            Binder(
                name="x",
                type=ENTITY,
                concept_id="K:s",
                quantification="arbitrary",
            ),
        ),
    )
    rule_b = _rule(
        "i1|B|r0",
        side=Side.EXTERNAL,
        guard=_apply("K:approve", _var("y")),
        body=_apply("K:approve", _var("y")),
        binders=(
            Binder(
                name="y",
                type=ENTITY,
                concept_id="K:s",
                quantification="definite",
                referent="本项目的某一方",
            ),
        ),
    )
    results = check_equivalence(
        _snapshot(concepts=_concepts(), i_norms=(rule_a,)),
        [_bundle("A", rule_a)],
        [_bundle("B", rule_b)],
        mapping={},
        solver=_solver(),
    )
    assert results[0].disposition == "not_comparable", results[0].note


def test_an_internal_rule_with_an_open_identity_does_not_carry_a_target():
    """An internal rule whose object identity is open cannot be used as a
    premise that covers an external target.

    The open object sits in the internal rule and not in the external
    target, so a check that only looked at the target would decide the
    coverage over a premise whose object nobody can tell apart.
    """
    internal = (
        _rule(
            "i1|internal|r0",
            side=Side.INTERNAL,
            guard=_apply("K:approve", _var("x")),
            body=_apply("K:approve", _var("x")),
            binders=(
                Binder(
                    name="x",
                    type=ENTITY,
                    concept_id="K:s",
                    quantification="arbitrary",
                    role="K:unknown-role",
                ),
            ),
        ),
    )
    external = (
        _rule(
            "i1|external|r0",
            side=Side.EXTERNAL,
            guard=_apply("K:approve", _var("x")),
            body=_apply("K:approve", _var("x")),
            binders=(
                Binder(
                    name="x",
                    type=ENTITY,
                    concept_id="K:s",
                    quantification="arbitrary",
                ),
            ),
        ),
    )
    results = check_compliance(
        _snapshot(concepts=_concepts(), i_norms=internal, e_norms=external),
        solver=_solver(),
    )
    assert results
    assert results[0].disposition not in ("covered", "gap_candidate"), results[0].note
    assert "identity" in results[0].note or "referent" in results[0].note


# -- the formalisation has to state it --------------------------------------


def _clause() -> AtomicClause:
    """The clause the mock answer is formalised from."""
    return AtomicClause(
        item_id="i1",
        side=Side.EXTERNAL,
        doc_id="d1",
        doc_version="v1",
        article_path=("第二章 采购方式", "第十条"),
        text="供应商应当报总经理审批。",
        brief_summary="供应商报批",
        mandatory_obligations=("供应商应当报总经理审批。",),
        content_hash="h" * 64,
        doc_title="测试管理办法",
    )


def _answer() -> dict:
    """A mock answer whose entity binder states no denotation."""
    return {
        "status": "complete",
        "concepts": [
            {
                "id": "c0",
                "kind": "entity_type",
                "name": "供应商",
                "definition": "提供货物或者服务的供应商。",
                "signature": {"params": [], "returns": "entity_type"},
                "evidence": [{"quote": "供应商"}],
            },
            {
                "id": "c1",
                "kind": "action",
                "name": "审批",
                "definition": "报总经理审批。",
                "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "bool"},
                "evidence": [{"quote": "报总经理审批"}],
            },
        ],
        "rules": [
            {
                "id": "r0",
                "kind": "norm",
                "modality": "O",
                "name": "供应商应当报批",
                "binders": [{"name": "x", "type": "entity_type", "concept": "c0"}],
                "formula": {
                    "op": "implies",
                    "args": [
                        {"op": "lit", "value": True, "type": "bool"},
                        {
                            "op": "apply",
                            "symbol": "c1",
                            "args": [{"op": "var", "name": "x"}],
                        },
                    ],
                },
                "evidence": [{"quote": "应当报总经理审批"}],
            }
        ],
    }


def test_an_entity_binder_without_a_denotation_is_a_compile_error():
    """A binder that does not state its denotation is refused.

    It is never read as a universal variable: the case model would
    have to guess whether the object is one particular object, several
    objects or an arbitrary participant.
    """
    answer = _answer()
    bundle, errors = compile_bundle(_clause(), answer, role="A")
    assert errors, "the binder without a denotation was accepted"
    assert any("quantification" in message for message in errors), errors
    assert not bundle.rules


def test_a_stated_denotation_compiles():
    """The same answer with the denotation stated is accepted.

    The error above is about the missing statement and not about the
    content of the rule.
    """
    answer = _answer()
    answer["rules"][0]["binders"][0]["quantification"] = "arbitrary"
    bundle, errors = compile_bundle(_clause(), answer, role="A")
    assert not errors, errors
    assert bundle.rules
    assert bundle.rules[0].binders[0].quantification == "arbitrary"


def test_a_definite_binder_without_a_referent_is_a_compile_error():
    """A definite binder has to name the object it denotes."""
    answer = _answer()
    answer["rules"][0]["binders"][0]["quantification"] = "definite"
    bundle, errors = compile_bundle(_clause(), answer, role="A")
    assert errors, "the definite binder without a referent was accepted"
    assert any("referent" in message for message in errors), errors
    assert not bundle.rules
