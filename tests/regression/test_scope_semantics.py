"""The regression tests of the scope of a regulation.

The applicability declaration of a regulation is a declaration about
the regulation itself: it is the condition under which the other
obligations of that regulation take effect, and it is not a requirement
that the internal rules have to entail.  Which clause is that
declaration is decided by what the clause is about and not by the shape
of its formula.

Two properties are hard requirements here:

* an ordinary constitutive definition or fact is not an applicability
  declaration, however particular the object it is about is;
* an applicability that cannot be matched to the target obligation
  stays undetermined, and no verdict rests on it.

The cases are the four lines of the review: an applicability
declaration, a constitutive fact, a constitutive definition and an
obligation.  They are decided on the real artefacts of the development
preflight when that run is in the checkout, and on the same four cases
without it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from policy_comparison.core.logic import (
    ApplyExpr,
    ImpliesExpr,
    LiteralExpr,
    Rule,
    VarExpr,
)
from policy_comparison.core.records import CanonicalConcept, KnowledgeSnapshot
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
    ValueType,
)
from policy_comparison.verify.compliance import (
    _document_of,
    _scope_statement,
    check_compliance,
)
from policy_comparison.verify.solver import Z3Solver

ENTITY = ValueType(kind=ExprTypeKind.ENTITY_TYPE)

REPO = Path(__file__).resolve().parents[2]
#: The artefacts of the development preflight.  The tests that read them
#: skip when the run is not in the checkout; they never invent a run.
RUN = REPO / "artifacts/local/runs/v2-preflight-dev-20261211T205647-b3140713/artifacts"
SNAPSHOT = RUN / "snapshot/K0.json"
#: The corpus of the documents of that run.
CORPUS = REPO / "data/第二轮-智网/解析与抽取结果/atoms-glm"
#: The constitutive fact of the corpus: the engineering department is the
#: department the project duration belongs to.  It is in the same
#: document as the applicability declaration of the run.
REAL_FACT_QUOTE = "工程部是项目工期归口管理部门"


def _var(name: str = "x") -> VarExpr:
    return VarExpr(name=name, type=ENTITY)


def _apply(symbol_id: str, *args) -> ApplyExpr:
    return ApplyExpr(
        symbol_id=symbol_id, args=tuple(args) or (_var(),), type=BOOL_TYPE
    )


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


def _norm(
    rule_id: str,
    *,
    side: Side,
    modality: Modality,
    guard,
    body,
    binders=(),
    item_ids=(),
    source_refs=(),
) -> Rule:
    formula = ImpliesExpr(args=(guard, body), type=BOOL_TYPE)
    return Rule(
        rule_id=rule_id,
        kind=RuleKind.NORM,
        modality=modality,
        side=side,
        item_ids=tuple(item_ids) or (rule_id,),
        binders=tuple(binders),
        formula=formula,
        activation=guard,
        consequent=body,
        source_refs=tuple(source_refs),
    )


def _solver() -> Z3Solver:
    return Z3Solver(timeout_ms=20000, keep_smt2=False)


# -- the four cases of the review ------------------------------------------


def _applicability_declaration() -> Rule:
    """The applicability declaration of a regulation."""
    return _norm(
        "e1|A|r0",
        side=Side.EXTERNAL,
        modality=Modality.CONSTITUTIVE,
        guard=_apply("K:class1", _var("p")),
        body=_apply("K:applies", _var("n"), _var("p")),
        binders=(
            Binder(
                name="n",
                type=ENTITY,
                concept_id="K:reg",
                quantification="definite",
                referent="本规范",
            ),
            Binder(name="p", type=ENTITY, concept_id="K:class1_type"),
        ),
        item_ids=("e1",),
        source_refs=(
            SourceRef(doc_id="d1", item_id="e1", quote="本规范适用于一至四类工程建设项目"),
        ),
    )


def _constitutive_fact() -> Rule:
    """A constitutive fact about one particular object."""
    return _norm(
        "e2|A|r0",
        side=Side.EXTERNAL,
        modality=Modality.CONSTITUTIVE,
        guard=_true(),
        body=_apply("K:wholly_owned", _var("c"), _var("g")),
        binders=(
            Binder(
                name="c",
                type=ENTITY,
                concept_id="K:company",
                quantification="definite",
                referent="本公司",
            ),
            Binder(
                name="g",
                type=ENTITY,
                concept_id="K:group",
                quantification="definite",
                referent="集团公司",
            ),
        ),
        item_ids=("e2",),
        source_refs=(
            SourceRef(doc_id="d1", item_id="e2", quote="本公司是集团公司的全资子公司"),
        ),
    )


def _constitutive_definition() -> Rule:
    """A constitutive definition about one particular object."""
    return _norm(
        "e3|A|r0",
        side=Side.EXTERNAL,
        modality=Modality.CONSTITUTIVE,
        guard=_true(),
        body=_apply("K:decision_body", _var("m"), _var("c")),
        binders=(
            Binder(
                name="m",
                type=ENTITY,
                concept_id="K:meeting",
                quantification="definite",
                referent="总经理办公会",
            ),
            Binder(
                name="c",
                type=ENTITY,
                concept_id="K:company",
                quantification="definite",
                referent="公司",
            ),
        ),
        item_ids=("e3",),
        source_refs=(
            SourceRef(
                doc_id="d1",
                item_id="e3",
                quote="总经理办公会是公司的经营管理决策机构",
            ),
        ),
    )


def _obligation() -> Rule:
    """An obligation of a regulation."""
    return _norm(
        "e4|A|r0",
        side=Side.EXTERNAL,
        modality=Modality.OBLIGATION,
        guard=_true(),
        body=_apply("K:convene", _var("m")),
        binders=(Binder(name="m", type=ENTITY, concept_id="K:manager"),),
        item_ids=("e4",),
        source_refs=(
            SourceRef(doc_id="d1", item_id="e4", quote="总经理应当组织召开办公会议"),
        ),
    )


def test_the_applicability_declaration_of_a_regulation_is_a_scope_statement():
    """The declaration that states the applicability is the scope.

    The regulation is the subject of the statement, and the statement
    is about the objects the regulation applies to.
    """
    assert _scope_statement(_applicability_declaration())


def test_a_constitutive_fact_is_not_an_applicability_declaration():
    """A fact about a particular object is not the scope of a regulation.

    "The company is a wholly owned subsidiary of the group" is
    constitutive and it is about one particular object, and it states
    nothing about the applicability of the regulation.
    """
    assert not _scope_statement(_constitutive_fact())


def test_a_constitutive_definition_is_not_an_applicability_declaration():
    """A definition of a particular object is not the scope of a regulation.

    "The general manager's office meeting is the decision body of the
    company" is constitutive and it is about one particular object, and
    it states nothing about the applicability of the regulation.
    """
    assert not _scope_statement(_constitutive_definition())


def test_an_obligation_is_not_an_applicability_declaration():
    """An obligation imposes a duty and states no applicability."""
    assert not _scope_statement(_obligation())


# -- the applicability that cannot be matched -------------------------------


def _domain(*, same_object: bool):
    """A regulation with a scope, an obligation and an internal rule."""
    concepts = (
        _concept("K:reg", "本规范", kind=ConceptKind.ENTITY_TYPE, params=()),
        _concept("K:class1_type", "一类项目", kind=ConceptKind.ENTITY_TYPE, params=()),
        _concept("K:project_type", "项目", kind=ConceptKind.ENTITY_TYPE, params=()),
        _concept("K:class1", "一类项目"),
        _concept("K:project", "项目"),
        _concept(
            "K:applies",
            "适用",
            kind=ConceptKind.ACTION,
            params=(("norm", ENTITY), ("project", ENTITY)),
        ),
        _concept("K:approve", "审批"),
    )
    internal = (
        _norm(
            "i1|A|r0",
            side=Side.INTERNAL,
            modality=Modality.OBLIGATION,
            guard=_apply("K:class1", _var("x")),
            body=_apply("K:approve", _var("x")),
            binders=(Binder(name="x", type=ENTITY, concept_id="K:class1_type"),),
            item_ids=("i1",),
            source_refs=(
                SourceRef(doc_id="d1", item_id="i1", quote="一类项目应当报批"),
            ),
        ),
    )
    target_type = "K:class1_type" if same_object else "K:project_type"
    target_predicate = "K:class1" if same_object else "K:project"
    external = (
        _norm(
            "e1|A|r0",
            side=Side.EXTERNAL,
            modality=Modality.OBLIGATION,
            guard=_apply(target_predicate, _var("x")),
            body=_apply("K:approve", _var("x")),
            binders=(Binder(name="x", type=ENTITY, concept_id=target_type),),
            item_ids=("e1",),
            source_refs=(
                SourceRef(doc_id="d1", item_id="e1", quote="项目应当报总经理审批"),
            ),
        ),
        _applicability_declaration(),
    )
    return KnowledgeSnapshot(
        revision=0,
        canonical_symbols=concepts,
        i_norms=internal,
        e_norms=external,
    )


def test_an_applicability_that_cannot_be_matched_to_the_target_stays_undetermined():
    """No verdict rests on an applicability nobody established.

    The scope of the regulation speaks about the projects of the first
    class and the target speaks about the projects: they are two actors
    of the case model, so the scope cannot say anything about this
    target.  The applicability is then an open question, and the check
    reports it as such instead of reporting a gap, a coverage or a
    non applicability that would all rest on it.
    """
    results = check_compliance(_domain(same_object=False), solver=_solver())
    targets = [
        result for result in results if result.target_rule_id == "e1|A|r0"
    ]
    assert len(targets) == 1
    target = targets[0]
    assert target.disposition == "applicability_undetermined", target.note
    assert target.status == "unknown"
    assert target.disposition not in (
        "gap_candidate",
        "covered",
        "conflict",
        "not_applicable",
        "excluded_by_internal",
    )


def test_an_applicability_that_can_be_matched_to_the_target_restricts_it():
    """Where the objects are one actor, the scope restricts the target.

    The scope speaks about the projects of the first class and the
    target speaks about the same projects, so the scope is the
    condition under which the target takes effect and the target is
    decided.
    """
    results = check_compliance(_domain(same_object=True), solver=_solver())
    targets = [
        result for result in results if result.target_rule_id == "e1|A|r0"
    ]
    assert len(targets) == 1
    target = targets[0]
    assert target.disposition != "applicability_undetermined", target.note
    assert target.disposition in ("covered", "gap_candidate", "conflict")


# -- the real artefacts of the run -----------------------------------------


@pytest.fixture(scope="module")
def real_snapshot() -> KnowledgeSnapshot:
    """The frozen snapshot of the development preflight."""
    if not SNAPSHOT.exists():
        pytest.skip("the development preflight run is not in this checkout")
    return KnowledgeSnapshot.model_validate(
        json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    )


def test_the_real_applicability_declaration_of_the_run_is_the_scope_of_its_regulation(
    real_snapshot: KnowledgeSnapshot,
):
    """The applicability clause of the run is the scope of its document.

    It is not a target of its own: it never becomes a gap of the
    internal rules.
    """
    scopes = [
        rule for rule in real_snapshot.e_norms if _scope_statement(rule)
    ]
    assert scopes, "the run declares the applicability of its regulation"
    documents = {_document_of(rule) for rule in scopes}
    assert len(documents) == 1
    results = check_compliance(real_snapshot, solver=_solver())
    scope_rows = [
        result for result in results if result.disposition == "scope_condition"
    ]
    assert scope_rows
    for row in scope_rows:
        assert row.status == "unknown"
    scope_rule_ids = {rule.rule_id for rule in scopes}
    assert not [
        result
        for result in results
        if result.target_rule_id in scope_rule_ids
        and result.disposition == "gap_candidate"
    ]


def test_the_real_constitutive_definitions_of_the_run_are_not_applicability_declarations(
    real_snapshot: KnowledgeSnapshot,
):
    """The constitutive definitions of the run state no applicability."""
    definitions = [
        rule
        for rule in list(real_snapshot.e_norms) + list(real_snapshot.i_norms)
        if rule.kind is RuleKind.DEFINITION
    ]
    assert definitions, "the run holds constitutive definitions"
    for rule in definitions:
        assert not _scope_statement(rule), rule.rule_id


def test_the_real_constitutive_fact_of_the_corpus_is_not_an_applicability_declaration():
    """The constitutive fact of the corpus states no applicability.

    The clause was not formalised in that run -- the formaliser took
    the obligations of its section -- so the rule is written in the
    shape the formaliser produces: an implication with one definite
    binder and a consequent that names it.  The source is the real
    clause of the corpus.
    """
    found = None
    for path in sorted(CORPUS.glob("*/atoms.json")):
        rows = json.loads(path.read_text(encoding="utf-8")).get("rows", [])
        for row in rows:
            if REAL_FACT_QUOTE in row.get("source_text", ""):
                found = row
                break
        if found is not None:
            break
    if found is None:
        pytest.skip("the corpus of the run is not in this checkout")
    item_id = found["id"]
    document = item_id.split(":")[0]
    rule = _norm(
        item_id + "|A|r0",
        side=Side.INTERNAL,
        modality=Modality.CONSTITUTIVE,
        guard=_true(),
        body=_apply("K:engineering_department", _var("d")),
        binders=(
            Binder(
                name="d",
                type=ENTITY,
                concept_id="K:department",
                quantification="definite",
                referent="工程部",
            ),
        ),
        item_ids=(item_id,),
        source_refs=(
            SourceRef(doc_id=document, item_id=item_id, quote=REAL_FACT_QUOTE),
        ),
    )
    assert not _scope_statement(rule)


def test_the_real_applicability_of_the_run_that_cannot_be_matched_stays_undetermined(
    real_snapshot: KnowledgeSnapshot,
):
    """The obligations of the regulation that declares its scope.

    The scope of that regulation speaks about the classes of the
    projects and its obligations speak about other objects, so the
    applicability of every one of them is an open question.  None of
    them carries a verdict that would rest on it.
    """
    scopes = [
        rule for rule in real_snapshot.e_norms if _scope_statement(rule)
    ]
    assert scopes, "the run declares the applicability of its regulation"
    document = _document_of(scopes[0])
    obligations = [
        rule
        for rule in real_snapshot.e_norms
        if rule.kind is RuleKind.NORM
        and not _scope_statement(rule)
        and _document_of(rule) == document
    ]
    assert obligations, "that regulation has obligations of its own"
    results = check_compliance(real_snapshot, solver=_solver())
    for obligation in obligations:
        rows = [
            result
            for result in results
            if result.target_rule_id == obligation.rule_id
        ]
        assert len(rows) == 1, obligation.rule_id
        row = rows[0]
        assert row.disposition == "applicability_undetermined", row.note
        assert row.status == "unknown"
    # the targets of the other documents keep their verdict: the open
    # question is the one of the regulation that declares its scope
    others = [
        result
        for result in results
        if result.disposition == "gap_candidate"
        and result.target_rule_id
        not in {rule.rule_id for rule in obligations}
    ]
    assert others
