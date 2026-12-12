"""One type standard for the whole pipeline.

The type of a value is decided by one rule: the unit decides the
dimension of the value, and the two operands of a comparison must have
the same type.  The formalisation compiler, the validator of the shared
knowledge base, the admission of the rules and the patch transaction
apply that rule the same way, so that a rule the compiler accepts is a
rule the knowledge base admits.

The last two tests read the real artefacts of the preflight run: the
business review found there that a comparison of a duration with a bare
number was accepted, and that a rule which does not type check entered
the shared knowledge base and blocked the revisions of other clauses.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from policy_comparison.core.logic import (
    ApplyExpr,
    CmpExpr,
    ImpliesExpr,
    LiteralExpr,
    Rule,
    VarExpr,
    rebuild_rule_fields,
)
from policy_comparison.core.records import KnowledgeSnapshot, Patch
from policy_comparison.core.source import AtomicClause
from policy_comparison.core.types import (
    BOOL_TYPE,
    Binder,
    ConceptKind,
    ExprTypeKind,
    Modality,
    ParamSpec,
    RuleKind,
    ScopedSymbol,
    Side,
    Signature,
    ValueType,
)
from policy_comparison.core.validate import (
    RuleValidator,
    SymbolTable,
    admit_rules,
    comparable_operands,
    symbol_table,
)
from policy_comparison.formalize.compiler import compile_bundle
from policy_comparison.optimize.patches import PatchValidator

RUN = "v2-preflight-dev-20261211T205647-b3140713"
ART = Path("artifacts/local/runs") / RUN / "artifacts"

#: The clause whose proposal the run made: the left operand of the
#: comparison is an entity and the right one is a duration.
ISSUE = "issue:eq:27af7dea54225b1e:pro0007:entry0003:atom0000"
ITEM = "27af7dea54225b1e:pro0007:entry0003:atom0000"

#: The rule of the expert fee clause that does not type check.
BROKEN = "5619421428082699:pro0004:entry0000:atom0000|A|r1"


# --------------------------------------------------------------------- fixtures


def _symbol(local_id: str, name: str, returns=None) -> ScopedSymbol:
    return ScopedSymbol(
        local_id=local_id,
        name=name,
        kind=ConceptKind.ATTRIBUTE,
        signature=Signature(
            params=(ParamSpec(name="x", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),),
            returns=returns or ValueType(kind=ExprTypeKind.RATIONAL),
        ),
    )


def _var(name: str = "x") -> VarExpr:
    return VarExpr(name=name, type=ValueType(kind=ExprTypeKind.ENTITY_TYPE))


def _rule(formula, rule_id: str = "r1") -> Rule:
    # the activation and the consequent are the projection of the
    # formula, exactly as the compiler leaves them
    return rebuild_rule_fields(
        Rule(
            rule_id=rule_id,
            kind=RuleKind.NORM,
            modality=Modality.OBLIGATION,
            side=Side.INTERNAL,
            binders=(Binder(name="x", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),),
            formula=formula,
        )
    )


def _comparison(op: str, left, right) -> CmpExpr:
    return CmpExpr(op=op, args=(left, right), type=BOOL_TYPE)


def _literal(value, unit: str = "", kind=ExprTypeKind.RATIONAL) -> LiteralExpr:
    return LiteralExpr(
        value=value,
        type=ValueType(kind=kind, unit=unit or None),
        unit=unit or None,
    )


def _clause(text: str = "评审专家的评审标准应当在二十个工作日内编制完成评审报告。") -> AtomicClause:
    return AtomicClause(
        item_id="doc1:pro0010:entry0001:atom0000",
        side=Side.EXTERNAL,
        doc_id="doc1",
        doc_version="v1",
        article_path=("第二章 评审", "第十条"),
        text=text,
        content_hash="h" * 64,
        doc_title="测试管理办法",
    )


def _payload(returns: str = "rational") -> dict:
    """A model answer that compares a number with a duration.

    The attribute returns a rational or a duration: the unit of the
    literal decides the dimension of the value, so the comparison is
    well typed only when the attribute is a duration too.
    """
    activation = {
        "op": "gt",
        "args": [
            {"op": "apply", "symbol": "c1", "args": [{"op": "var", "name": "x"}]},
            {"op": "lit", "type": "rational", "value": 20, "unit": "天"},
        ],
    }
    consequent = {
        "op": "apply",
        "symbol": "c2",
        "args": [{"op": "var", "name": "x"}],
    }
    return {
        "status": "complete",
        "concepts": [
            {
                "id": "c0",
                "kind": "entity_type",
                "name": "评审专家",
                "definition": "参加评审的专家。",
                "signature": {"params": [], "returns": "entity_type"},
                "evidence": [{"quote": "评审"}],
            },
            {
                "id": "c1",
                "kind": "attribute",
                "name": "评审标准",
                "definition": "评审专家的评审标准。",
                "signature": {
                    "params": [{"name": "x", "type": "entity_type"}],
                    "returns": returns,
                },
                "evidence": [{"quote": "标准"}],
            },
            {
                "id": "c2",
                "kind": "action",
                "name": "编制",
                "definition": "编制评审报告。",
                "signature": {
                    "params": [{"name": "obj", "type": "entity_type"}],
                    "returns": "bool",
                },
                "evidence": [{"quote": "编制"}],
            },
        ],
        "rules": [
            {
                "id": "r0",
                "kind": "norm",
                "modality": "O",
                "binders": [
                    {
                        "name": "x",
                        "type": "entity_type",
                        "concept": "c0",
                        "quantification": "arbitrary",
                    }
                ],
                "formula": {"op": "implies", "args": [activation, consequent]},
                "evidence": [{"quote": "编制"}],
            }
        ],
    }


# ------------------------------------------------------------------- the standard


def test_a_comparison_of_two_incompatible_operands_is_refused():
    """A number and an entity are not comparable, and the rule says so."""
    table = SymbolTable([_symbol("c0", "评审标准")])
    left = ApplyExpr(symbol_id="c0", args=(_var(),), type=ValueType(kind=ExprTypeKind.RATIONAL))
    right = _literal(20, "day", kind=ExprTypeKind.DURATION)
    formula = ImpliesExpr(
        args=(_comparison("le", left, right), _literal(True, kind=ExprTypeKind.BOOL)),
        type=BOOL_TYPE,
    )
    report = RuleValidator(table).validate_rule(_rule(formula))
    assert not report.ok
    assert "operand_type_mismatch" in report.codes()
    message = [issue.message for issue in report.issues if issue.code == "operand_type_mismatch"][0]
    # the message names the rule, the operator and the two operand types
    assert "r1" in message
    assert "le" in message
    assert "rational" in message
    assert "duration" in message


def test_a_comparison_of_compatible_operands_is_accepted():
    """Two numbers with the same unit, and two entities, are comparable."""
    table = SymbolTable([_symbol("c0", "评审标准", returns=ValueType(kind=ExprTypeKind.RATIONAL, unit="fen"))])
    left = ApplyExpr(
        symbol_id="c0", args=(_var(),), type=ValueType(kind=ExprTypeKind.RATIONAL, unit="fen")
    )
    cases = [
        _comparison("le", left, _literal(20, "fen")),
        # a number whose unit is not stated is fixed by the other side
        _comparison("le", _literal(20, "day", kind=ExprTypeKind.DURATION), _literal(1, "day", kind=ExprTypeKind.DURATION)),
        # two entities of the same kind may be compared for equality
        _comparison("eq", _var(), _var("y")),
    ]
    for formula in cases:
        report = RuleValidator(table).validate_rule(
            _rule(ImpliesExpr(args=(formula, _literal(True, kind=ExprTypeKind.BOOL)), type=BOOL_TYPE))
        )
        assert "operand_type_mismatch" not in report.codes(), formula
        assert "unit_mismatch" not in report.codes(), formula


def test_the_standard_names_the_reason_of_the_refusal():
    """The reason of the refusal says what the two operands are."""
    code, reason = comparable_operands(
        ValueType(kind=ExprTypeKind.RATIONAL, unit="fen"),
        ValueType(kind=ExprTypeKind.DURATION, unit="day"),
    )
    assert code == "operand_type_mismatch"
    assert "rational[fen]" in reason
    assert "duration[day]" in reason
    code, reason = comparable_operands(
        ValueType(kind=ExprTypeKind.RATIONAL, unit="fen"),
        ValueType(kind=ExprTypeKind.RATIONAL, unit="percent"),
    )
    assert code == "unit_mismatch"
    assert "rational[percent]" in reason


def test_the_unit_of_a_literal_decides_its_dimension():
    """A day is a duration, not a rational."""
    bundle, errors = compile_bundle(_clause(), _payload(returns="duration"), role="A")
    assert not errors, errors
    literal = bundle.rules[0].formula.args[0].args[1]
    assert literal.type.kind is ExprTypeKind.DURATION
    assert literal.type.unit == "day"


def test_a_comparison_of_a_number_and_a_duration_is_a_compile_error():
    """The compiler refuses what the knowledge base would refuse."""
    bundle, errors = compile_bundle(_clause(), _payload(), role="A")
    assert errors
    assert "same type" in errors[0], errors
    assert bundle.rules == ()


# ------------------------------------------------------------------- the admission


def test_a_rule_that_does_not_type_check_is_admitted_as_unsupported():
    """The rule is kept, marked, and not usable."""
    table = SymbolTable([_symbol("c0", "评审标准")])
    good = _rule(
        ImpliesExpr(
            args=(
                _comparison(
                    "le",
                    ApplyExpr(symbol_id="c0", args=(_var(),), type=ValueType(kind=ExprTypeKind.RATIONAL)),
                    _literal(20, "fen"),
                ),
                _literal(True, kind=ExprTypeKind.BOOL),
            ),
            type=BOOL_TYPE,
        ),
        rule_id="r1",
    )
    broken = _rule(
        ImpliesExpr(
            args=(
                _comparison(
                    "le",
                    ApplyExpr(symbol_id="c0", args=(_var(),), type=ValueType(kind=ExprTypeKind.RATIONAL)),
                    _literal(20, "day", kind=ExprTypeKind.DURATION),
                ),
                _literal(True, kind=ExprTypeKind.BOOL),
            ),
            type=BOOL_TYPE,
        ),
        rule_id="r2",
    )
    usable, refused = admit_rules([good, broken], table)
    assert [rule.rule_id for rule in usable] == ["r1"]
    assert [rule.rule_id for rule, _ in refused] == ["r2"]
    # the reason is kept with the rule, so that the gap stays visible
    assert "duration" in refused[0][0].unresolved[-1]
    assert refused[0][0].unresolved[-1] == refused[0][1]


def test_the_independent_rules_are_checked_with_the_same_standard():
    """A revision of the independent version cannot smuggle a bad operand."""
    table = SymbolTable([_symbol("c0", "评审标准")])
    formula = ImpliesExpr(
        args=(
            _comparison(
                "le",
                ApplyExpr(symbol_id="c0", args=(_var(),), type=ValueType(kind=ExprTypeKind.RATIONAL)),
                _literal(20, "day", kind=ExprTypeKind.DURATION),
            ),
            _literal(True, kind=ExprTypeKind.BOOL),
        ),
        type=BOOL_TYPE,
    )
    rule = Rule(
        rule_id="i1|B|r0",
        kind=RuleKind.NORM,
        modality=Modality.OBLIGATION,
        side=Side.EXTERNAL,
        binders=(Binder(name="x", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),),
        formula=formula,
    )
    snapshot = KnowledgeSnapshot(
        canonical_symbols=(),
        independent_norms=(rule,),
    )
    validator = PatchValidator(independent_rules=[rule])
    ok, error = validator._independent_types_ok(snapshot)
    assert not ok
    assert "duration" in error


# ------------------------------------------------------------------ the real run


def _artifacts() -> dict:
    if not (ART / "snapshot/K0.json").exists():
        pytest.skip("the preflight run of the 18 items is not in this checkout")
    if not (ART / "optimize/decisions.fidelity.json").exists():
        pytest.skip("the decisions of the run are not in this checkout")
    return {
        "snapshot": json.loads((ART / "snapshot/K0.json").read_text(encoding="utf-8")),
        "decisions": json.loads(
            (ART / "optimize/decisions.fidelity.json").read_text(encoding="utf-8")
        ),
    }


def _decision() -> dict:
    for entry in _artifacts()["decisions"]:
        if entry.get("issue_id") == ISSUE:
            return entry
    pytest.skip("the decision of the run is not in the artefact")


def _admitted(snapshot: KnowledgeSnapshot) -> KnowledgeSnapshot:
    """The snapshot the canonicalisation stage builds now."""
    table = symbol_table(snapshot.canonical_symbols)
    usable, refused = admit_rules(list(snapshot.i_norms) + list(snapshot.e_norms), table)
    refused_ids = {rule.rule_id for rule, _ in refused}
    return snapshot.model_copy(
        update={
            "i_norms": tuple(r for r in snapshot.i_norms if r.rule_id not in refused_ids),
            "e_norms": tuple(r for r in snapshot.e_norms if r.rule_id not in refused_ids),
            "unsupported_norms": tuple(rule for rule, _ in refused),
        }
    )


def test_the_rule_of_the_run_does_not_enter_the_shared_knowledge_base():
    """The expert fee rule is kept, but it is not a usable rule."""
    snapshot = KnowledgeSnapshot.model_validate(_artifacts()["snapshot"])
    after = _admitted(snapshot)
    assert after.hash() != snapshot.hash()
    usable = [rule.rule_id for rule in list(after.i_norms) + list(after.e_norms)]
    unsupported = [rule.rule_id for rule in after.unsupported_norms]
    assert BROKEN not in usable
    assert BROKEN in unsupported
    # the gap stays visible: the reason is kept with the rule
    reason = [rule.unresolved[-1] for rule in after.unsupported_norms if rule.rule_id == BROKEN][0]
    assert "day as a rational" in reason


def test_the_proposal_of_the_run_is_refused_by_the_type_gate():
    """The proposal of the run compares an entity with a duration."""
    entry = _decision()
    snapshot = _admitted(KnowledgeSnapshot.model_validate(_artifacts()["snapshot"]))
    text = ""
    for evidence in entry.get("evidence") or []:
        if evidence.get("kind") == "original_text":
            text = str(evidence.get("snippet") or "")
    patch = Patch(
        patch_id="regression-type-gate",
        base_hash=snapshot.hash(),
        operations=tuple(entry["detail"]["diagnosis"]["operations"]),
        reason="the proposal of the run, unchanged",
    )
    validator = PatchValidator(source_texts={ITEM: text})
    outcome = validator.apply(snapshot, patch)
    assert outcome.status == "rejected", outcome.reason
    assert "do not type check" in outcome.reason
    # the message names the rule, the operator and the two operand types
    assert ITEM + "|A|r0" in outcome.reason
    assert "le" in outcome.reason
    assert "entity_type" in outcome.reason
    assert "duration" in outcome.reason
    # the type error of the knowledge base is not what blocks it
    assert outcome.checks["preexisting_type_error"] == ""


def test_a_count_unit_compiles_as_an_integer_without_truncation():
    payload = _payload(returns="rational")
    payload["concepts"][1]["signature"]["returns"] = {"type": "rational", "unit": "项"}
    raw = payload["rules"][0]["formula"]["args"][0]["args"][1]
    raw["unit"] = "项"
    bundle, errors = compile_bundle(_clause(), payload, role="A")
    assert not errors, errors
    literal = bundle.rules[0].formula.args[0].args[1]
    assert literal.type.kind is ExprTypeKind.INT
    assert literal.type.unit is None
    assert literal.value == 20

    raw["value"] = 20.5
    bundle, errors = compile_bundle(_clause(), payload, role="A")
    assert any("count literal must be an integer" in error for error in errors)
    assert not bundle.rules
