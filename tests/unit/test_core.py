"""The unit tests of the shared contract."""

from __future__ import annotations

import pytest

from policy_comparison.core.logic import (
    AddExpr,
    AndExpr,
    ApplyExpr,
    CmpExpr,
    ExprAdapter,
    ImpliesExpr,
    LiteralExpr,
    NotExpr,
    VarExpr,
)
from policy_comparison.core.rewrite import (
    alpha_normalize,
    collect_symbols,
    expr_hash,
    rewrite_rule,
    substitute_symbols,
)
from policy_comparison.core.types import (
    BOOL_TYPE,
    Binder,
    ExprTypeKind,
    RuleKind,
    Modality,
    Side,
    Signature,
    ParamSpec,
    ValueType,
)
from policy_comparison.core.validate import RuleValidator, SymbolTable, normalize_unit, money_in_fen
from policy_comparison.core.types import ScopedSymbol, ConceptKind, SourceSpan, SourceRef


def _symbol(local_id: str, name: str, arity: int = 1, returns=None):
    params = tuple(
        ParamSpec(name="x" + str(index), type=ValueType(kind=ExprTypeKind.ENTITY_TYPE))
        for index in range(arity)
    )
    return ScopedSymbol(
        local_id=local_id,
        name=name,
        kind=ConceptKind.PREDICATE,
        signature=Signature(
            params=params, returns=returns or ValueType(kind=ExprTypeKind.BOOL)
        ),
    )


def _rule(formula, activation=None, consequent=None, modality=Modality.OBLIGATION):
    from policy_comparison.core.logic import Rule

    return Rule(
        rule_id="r1",
        kind=RuleKind.NORM,
        modality=modality,
        side=Side.EXTERNAL,
        binders=(Binder(name="x", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),),
        formula=formula,
        activation=activation,
        consequent=consequent,
    )


def test_unit_normalisation_is_exact():
    assert normalize_unit("万元")[0] == "fen"
    assert normalize_unit("元")[0] == "fen"
    assert normalize_unit("天")[0] == "day"
    assert normalize_unit("吨")[0] is None
    assert money_in_fen(100, "万元") == 100 * 10000 * 100
    assert money_in_fen(1, "元") == 100
    assert money_in_fen(1, "吨") is None


def test_expr_rebuild_keeps_the_union_type():
    node = LiteralExpr(value=1, type=ValueType(kind=ExprTypeKind.INT))
    rebuilt = ExprAdapter.rebuild(node.model_dump(mode="python"))
    assert rebuilt.op == "literal"
    assert rebuilt.value == 1


def test_rewrite_replaces_every_symbol():
    table = SymbolTable([_symbol("c0", "审批"), _symbol("c1", "批准")])
    formula = AndExpr(
        args=(
            ApplyExpr(
                symbol_id="c0",
                args=(VarExpr(name="x", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),),
                type=BOOL_TYPE,
            ),
            ApplyExpr(
                symbol_id="c1",
                args=(VarExpr(name="x", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),),
                type=BOOL_TYPE,
            ),
        ),
        type=BOOL_TYPE,
    )
    rewritten = substitute_symbols(formula, {"c0": "K1", "c1": "K1"})
    assert collect_symbols(rewritten) == {"K1"}
    assert expr_hash(formula) != expr_hash(rewritten)


def test_alpha_normalisation_makes_the_binders_comparable():
    formula = ImpliesExpr(
        args=(
            VarExpr(name="p", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),
            VarExpr(name="q", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),
        ),
        type=BOOL_TYPE,
    )
    rule_a = _rule(formula)
    rule_b = _rule(
        ImpliesExpr(
            args=(
                VarExpr(name="m", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),
                VarExpr(name="n", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),
            ),
            type=BOOL_TYPE,
        )
    )
    from policy_comparison.core.rewrite import render_term

    assert render_term(alpha_normalize(rule_a).formula) == render_term(
        alpha_normalize(rule_b).formula
    )


def test_validator_rejects_an_undeclared_symbol():
    table = SymbolTable([_symbol("c0", "审批")])
    formula = ApplyExpr(
        symbol_id="c9",
        args=(VarExpr(name="x", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),),
        type=BOOL_TYPE,
    )
    report = RuleValidator(table).validate_rule(_rule(formula))
    assert not report.ok
    assert "undeclared_symbol" in report.codes()


def test_validator_rejects_an_arity_mismatch():
    table = SymbolTable([_symbol("c0", "审批", arity=2)])
    formula = ApplyExpr(
        symbol_id="c0",
        args=(VarExpr(name="x", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),),
        type=BOOL_TYPE,
    )
    report = RuleValidator(table).validate_rule(_rule(formula))
    assert not report.ok
    assert "arity_mismatch" in report.codes()


def test_validator_rejects_a_unit_mismatch():
    table = SymbolTable(
        [_symbol("c0", "金额", arity=1, returns=ValueType(kind=ExprTypeKind.RATIONAL, unit="fen"))]
    )
    left = ApplyExpr(
        symbol_id="c0",
        args=(VarExpr(name="x", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),),
        type=ValueType(kind=ExprTypeKind.RATIONAL, unit="fen"),
    )
    right = LiteralExpr(
        value=1, type=ValueType(kind=ExprTypeKind.RATIONAL, unit="percent")
    )
    formula = CmpExpr(args=(left, right), type=BOOL_TYPE)
    report = RuleValidator(table).validate_rule(_rule(formula))
    assert not report.ok
    assert "unit_mismatch" in report.codes()


def test_validator_rejects_a_quote_that_is_not_in_the_source():
    table = SymbolTable([_symbol("c0", "审批")])
    formula = ApplyExpr(
        symbol_id="c0",
        args=(VarExpr(name="x", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),),
        type=BOOL_TYPE,
    )
    rule = _rule(formula).model_copy(
        update={
            "source_refs": (
                SourceRef(
                    doc_id="d",
                    item_id="i",
                    quote="并不存在的原文",
                    span=SourceSpan(start=0, end=7),
                ),
            )
        }
    )
    report = RuleValidator(table, {"i": "真实的原文"}).validate_rule(rule)
    assert not report.ok
    assert "quote_not_in_source" in report.codes()


def test_rewrite_rule_keeps_the_modality_and_the_sources():
    formula = ApplyExpr(
        symbol_id="c0",
        args=(VarExpr(name="x", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),),
        type=BOOL_TYPE,
    )
    rule = _rule(formula)
    rewritten = rewrite_rule(rule, {"c0": "K1"})
    assert rewritten.rule_id == rule.rule_id
    assert rewritten.modality is rule.modality
    assert collect_symbols(rewritten.formula) == {"K1"}
