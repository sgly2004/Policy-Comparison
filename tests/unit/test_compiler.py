"""The unit tests of the deterministic compiler of M1.

The compiler is the only place where the JSON of a model answer becomes
the typed AST.  These tests check the properties that the contract names
explicitly: a comparison is a comparison and never an implication, the
units are exact, the arity is checked, the evidence is anchored in the
original text, and a malformed answer produces an error and never a
silently accepted rule.
"""

from __future__ import annotations

import pytest

from policy_comparison.core.logic import CmpExpr
from policy_comparison.core.types import ExprTypeKind, Side
from policy_comparison.core.source import AtomicClause
from policy_comparison.formalize.compiler import compile_bundle


def _clause(text: str = "采购金额在100万元以上的项目，应当报总经理审批。") -> AtomicClause:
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


def _sync(payload: dict) -> dict:
    """Rebuild the formula of the rule from its activation and consequent.

    The formula is the only source of a rule, so a test that changes the
    activation or the consequent has to rebuild the formula: the
    compiler cross checks the three views against each other.
    """
    for rule in payload.get("rules") or []:
        activation = rule.get("activation")
        consequent = rule.get("consequent")
        if activation is None or consequent is None:
            continue
        guard = activation
        exceptions = rule.get("exceptions") or []
        if exceptions:
            negated = [{"op": "not", "args": [exception]} for exception in exceptions]
            subtracted = negated[0] if len(negated) == 1 else {"op": "or", "args": negated}
            guard = {"op": "and", "args": [guard, subtracted]}
        rule["formula"] = {"op": "implies", "args": [guard, consequent]}
    return payload


def _payload(**overrides) -> dict:
    payload = {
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
                "definition": "采购项目的金额，单位万元。",
                "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "rational"},
                "evidence": [{"quote": "采购金额"}],
            },
            {
                "id": "c2",
                "kind": "action",
                "name": "报批",
                "definition": "将采购项目报总经理审批。",
                "signature": {
                    "params": [
                        {"name": "actor", "type": "entity_type"},
                        {"name": "obj", "type": "entity_type"},
                    ],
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
                    "args": [
                        {"op": "var", "name": "x"},
                        {"op": "var", "name": "x"},
                    ],
                },
                "evidence": [{"quote": "应当报总经理审批"}],
            }
        ],
        "unresolved": [],
    }
    payload.update(overrides)
    return _sync(payload)


def test_a_comparison_is_a_comparison_and_not_an_implication():
    bundle, errors = compile_bundle(_clause(), _payload())
    assert not errors, errors
    rule = bundle.rules[0]
    activation = rule.activation
    assert activation is not None
    assert activation.op == "gt"
    assert isinstance(activation, CmpExpr)
    assert activation.op != "implies"
    # the comparison keeps the two sides
    assert activation.args[0].op == "apply"
    assert activation.args[1].op == "literal"


def test_every_comparison_operator_is_compiled_as_a_comparison():
    for operator in ("eq", "lt", "le", "gt", "ge"):
        payload = _payload()
        payload["rules"][0]["activation"]["op"] = operator
        _sync(payload)
        bundle, errors = compile_bundle(_clause(), payload)
        assert not errors, errors
        activation = bundle.rules[0].activation
        assert activation.op == operator, operator
        assert activation.op != "implies"


def test_the_threshold_is_converted_into_the_canonical_unit():
    bundle, errors = compile_bundle(_clause(), _payload())
    assert not errors, errors
    literal = bundle.rules[0].activation.args[1]
    # 100 万元 is 100 * 10000 * 100 分
    assert literal.value == 100 * 10000 * 100
    assert literal.type.unit == "fen"


def test_the_arity_of_a_concept_is_checked():
    payload = _payload()
    payload["rules"][0]["consequent"]["args"] = [{"op": "var", "name": "x"}]
    _sync(payload)
    bundle, errors = compile_bundle(_clause(), payload)
    assert errors
    assert any("arguments" in error for error in errors)
    assert not bundle.rules


def test_an_unknown_unit_is_an_error_and_not_a_guess():
    payload = _payload()
    payload["rules"][0]["activation"]["args"][1]["unit"] = "斤"
    _sync(payload)
    bundle, errors = compile_bundle(_clause(), payload)
    assert errors
    assert any("斤" in error for error in errors)


def test_a_quote_that_is_not_in_the_text_is_refused():
    payload = _payload()
    payload["rules"][0]["evidence"] = [{"quote": "并不存在的原文"}]
    bundle, errors = compile_bundle(_clause(), payload)
    assert errors
    assert any("not in the original text" in error for error in errors)
    assert not bundle.rules


def test_an_attribute_that_returns_bool_is_refused_with_an_actionable_message():
    payload = _payload()
    payload["concepts"][1]["signature"]["returns"] = "bool"
    bundle, errors = compile_bundle(_clause(), payload)
    assert errors
    assert any("attribute" in error and "bool" in error for error in errors)


def test_an_action_without_a_boolean_return_is_refused():
    payload = _payload()
    payload["concepts"][2]["signature"]["returns"] = "rational"
    bundle, errors = compile_bundle(_clause(), payload)
    assert errors
    assert any("bool" in error for error in errors)


def test_the_exception_is_folded_into_the_activation():
    payload = _payload()
    payload["rules"][0]["exceptions"] = [
        {
            "op": "not",
            "args": [
                {
                    "op": "apply",
                    "symbol": "c2",
                    "args": [
                        {"op": "var", "name": "x"},
                        {"op": "var", "name": "x"},
                    ],
                }
            ],
        }
    ]
    _sync(payload)
    bundle, errors = compile_bundle(_clause(), payload)
    assert not errors, errors
    formula = bundle.rules[0].formula
    # the whole normative content is one formula
    assert formula.op == "implies"
    assert formula.args[0].op == "and"
    assert formula.args[1].op == "apply"


def test_a_non_normative_clause_keeps_its_status():
    bundle, errors = compile_bundle(_clause(), _payload(status="non_normative", rules=[]))
    assert not errors, errors
    assert bundle.status == "non_normative"


def test_a_different_amount_produces_a_different_ast():
    first, errors_a = compile_bundle(_clause(), _payload())
    payload = _payload()
    payload["rules"][0]["activation"]["args"][1]["value"] = 200
    _sync(payload)
    second, errors_b = compile_bundle(_clause(), payload)
    assert not errors_a and not errors_b
    assert first.rules[0].activation.args[1].value != second.rules[0].activation.args[1].value
