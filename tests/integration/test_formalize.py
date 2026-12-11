"""The integration tests of M1: the model answer becomes a typed AST."""

from __future__ import annotations

import json

from policy_comparison.formalize.compiler import compile_bundle
from policy_comparison.formalize.prompts import build_messages, prompt_hash
from policy_comparison.formalize.service import Formalizer


def _answer(**overrides):
    payload = {
        "status": "complete",
        "concepts": [
            {
                "id": "c0",
                "kind": "entity_type",
                "name": "货物和服务项目",
                "definition": "以货物和服务为标的的采购项目。",
                "signature": {
                    "params": [{"name": "x", "type": "entity_type"}],
                    "returns": "bool",
                },
                "scope": "",
                "aliases": [],
                "evidence": [{"quote": "货物和服务项目"}],
                "unresolved": [],
            },
            {
                "id": "c1",
                "kind": "attribute",
                "name": "采购金额",
                "definition": "项目的采购金额。",
                "signature": {
                    "params": [{"name": "x", "type": "entity_type"}],
                    "returns": {"type": "rational", "unit": "元"},
                },
                "scope": "",
                "aliases": [],
                "evidence": [{"quote": "采购金额在100万元以上"}],
                "unresolved": [],
            },
            {
                "id": "c2",
                "kind": "action",
                "name": "公开招标采购",
                "definition": "以公开招标方式实施采购。",
                "signature": {
                    "params": [{"name": "x", "type": "entity_type"}],
                    "returns": "bool",
                },
                "scope": "",
                "aliases": [],
                "evidence": [{"quote": "应当采用公开招标方式采购"}],
                "unresolved": [],
            },
        ],
        "rules": [
            {
                "id": "r0",
                "kind": "norm",
                "modality": "O",
                "name": "100万元以上必须公开招标",
                "binders": [{"name": "x", "type": "entity_type", "concept": "c0", "quantification": "arbitrary"}],
                "formula": {
                    "op": "implies",
                    "args": [
                        {
                            "op": "gt",
                            "args": [
                                {"op": "apply", "symbol": "c1", "args": [{"op": "var", "name": "x"}]},
                                {"op": "lit", "value": 1000000, "unit": "元", "type": "rational"},
                            ],
                        },
                        {"op": "apply", "symbol": "c2", "args": [{"op": "var", "name": "x"}]},
                    ],
                },
                "activation": {
                    "op": "gt",
                    "args": [
                        {"op": "apply", "symbol": "c1", "args": [{"op": "var", "name": "x"}]},
                        {"op": "lit", "value": 1000000, "unit": "元", "type": "rational"},
                    ],
                },
                "condition": None,
                "consequent": {"op": "apply", "symbol": "c2", "args": [{"op": "var", "name": "x"}]},
                "exceptions": [],
                "validity": "",
                "unresolved": [],
                "evidence": [{"quote": "采购金额在100万元以上的货物和服务项目，应当采用公开招标方式采购。"}],
            }
        ],
        "unresolved": [],
    }
    payload.update(overrides)
    return payload


def test_a_valid_answer_becomes_a_bundle(clause):
    bundle, errors = compile_bundle(clause, _answer(), role="A")
    assert errors == []
    assert bundle.status == "complete"
    assert len(bundle.concepts) == 3
    assert len(bundle.rules) == 1
    rule = bundle.rules[0]
    assert rule.rule_id.endswith("|r0")
    assert rule.formula.op == "implies"
    assert rule.source_refs
    assert rule.source_refs[0].span is not None


def test_the_amount_is_converted_into_the_canonical_unit(clause):
    bundle, errors = compile_bundle(clause, _answer(), role="A")
    assert errors == []
    literal = bundle.rules[0].formula.args[0].args[1]
    assert literal.value == 1000000 * 100
    assert literal.type.unit == "fen"


def test_an_unknown_symbol_is_refused(clause):
    payload = _answer()
    payload["rules"][0]["formula"]["args"][1]["symbol"] = "c9"
    bundle, errors = compile_bundle(clause, payload, role="A")
    assert errors
    assert any("unknown concept" in e for e in errors)


def test_a_quote_that_is_not_in_the_source_is_refused(clause):
    payload = _answer()
    payload["rules"][0]["evidence"] = [{"quote": "这句话不在原文里"}]
    bundle, errors = compile_bundle(clause, payload, role="A")
    assert errors
    assert any("not in the original text" in e for e in errors)


def test_the_modality_is_kept(clause):
    payload = _answer()
    payload["rules"][0]["modality"] = "F"
    # a prohibition states the negated behaviour in the formula itself
    payload["rules"][0]["formula"]["args"][1] = {
        "op": "not",
        "args": [payload["rules"][0]["consequent"]],
    }
    bundle, errors = compile_bundle(clause, payload, role="A")
    assert errors == []
    assert bundle.rules[0].modality.value == "F"


def test_an_exception_is_folded_into_the_activation(clause):
    payload = _answer()
    payload["rules"][0]["exceptions"] = [
        {"op": "lit", "value": True, "type": "bool"}
    ]
    # the exception is subtracted from the guard of the formula, because
    # the formula is the only source of the rule
    payload["rules"][0]["formula"]["args"][0] = {
        "op": "and",
        "args": [
            payload["rules"][0]["activation"],
            {"op": "not", "args": [{"op": "lit", "value": True, "type": "bool"}]},
        ],
    }
    bundle, errors = compile_bundle(clause, payload, role="A")
    assert errors == []
    assert bundle.rules[0].exceptions
    assert bundle.rules[0].formula.args[0].op == "and"


def test_the_prompt_contains_the_original_text_and_the_context(clause):
    messages = build_messages(clause, ["定义 [same_chapter] 招标: 指公开招标"])
    user = messages[-1]["content"]
    assert "original_text:" in user
    assert "采购金额在100万元" in user
    assert "定义 [same_chapter] 招标" in user


def test_the_prompt_hash_is_stable():
    assert prompt_hash() == prompt_hash()


def test_the_service_repairs_a_structural_failure(clause, mock_client):
    client = mock_client(payload=_answer())
    broken = _answer()
    broken["rules"][0]["formula"]["args"][1]["symbol"] = "c9"
    client.payload = broken
    formalizer = Formalizer(client, max_attempts=2)
    bundle = formalizer.formalize(clause, role="A")
    assert bundle.status in ("partial", "failed")
    assert len(client.calls) >= 2
    assert "unknown concept" in bundle.error or "unknown concept" in " ".join(bundle.unresolved)
