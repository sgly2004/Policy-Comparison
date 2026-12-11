"""The V2.1 contract tests of M1 (issue #9, F-R1 and F-R2).

The tests use the real prompt builder, the real compiler and the real
service.  The model is a test double, because a unit test must not call
a gateway; every assertion is about the compiled AST, about the schema,
about the content of the request and about the recorded attempts.

F-R1: the request and the source data must agree with the configuration.
F-R2: the formula is the only semantic source.
"""

from __future__ import annotations

import json

from policy_comparison.core.logic import norm_projection
from policy_comparison.core.rewrite import render_term
from policy_comparison.core.source import AtomicClause
from policy_comparison.core.types import Side
from policy_comparison.core.validate import RuleValidator, SymbolTable
from policy_comparison.formalize.compiler import compile_bundle
from policy_comparison.formalize.prompts import (
    FORMALIZER_FEWSHOT,
    FORMALIZER_PROMPT_VERSION,
    FORMALIZER_SYSTEM,
    build_user_prompt,
    prompt_hash,
)
from policy_comparison.formalize.schema import LOCAL_BUNDLE_SCHEMA, LOCAL_SCHEMA_VERSION
from policy_comparison.formalize.service import Formalizer

#: The prompt hash of the reviewed revision b7b3ef8.  The schema and the
#: prompt changed, so the hash has to change with them.
OLD_PROMPT_HASH = "3c8b90861138c8a5b63f5c1e0091dd12c784c10e28a1ebd93cbb2577154587d4"


# --------------------------------------------------------------- fixtures


def _clause() -> AtomicClause:
    """One atomic clause with every field the extraction already produced."""
    text = (
        "## 第二章 采购方式\n\n### 第十条\n"
        "采购金额在100万元以上的货物和服务项目，应当采用公开招标方式采购。\n"
        "本办法所称重大采购项目，是指采购金额在100万元以上的采购项目。\n"
        "紧急情况除外。\n"
    )
    return AtomicClause(
        item_id="doc1:pro0010:entry0001:atom0000",
        side=Side.EXTERNAL,
        doc_id="doc1",
        doc_version="v1",
        article_path=("第二章 采购方式", "第十条"),
        text=text,
        brief_summary="公开招标的金额门槛与重大采购项目的定义。",
        mandatory_obligations=(
            "采购金额在100万元以上的货物和服务项目，应当采用公开招标方式采购。",
        ),
        prohibited_actions=("擅自变更采购方式",),
        conditional_requirements=("采购金额在100万元以上",),
        timeline_requirements=("采购实施前",),
        thresholds=("金额>=100万元",),
        exceptions=("紧急情况除外",),
        penalties=("按公司规定处罚",),
        enforcement_authority="采购管理部门",
        scope_text="货物和服务采购",
        content_hash="h" * 64,
        doc_title="测试管理办法",
    )


def _concepts() -> list:
    return [
        {
            "id": "c0",
            "kind": "entity_type",
            "name": "采购项目",
            "definition": "需要采购的货物或者服务项目。",
            "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "bool"},
            "evidence": [{"quote": "采购项目"}],
        },
        {
            "id": "c1",
            "kind": "attribute",
            "name": "采购金额",
            "definition": "采购项目的金额，单位元。",
            "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "rational"},
            "evidence": [{"quote": "采购金额"}],
        },
        {
            "id": "c2",
            "kind": "action",
            "name": "公开招标采购",
            "definition": "以公开招标方式实施采购。",
            "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "bool"},
            "evidence": [{"quote": "公开招标方式采购"}],
        },
        {
            "id": "c3",
            "kind": "predicate",
            "name": "重大采购项目",
            "definition": "采购金额在100万元以上的采购项目。",
            "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "bool"},
            "evidence": [{"quote": "重大采购项目"}],
        },
    ]


def _threshold() -> dict:
    return {
        "op": "gt",
        "args": [
            {"op": "apply", "symbol": "c1", "args": [{"op": "var", "name": "x"}]},
            {"op": "lit", "value": 1000000, "unit": "元", "type": "rational"},
        ],
    }


def _answer(**overrides) -> dict:
    """One answer in the V2.1 contract: the formula is the only source."""
    payload = {
        "status": "complete",
        "concepts": _concepts(),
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
                        _threshold(),
                        {"op": "apply", "symbol": "c2", "args": [{"op": "var", "name": "x"}]},
                    ],
                },
                "evidence": [
                    {
                        "quote": "采购金额在100万元以上的货物和服务项目，应当采用公开招标方式采购。"
                    }
                ],
            },
            {
                "id": "r1",
                "kind": "definition",
                "modality": "C",
                "name": "重大采购项目的定义",
                "binders": [{"name": "x", "type": "entity_type", "concept": "c0", "quantification": "arbitrary"}],
                "defined_symbol": "c3",
                "direction": "equivalent",
                "formula": {
                    "op": "iff",
                    "args": [
                        {"op": "apply", "symbol": "c3", "args": [{"op": "var", "name": "x"}]},
                        {
                            "op": "and",
                            "args": [
                                {"op": "apply", "symbol": "c0", "args": [{"op": "var", "name": "x"}]},
                                _threshold(),
                            ],
                        },
                    ],
                },
                "evidence": [
                    {"quote": "本办法所称重大采购项目，是指采购金额在100万元以上的采购项目。"}
                ],
            },
        ],
        "unresolved": [],
    }
    payload.update(overrides)
    return payload


def _broken_answer() -> dict:
    """An answer that references a concept that does not exist."""
    payload = _answer()
    payload["rules"][0]["formula"]["args"][1]["symbol"] = "c9"
    return payload


class StrictClient:
    """A client with the signature of the real one: no arbitrary keywords.

    The real client takes the model from its own configuration, so the
    formalizer has to make sure that the client really sends it.
    """

    def __init__(self, payload=None, answers=None, model="glm-pro"):
        self.payload = payload
        self.answers = list(answers) if answers is not None else None
        self.calls = []
        self.model_name = ""
        self._profile_model = model

    @property
    def model(self):
        return self.model_name or self._profile_model

    def chat(self, messages, *, temperature=0.0, schema="", subject="", max_retries=None):
        self.calls.append(
            {
                "messages": messages,
                "temperature": temperature,
                "schema": schema,
                "subject": subject,
                "model": self.model,
            }
        )
        index = len(self.calls) - 1
        payload = self.payload if self.answers is None else self.answers[index]
        return {
            "answer": json.dumps(payload, ensure_ascii=False),
            "parsed": payload,
            "identity": "identity-" + str(len(self.calls)),
            "replayed": False,
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
            "model": self.model,
        }


# --------------------------------------------------------------- F-R1


def test_the_request_carries_the_configured_model_and_the_configured_temperature():
    client = StrictClient(payload=_answer())
    formalizer = Formalizer(client, model_name="qwen-max", temperature=0.35, max_attempts=2)
    bundle = formalizer.formalize(_clause(), role="A")
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["temperature"] == 0.35
    assert call["model"] == "qwen-max"
    assert bundle.model == "qwen-max"
    assert bundle.usage["model"] == "qwen-max"
    assert bundle.usage["temperature"] == 0.35
    assert bundle.usage["attempts"] == 1
    assert bundle.usage["max_attempts"] == 2


def test_a_client_without_a_model_keyword_still_sends_the_configured_model():
    client = StrictClient(payload=_answer())
    formalizer = Formalizer(client, model_name="deepseek-v4", temperature=0.2)
    formalizer.formalize(_clause(), role="A")
    assert len(client.calls) == 1
    assert client.calls[0]["model"] == "deepseek-v4"
    assert client.calls[0]["temperature"] == 0.2


def test_the_number_of_attempts_follows_the_configuration():
    client = StrictClient(answers=[_broken_answer()] * 4)
    formalizer = Formalizer(client, max_attempts=2)
    bundle = formalizer.formalize(_clause(), role="A")
    assert len(client.calls) == 2
    assert bundle.attempts == 2
    assert bundle.usage["attempts"] == 2
    assert bundle.usage["max_attempts"] == 2


def test_the_default_number_of_attempts_is_the_configured_one():
    client = StrictClient(answers=[_broken_answer()] * 4)
    formalizer = Formalizer(client)
    formalizer.formalize(_clause(), role="A")
    assert len(client.calls) == 4


def test_every_attempt_is_recorded_with_its_identity_its_usage_and_its_errors():
    client = StrictClient(answers=[_broken_answer(), _broken_answer()])
    formalizer = Formalizer(client, model_name="glm-pro", temperature=0.0, max_attempts=2)
    formalizer.formalize(_clause(), role="A")
    records = formalizer.attempts[0]["attempts"]
    assert len(records) == 2
    for index, record in enumerate(records):
        assert record["attempt"] == index + 1
        assert record["identity"] == "identity-" + str(index + 1)
        assert record["usage"] == {"prompt_tokens": 11, "completion_tokens": 7}
        assert record["replayed"] is False
        assert record["model"] == "glm-pro"
        assert record["temperature"] == 0.0
        assert record["errors"]
        assert any("unknown concept" in error for error in record["errors"])


def test_the_bundle_records_the_request_identity_and_the_prompt_hash():
    client = StrictClient(payload=_answer())
    bundle = Formalizer(client).formalize(_clause(), role="A")
    assert bundle.prompt_hash == prompt_hash()
    assert bundle.usage["prompt_hash"] == prompt_hash()
    assert bundle.usage["request_identities"] == ["identity-1"]


def test_the_request_carries_the_whole_clause_context():
    clause = _clause()
    prompt = build_user_prompt(clause)
    assert "original_text:" in prompt
    assert clause.text in prompt
    assert "summary: " + clause.brief_summary in prompt
    assert "mandatory_obligations: " in prompt
    assert clause.mandatory_obligations[0] in prompt
    assert "prohibited_actions: " in prompt
    assert clause.prohibited_actions[0] in prompt
    assert "conditional_requirements: " in prompt
    assert clause.conditional_requirements[0] in prompt
    assert "timeline_requirements: " in prompt
    assert clause.timeline_requirements[0] in prompt
    assert "thresholds: " in prompt
    assert clause.thresholds[0] in prompt
    assert "exceptions: " in prompt
    assert clause.exceptions[0] in prompt
    assert "penalties: " in prompt
    assert clause.penalties[0] in prompt
    assert "enforcement_authority: " + clause.enforcement_authority in prompt
    assert "scope: " + clause.scope_text in prompt
    assert "chapter_path: " in prompt
    assert "document: " in prompt
    # the original text is the authority, the summary is a hint
    assert "original_text 是唯一权威来源" in prompt
    assert "只是同一次抽取得到的提示" in prompt


def test_the_registry_hint_stays_a_hint():
    hint = [
        {
            "name": "公开招标",
            "kind": "action",
            "definition": "以公开招标方式实施采购。",
            "returns": "bool",
        }
    ]
    client = StrictClient(payload=_answer())
    Formalizer(client).formalize(_clause(), role="B", registry_hint=hint)
    prompt = client.calls[0]["messages"][-1]["content"]
    assert "公开招标" in prompt
    assert "bool" in prompt
    # no rule of role A is in the request of role B
    assert "implies" not in prompt
    assert "apply" not in prompt
    assert "r0" not in prompt


def test_the_two_roles_use_two_different_models():
    client_a = StrictClient(payload=_answer())
    client_b = StrictClient(payload=_answer())
    Formalizer(client_a, model_name="glm-pro").formalize(_clause(), role="A")
    Formalizer(client_b, model_name="deepseek").formalize(
        _clause(), role="B", registry_hint=[{"name": "公开招标", "kind": "action"}]
    )
    assert client_a.calls[0]["model"] == "glm-pro"
    assert client_b.calls[0]["model"] == "deepseek"
    assert client_a.calls[0]["model"] != client_b.calls[0]["model"]


def test_the_repair_call_carries_the_error_message():
    client = StrictClient(answers=[_broken_answer(), _answer()])
    formalizer = Formalizer(client, max_attempts=2)
    bundle = formalizer.formalize(_clause(), role="A")
    assert len(client.calls) == 2
    repair = client.calls[1]["messages"][-1]["content"]
    assert "unknown concept" in repair
    assert bundle.status == "complete"


# --------------------------------------------------------------- F-R2


def test_the_activation_and_the_consequent_are_projected_from_the_formula():
    bundle, errors = compile_bundle(_clause(), _answer(), role="A")
    assert errors == []
    rule = bundle.rules[0]
    guard, consequent = norm_projection(rule)
    assert render_term(rule.activation) == render_term(guard)
    assert render_term(rule.consequent) == render_term(consequent)
    assert rule.formula.op == "implies"
    assert rule.formula.args[0].op == "gt"


def test_a_consequent_that_contradicts_the_formula_is_refused():
    payload = _answer()
    payload["rules"][0]["consequent"] = {
        "op": "apply",
        "symbol": "c0",
        "args": [{"op": "var", "name": "x"}],
    }
    bundle, errors = compile_bundle(_clause(), payload, role="A")
    assert errors
    assert any("consequent" in error and "formula" in error for error in errors)
    assert not any(rule.rule_id.endswith("|r0") for rule in bundle.rules)


def test_an_activation_that_contradicts_the_formula_is_refused():
    payload = _answer()
    payload["rules"][0]["activation"] = {
        "op": "apply",
        "symbol": "c0",
        "args": [{"op": "var", "name": "x"}],
    }
    bundle, errors = compile_bundle(_clause(), payload, role="A")
    assert errors
    assert any("activation" in error and "formula" in error for error in errors)
    assert not any(rule.rule_id.endswith("|r0") for rule in bundle.rules)


def test_a_prohibition_keeps_the_banned_action_as_the_consequent():
    payload = _answer()
    payload["rules"] = [
        {
            "id": "r0",
            "kind": "norm",
            "modality": "F",
            "name": "不得擅自变更采购方式",
            "binders": [{"name": "x", "type": "entity_type", "concept": "c0", "quantification": "arbitrary"}],
            "formula": {
                "op": "implies",
                "args": [
                    {"op": "lit", "value": True, "type": "bool"},
                    {
                        "op": "not",
                        "args": [
                            {
                                "op": "apply",
                                "symbol": "c2",
                                "args": [{"op": "var", "name": "x"}],
                            }
                        ],
                    },
                ],
            },
            "evidence": [{"quote": "公开招标方式采购"}],
        }
    ]
    bundle, errors = compile_bundle(_clause(), payload, role="A")
    assert errors == []
    rule = bundle.rules[0]
    assert rule.modality.value == "F"
    assert rule.formula.args[1].op == "not"
    assert rule.consequent.op == "apply"
    assert rule.consequent.symbol_id == _clause().item_id + "|A|c2"


def test_a_definition_without_a_defined_symbol_is_refused():
    payload = _answer()
    del payload["rules"][1]["defined_symbol"]
    bundle, errors = compile_bundle(_clause(), payload, role="A")
    assert errors
    assert any("defined_symbol" in error for error in errors)
    assert not any(rule.rule_id.endswith("|r1") for rule in bundle.rules)


def test_a_definition_states_the_symbol_it_defines_and_its_direction():
    bundle, errors = compile_bundle(_clause(), _answer(), role="A")
    assert errors == []
    definition = bundle.rules[1]
    assert definition.kind.value == "definition"
    assert definition.defined_symbol == _clause().item_id + "|A|c3"
    assert definition.definition_direction == "equivalent"


def test_a_definition_with_an_unknown_direction_is_refused():
    payload = _answer()
    payload["rules"][1]["direction"] = "maybe"
    bundle, errors = compile_bundle(_clause(), payload, role="A")
    assert errors
    assert any("direction" in error for error in errors)
    assert not any(rule.rule_id.endswith("|r1") for rule in bundle.rules)


def test_an_entity_binder_without_a_concept_is_refused():
    payload = _answer()
    del payload["rules"][0]["binders"][0]["concept"]
    bundle, errors = compile_bundle(_clause(), payload, role="A")
    assert errors
    assert any("concept" in error for error in errors)
    assert not any(rule.rule_id.endswith("|r0") for rule in bundle.rules)


def test_the_binder_carries_the_concept_it_ranges_over():
    bundle, errors = compile_bundle(_clause(), _answer(), role="A")
    assert errors == []
    rule = bundle.rules[0]
    assert rule.binders[0].concept_id == _clause().item_id + "|A|c0"
    assert rule.binders[0].type.kind.value == "entity_type"


def test_the_exception_of_the_formula_becomes_the_exception_of_the_rule():
    payload = _answer()
    payload["concepts"].append(
        {
            "id": "c4",
            "kind": "predicate",
            "name": "紧急采购项目",
            "definition": "处于紧急状态的采购项目。",
            "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "bool"},
            "evidence": [{"quote": "紧急情况除外"}],
        }
    )
    payload["rules"][0]["formula"]["args"][0] = {
        "op": "and",
        "args": [
            _threshold(),
            {
                "op": "not",
                "args": [
                    {
                        "op": "apply",
                        "symbol": "c4",
                        "args": [{"op": "var", "name": "x"}],
                    }
                ],
            },
        ],
    }
    bundle, errors = compile_bundle(_clause(), payload, role="A")
    assert errors == []
    rule = bundle.rules[0]
    assert len(rule.exceptions) == 1
    assert rule.exceptions[0].symbol_id == _clause().item_id + "|A|c4"
    assert rule.activation.op == "and"


def test_the_compiled_rules_agree_with_their_formula():
    bundle, errors = compile_bundle(_clause(), _answer(), role="A")
    assert errors == []
    table = SymbolTable(bundle.concepts)
    report = RuleValidator(table).validate_rules(bundle.rules)
    assert report.codes() == []


def test_the_schema_version_and_the_prompt_version_were_bumped():
    assert LOCAL_SCHEMA_VERSION == "pc-local-bundle/2.4"
    assert FORMALIZER_PROMPT_VERSION == "pc-formalizer/2.4"
    assert prompt_hash() != OLD_PROMPT_HASH


def test_the_schema_declares_the_new_fields():
    rule_properties = LOCAL_BUNDLE_SCHEMA["properties"]["rules"]["items"]["properties"]
    assert rule_properties["defined_symbol"]["type"] == "string"
    assert rule_properties["direction"]["enum"] == ["equivalent", "implies", "disjoint"]
    binder_properties = rule_properties["binders"]["items"]["properties"]
    assert binder_properties["concept"]["type"] == "string"
    assert binder_properties["quantification"]["enum"] == [
        "arbitrary",
        "definite",
        "existential",
        "multiple",
        "undetermined",
    ]
    assert binder_properties["referent"]["type"] == "string"
    assert binder_properties["role"]["type"] == "string"


def test_the_prompt_demands_the_new_fields():
    assert "defined_symbol" in FORMALIZER_SYSTEM
    assert "direction" in FORMALIZER_SYSTEM
    assert "concept" in FORMALIZER_SYSTEM
    assert "Major" in FORMALIZER_SYSTEM
    rules = [
        rule
        for message in FORMALIZER_FEWSHOT
        if message["role"] == "assistant"
        for rule in json.loads(message["content"])["rules"]
    ]
    assert all(binder["concept"] for rule in rules for binder in rule["binders"])
    assert all(
        binder["quantification"] for rule in rules for binder in rule["binders"]
    )
    definition = next(rule for rule in rules if rule["kind"] == "definition")
    assert definition["defined_symbol"]
    assert definition["formula"]["op"] == "iff"
