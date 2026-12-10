"""M2 编译器 / 审查器 / 指标测试 (Issue #3).

核心自检: 人工 gold IR 必须
  1) 编译成通过类型/来源校验的 typed AST;
  2) 投影出的关键槽与人工标注完全一致;
  3) 全部行为案例按 gold 期望执行。

这三项一旦有偏差, 说明编译器、求值器或标注三者之一有问题, 必须在跑
真实模型实验之前修好。
"""
from __future__ import annotations

import json

import pytest

from policy_comparison.compiler.compile import compile_draft
from policy_comparison.compiler.draft import (
    CompileDraft,
    ConceptAtom,
    extract_json_object,
)
from policy_comparison.compiler.evaluate import FactBase, norm_status
from policy_comparison.compiler.metrics import SLOT_NAMES, slots_of
from policy_comparison.compiler.pipeline import MODE_FREE, MODE_REGISTRY, compile_item
from policy_comparison.compiler.review import ReviewPatch, apply_patches
from policy_comparison.compiler.units import money_in_fen, normalize_unit
from policy_comparison.schemas import Item, Side, SourceSpan
from tests.fixtures.m2_gold import GOLD_REGISTRY
from tests.fixtures.m2_gold_ir import GOLD_IR, build_gold_draft
from tests.fixtures.m2_gold_items import GOLD_CASES, GOLD_ITEMS

ITEM_BY_ID = {i.id: i for i in GOLD_ITEMS}
FENCE = chr(96) * 3


def make_item(gold_id: str) -> Item:
    gold = ITEM_BY_ID[gold_id]
    text = gold.text
    return Item(
        id=gold_id,
        side=Side.EXTERNAL,
        doc_id="synthetic-gold",
        doc_version="v1",
        article_path=gold.article_path,
        text=text,
        source_span=SourceSpan(start=0, end=len(text), basis="codepoint"),
        content_hash="gold",
    )


def compile_gold(gold_id: str):
    item = make_item(gold_id)
    draft = build_gold_draft(gold_id)
    result = compile_draft(item, draft, GOLD_REGISTRY, strict_registry=True)
    return item, result


def item_slots(rules) -> dict[str, set[str]]:
    agg: dict[str, set[str]] = {name: set() for name in SLOT_NAMES}
    for rule in rules:
        for key, values in slots_of(rule).items():
            agg.setdefault(key, set()).update(values)
    return agg


def _literals(expr):
    out = []
    if expr.op == "literal":
        out.append(expr)
    for a in getattr(expr, "args", ()) or ():
        if hasattr(a, "op"):
            out.extend(_literals(a))
    return out


def _walk_exprs(expr):
    """递归遍历表达式树 (all_exprs 只给顶层节点)。"""
    out = [expr]
    for a in getattr(expr, "args", ()) or ():
        if hasattr(a, "op"):
            out.extend(_walk_exprs(a))
    return out


# ------------------------------------------------------------------ 数据完整性


def test_gold_set_shape():
    assert len(GOLD_ITEMS) >= 60
    assert len({i.id for i in GOLD_ITEMS}) == len(GOLD_ITEMS)
    assert len(GOLD_CASES) >= 100
    assert set(GOLD_IR) == {i.id for i in GOLD_ITEMS}
    families = {i.family for i in GOLD_ITEMS}
    assert len(families) >= 5
    phenomena = {p for i in GOLD_ITEMS for p in i.phenomena}
    for required in (
        "阈值",
        "禁止",
        "only-if",
        "OR",
        "AND",
        "时间",
        "引用",
        "开放纹理",
        "多义务",
        "否定",
        "承接载体",
    ):
        assert required in phenomena, required


def test_gold_concepts_resolve():
    concept_ids = {c.id for c in GOLD_REGISTRY.concepts}
    for gold_id in GOLD_IR:
        for spec in GOLD_IR[gold_id]:
            for b in spec["binders"]:
                assert b["concept"] in concept_ids, (gold_id, b)
            if spec["carrier"]:
                assert spec["carrier"] in concept_ids


# ------------------------------------------------------------------ 编译


def test_gold_ir_compiles_and_validates():
    failures = []
    for gold_id in GOLD_IR:
        item, result = compile_gold(gold_id)
        if not ITEM_BY_ID[gold_id].expect_compilable:
            continue
        if not result.rules:
            failures.append((gold_id, "没有通过校验的规则", result.unresolved))
        for rule in result.rules:
            if not rule.evidence:
                failures.append((gold_id, "缺少条款级证据", rule.rule_id))
    assert not failures, failures


def test_unsupported_unit_is_rejected_with_unresolved():
    item, result = compile_gold("M2G48")
    assert not result.rules
    assert result.rejected
    reasons = " ".join(u.reason + (u.detail or "") for u in result.unresolved)
    assert "单位" in reasons


def test_all_gold_rules_carry_evidence_anchor():
    for gold_id in GOLD_IR:
        item, result = compile_gold(gold_id)
        for rule in result.rules:
            for expr in rule.all_exprs():
                assert expr.has_evidence, (gold_id, rule.rule_id)
                for ev in expr.evidence:
                    assert ev.span is not None, (gold_id, rule.rule_id)


def test_gold_slots_match_projection():
    mismatches = []
    for gold in GOLD_ITEMS:
        if not gold.expect_compilable:
            continue
        item, result = compile_gold(gold.id)
        agg = item_slots(result.rules)
        for name in SLOT_NAMES:
            want = set(gold.slots.get(name, set()))
            got = agg.get(name, set())
            if want != got:
                mismatches.append((gold.id, name, sorted(want), sorted(got)))
    assert not mismatches, mismatches


# ------------------------------------------------------------------ 行为案例


def test_gold_behavior_cases_execute_as_expected():
    failures = []
    for case in GOLD_CASES:
        gold = ITEM_BY_ID[case.id.split("-c")[0]]
        if not gold.expect_compilable:
            continue
        item, result = compile_gold(gold.id)
        facts = FactBase.build(case.facts, case.binders)
        matched = False
        detail = ""
        for rule in result.rules:
            status = norm_status(rule, facts)
            if case.expected == "violation" and status.violated is True:
                matched = True
            elif case.expected == "satisfaction" and status.satisfied is True:
                matched = True
            elif case.expected == "inactive" and status.active is False:
                matched = True
            detail += rule.rule_id + ":" + str(status.as_dict()) + ";"
        if not matched:
            failures.append((case.id, case.expected, case.description, detail))
    assert not failures, failures


# ------------------------------------------------------------------ 单位


def test_unit_normalization():
    assert money_in_fen(200, "万元") == 200000000
    assert money_in_fen(50, "万元") == 50000000
    assert money_in_fen(10, "万元") == 10000000
    assert normalize_unit("日")[0] == "day"
    assert normalize_unit("小时")[0] is None
    assert normalize_unit("count")[0] == "count"


# ------------------------------------------------------------------ 流水线


def test_compile_item_registry_mode_binds_symbols():
    item = make_item("M2G01")
    draft = CompileDraft(
        norms=(
            {
                "draft_id": "n1",
                "modality": "obligation",
                "evidence": "采购金额超过200万元的采购项目",
                "binders": [
                    {"name": "p", "concept": "C_PURCHASE", "evidence": "采购项目"}
                ],
                "condition": {
                    "kind": "compare",
                    "op": "gt",
                    "evidence": "超过200万元",
                    "left": {
                        "kind": "concept",
                        "symbol": "AT_AMOUNT",
                        "evidence": "采购金额",
                        "args": [
                            {"kind": "binder", "name": "p", "evidence": "采购项目"}
                        ],
                    },
                    "right": {
                        "kind": "number",
                        "value": 200,
                        "unit": "万元",
                        "evidence": "200万元",
                    },
                },
                "consequent": {
                    "kind": "concept",
                    "symbol": "A_APPROVED_BY_GM",
                    "evidence": "报分管总经理批准",
                    "args": [
                        {"kind": "binder", "name": "p", "evidence": "采购项目"}
                    ],
                },
            },
        ),
    )
    result = compile_item(item, GOLD_REGISTRY, mode=MODE_REGISTRY, draft=draft)
    assert result.compile_result is not None
    assert len(result.compile_result.rules) == 1
    rule = result.compile_result.rules[0]
    assert rule.consequent.type.kind.value == "bool"
    assert rule.binders[0].concept_id == "C_PURCHASE"
    numbers = _literals(rule.condition)
    assert numbers and numbers[0].value == 200000000
    assert numbers[0].type.unit == "fen"


def test_compile_item_rejects_unknown_symbol():
    item = make_item("M2G01")
    draft = CompileDraft(
        norms=(
            {
                "draft_id": "n1",
                "modality": "obligation",
                "evidence": "采购金额超过200万元的采购项目",
                "consequent": {
                    "kind": "concept",
                    "symbol": "A_NOT_IN_REGISTRY",
                    "evidence": "报分管总经理批准",
                },
            },
        ),
    )
    result = compile_item(item, GOLD_REGISTRY, mode=MODE_REGISTRY, draft=draft)
    assert result.compile_result is not None
    assert not result.compile_result.rules
    assert result.compile_result.rejected
    reasons = " ".join(u.reason for u in result.compile_result.unresolved)
    assert "概念" in reasons


def test_missing_quote_becomes_unresolved():
    item = make_item("M2G01")
    draft = CompileDraft(
        norms=(
            {
                "draft_id": "n1",
                "modality": "obligation",
                "evidence": "这段引文根本不在原文里",
                "consequent": {"kind": "true", "evidence": "不存在的引文"},
            },
        ),
    )
    result = compile_item(item, GOLD_REGISTRY, mode=MODE_REGISTRY, draft=draft)
    assert result.compile_result is not None
    assert not result.compile_result.rules
    reasons = " ".join(u.reason + (u.detail or "") for u in result.compile_result.unresolved)
    assert "引文" in reasons


def test_free_mode_records_proposal():
    item = make_item("M2G01")
    draft = CompileDraft(
        norms=(
            {
                "draft_id": "n1",
                "modality": "obligation",
                "evidence": "采购金额超过200万元的采购项目",
                "consequent": {
                    "kind": "concept",
                    "symbol": "自造概念",
                    "evidence": "报分管总经理批准",
                },
            },
        ),
        new_concepts=(
            {
                "name": "自造概念",
                "kind": "action",
                "definition": "模型自造的概念",
                "evidence": "报分管总经理批准",
            },
        ),
    )
    result = compile_item(item, GOLD_REGISTRY, mode=MODE_FREE, draft=draft)
    assert result.compile_result is not None
    assert result.compile_result.proposals
    assert result.compile_result.proposals[0].name == "自造概念"
    assert result.compile_result.rules
    assert result.compile_result.rules[0].unresolved
    assert result.compile_result.rules[0].interpretation_status.value != "validated"


def test_extract_json_object_handles_fences():
    payload = {"norms": []}
    text = FENCE + "json" + chr(10) + json.dumps(payload, ensure_ascii=False) + chr(10) + FENCE
    assert extract_json_object(text) == payload
    assert extract_json_object(json.dumps(payload)) == payload
    with pytest.raises(ValueError):
        extract_json_object("not json at all")


# ------------------------------------------------------------------ 审查


def test_apply_patches_modifies_draft_and_reports_failures():
    draft = build_gold_draft("M2G01")
    patch = ReviewPatch(
        op="add_condition",
        draft_id="n1",
        condition=ConceptAtom(
            symbol="A_SINGLE_SOURCE",
            args=(),
            evidence="采购金额超过200万元的采购项目",
        ),
    )
    bad = ReviewPatch(op="set_modality", draft_id="nope")
    new_draft, applied, failed, rejected = apply_patches(draft, (patch, bad))
    assert len(applied) == 1
    assert len(failed) == 1
    assert not rejected
    assert new_draft.norms[0].condition.kind == "and"



# ------------------------------------------------------------------ 来源记账回归
#
# 回归背景 (M2-04 真实模型实验暴露): 模型输出的 binder 原子是**变量引用**,
# 本身没有对应的原文片段, 于是不带 evidence。早期实现把"未提供引文"记成
# "来源锚定失败", 导致整条规则被拒收, 真实实验指标全 0。
# 修复后必须区分两种失败:
#   * 引文非空但原文中找不到 -> 模型编造出处 -> 整条规则拒收 (忠实性硬门)
#   * 模型根本没给引文       -> 记 unresolved, 规则保留但降级为 candidate


def test_binder_atom_inherits_declaration_evidence():
    """binder 原子不带引文时, 来源锚点取自 binder 声明。"""
    item = make_item("M2G01")
    draft = CompileDraft(
        norms=(
            {
                "draft_id": "n1",
                "modality": "obligation",
                "evidence": "采购金额超过200万元的采购项目",
                "binders": [
                    {"name": "p", "concept": "C_PURCHASE", "evidence": "采购项目"}
                ],
                "condition": {
                    "kind": "compare",
                    "op": "gt",
                    "evidence": "超过200万元",
                    "left": {
                        "kind": "concept",
                        "symbol": "AT_AMOUNT",
                        "evidence": "采购金额",
                        "args": [{"kind": "binder", "name": "p"}],
                    },
                    "right": {
                        "kind": "number",
                        "value": 200,
                        "unit": "万元",
                        "evidence": "200万元",
                    },
                },
                "consequent": {
                    "kind": "concept",
                    "symbol": "A_APPROVED_BY_GM",
                    "evidence": "报分管总经理批准",
                    "args": [{"kind": "binder", "name": "p"}],
                },
            },
        ),
    )
    result = compile_item(item, GOLD_REGISTRY, mode=MODE_REGISTRY, draft=draft)
    assert result.compile_result is not None
    assert len(result.compile_result.rules) == 1, result.compile_result.unresolved
    rule = result.compile_result.rules[0]
    assert not result.compile_result.rejected
    assert rule.interpretation_status.value == "validated"
    # binder 节点必须带回声明级锚点, 而不是空来源
    binder_nodes = _walk_exprs(rule.consequent)
    binder_nodes = [e for e in binder_nodes if e.op == "var"]
    assert binder_nodes
    for node in binder_nodes:
        assert node.has_evidence
        for ev in node.evidence:
            assert ev.span is not None


def test_fabricated_quote_still_rejects_whole_rule():
    """引文非空但原文里找不到 -> 整条规则拒收, 不得因上面的修复而放宽。"""
    item = make_item("M2G01")
    draft = CompileDraft(
        norms=(
            {
                "draft_id": "n1",
                "modality": "obligation",
                "evidence": "采购金额超过200万元的采购项目",
                "binders": [
                    {"name": "p", "concept": "C_PURCHASE", "evidence": "采购项目"}
                ],
                "consequent": {
                    "kind": "concept",
                    "symbol": "A_APPROVED_BY_GM",
                    "evidence": "报分管总经理和总会计师共同批准",
                    "args": [{"kind": "binder", "name": "p"}],
                },
            },
        ),
    )
    result = compile_item(item, GOLD_REGISTRY, mode=MODE_REGISTRY, draft=draft)
    assert result.compile_result is not None
    assert not result.compile_result.rules
    assert result.compile_result.rejected
    reasons = " ".join(u.reason for u in result.compile_result.unresolved)
    assert "来源锚定失败" in reasons


def test_missing_quote_keeps_rule_as_candidate_with_unresolved():
    """模型没给引文 -> 不拒收, 但必须记 unresolved 且状态降级为 candidate。"""
    item = make_item("M2G01")
    draft = CompileDraft(
        norms=(
            {
                "draft_id": "n1",
                "modality": "obligation",
                "evidence": "采购金额超过200万元的采购项目",
                "binders": [
                    {"name": "p", "concept": "C_PURCHASE", "evidence": "采购项目"}
                ],
                "consequent": {
                    "kind": "concept",
                    "symbol": "A_APPROVED_BY_GM",
                    "args": [{"kind": "binder", "name": "p"}],
                },
            },
        ),
    )
    result = compile_item(item, GOLD_REGISTRY, mode=MODE_REGISTRY, draft=draft)
    assert result.compile_result is not None
    assert len(result.compile_result.rules) == 1
    rule = result.compile_result.rules[0]
    assert rule.interpretation_status.value == "candidate"
    reasons = " ".join(u.reason for u in rule.unresolved)
    assert "缺少逐字引文" in reasons


def test_gateway_retries_connection_reset_with_the_same_verified_request(monkeypatch):
    import io
    import urllib.error

    from policy_comparison.compiler import backends

    attempts = []
    trust_store = backends.ssl_context()

    def open_request(request, *, timeout, context):
        attempts.append((request.data, timeout, context))
        if len(attempts) == 1:
            raise urllib.error.URLError(ConnectionResetError(54, "peer reset"))
        return io.BytesIO(b'{"choices":[]}')

    monkeypatch.setattr(backends.urllib.request, "urlopen", open_request)
    monkeypatch.setattr(backends, "ssl_context", lambda: trust_store)
    monkeypatch.setattr(backends.time, "sleep", lambda _: None)
    assert backends.post_gateway_json("https://example.invalid", {"model": "test"}, {}, 20, attempts=3)
    assert len(attempts) == 2
    assert attempts[0] == attempts[1]


def test_review_rejects_draft_and_keeps_original():
    from policy_comparison.compiler.backends import ScriptedBackend
    from policy_comparison.compiler.review import run_review

    item, result = compile_gold("M2G01")
    backend = ScriptedBackend(
        [
            json.dumps(
                {
                    "verdict": "reject",
                    "findings": [
                        {
                            "kind": "omission",
                            "draft_id": "n1",
                            "slot": "threshold",
                            "quote": "超过200万元",
                            "detail": "阈值条件缺失",
                            "severity": "critical",
                        }
                    ],
                    "cases": [],
                    "patches": [],
                    "notes": "缺少阈值",
                },
                ensure_ascii=False,
            )
        ]
    )
    outcome = run_review(item, result, backend)
    assert outcome.verdict == "reject"
    assert outcome.findings
    assert outcome.original_rules
    assert not outcome.revised_rules
