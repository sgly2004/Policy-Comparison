#!/usr/bin/env python3
"""M2 三组对照实验执行器 (Issue #3 / M2-04).

三组:
  free            -- 自由抽取: 不给候选概念, 模型自定概念名
  registry        -- 受约束: 先检索候选概念, 模型只能绑定候选 id
  registry+review -- 受约束 + 独立双向审查 + 结构化修订

每组都报告 (分子/分母):
  * 关键槽 P/R/F1 (gold 标注 vs typed AST 投影)
  * 行为一致率 (gold 行为案例实际执行)
  * 关键条件遗漏 / 幻觉符号 / unknown
  * token / 耗时

真实模型组要求 backend.real == True; 确定性桩只能用于 --baseline 的自检模式,
结果会明确标注 baseline, 不得当作真实模型结果。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy_comparison.context import ContextResolver  # noqa: E402
from policy_comparison.compiler.backends import build_pipechina_backends  # noqa: E402
from policy_comparison.compiler.candidates import align_concepts, tokenize  # noqa: E402
from policy_comparison.compiler.compile import compile_draft  # noqa: E402
from policy_comparison.compiler.behavior_eval import (  # noqa: E402
    check_entailment,
    evaluate_case,
)
from policy_comparison.compiler.evaluate import ground_case, norm_status  # noqa: E402
from policy_comparison.compiler.metrics import SLOT_NAMES, slots_of  # noqa: E402
from policy_comparison.compiler.pipeline import MODE_FREE, MODE_REGISTRY, compile_item  # noqa: E402
from policy_comparison.compiler.prompts import COMPILER_PROMPT_VERSION, REVIEWER_PROMPT_VERSION  # noqa: E402
from policy_comparison.compiler.review import run_review  # noqa: E402
from policy_comparison.schemas import Item, Side, SourceSpan  # noqa: E402
from tests.fixtures.m2_gold import GOLD_REGISTRY  # noqa: E402
from tests.fixtures.m2_gold_ir import build_gold_draft  # noqa: E402
from tests.fixtures.m2_gold_items import GOLD_CASES, GOLD_ITEMS  # noqa: E402

GROUPS = ("free", "registry", "registry+review")


def gold_item_to_item(gold) -> Item:
    text = gold.text
    return Item(
        id=gold.id,
        side=Side.EXTERNAL,
        doc_id="synthetic-gold",
        doc_version="v1",
        article_path=gold.article_path,
        text=text,
        source_span=SourceSpan(start=0, end=len(text), basis="codepoint"),
        content_hash="gold",
    )


#: 条款上下文解析器 (章节作用域 / 定义 / 跨制度引用), M1 与 M2 共用同一份
_CONTEXT_RESOLVER: ContextResolver | None = None


def context_resolver() -> ContextResolver:
    """按需构建条款上下文解析器 (gold 条款集合是固定的)。"""
    global _CONTEXT_RESOLVER
    if _CONTEXT_RESOLVER is None:
        _CONTEXT_RESOLVER = ContextResolver(
            [gold_item_to_item(gold) for gold in GOLD_ITEMS]
        )
    return _CONTEXT_RESOLVER


def item_slots(rules) -> dict[str, set[str]]:
    agg: dict[str, set[str]] = {name: set() for name in SLOT_NAMES}
    for rule in rules:
        for key, values in slots_of(rule).items():
            agg.setdefault(key, set()).update(values)
    return agg


#: 槽里取概念符号的槽位 (对齐后需要重映射)
SYMBOL_SLOTS = (
    "action",
    "scope_concept",
    "condition_concept",
    "proposition_concept",
    "binder_type",
    "carrier",
)


def remap_slots(slots: dict[str, set[str]], alias: dict[str, str]) -> dict[str, set[str]]:
    """把概念符号槽按词表对齐重映射 (自由抽取组的符号不在共享词表里)。"""
    if not alias:
        return slots
    out: dict[str, set[str]] = {}
    for name, values in slots.items():
        if name in SYMBOL_SLOTS:
            out[name] = {alias.get(v, v) for v in values}
        else:
            out[name] = set(values)
    return out


def classify_symbols(
    symbols: set[str],
    registry_ids: set[str],
    alias: dict[str, str],
    text_tokens: set[str],
) -> tuple[list[str], list[str]]:
    """区分"未入册符号"与"幻觉符号"。

    未入册：草稿用了共享词表里没有的概念符号 (自由抽取组的合法发现, 受约束组
            的违规尝试)。
    幻觉  ：既不在共享词表、也不能词面对齐到共享词表、且表面形式与原文无词面
            重合 —— 即凭空捏造。
    """
    unregistered: list[str] = []
    hallucinated: list[str] = []
    for symbol in sorted(symbols):
        if not symbol or symbol in registry_ids:
            continue
        unregistered.append(symbol)
        if symbol in alias:
            continue
        if tokenize(symbol) <= text_tokens:
            continue
        hallucinated.append(symbol)
    return unregistered, hallucinated


def draft_symbols(draft) -> set[str]:
    out: set[str] = set()

    def walk(node) -> None:
        if isinstance(node, dict):
            if node.get("kind") == "concept":
                out.add(str(node.get("symbol")))
            for v in node.values():
                walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)

    if draft is None:
        return out
    for norm in draft.norms:
        walk(norm.scope)
        walk(norm.condition)
        walk(norm.consequent)
        for exc in norm.exceptions:
            walk(exc.condition)
            walk(exc.authorization)
    return out


def evaluate_one(gold_item, group, backend, review_backend, cases_by_item, registry_ids) -> dict:
    """跑一条条款, 返回该条的原始预测与分项计数。

    单条失败不能中断整轮实验: 失败被记录为该条的错误, 分母仍然保留。
    """
    try:
        return _evaluate_one(
            gold_item, group, backend, review_backend, cases_by_item, registry_ids
        )
    except Exception as exc:  # noqa: BLE001 - 单条失败必须留痕而不是中断实验
        return {
            "item_id": gold_item.id,
            "accepted_rules": 0,
            "rejected_rules": 0,
            "slot_matched": 0,
            "slot_predicted": 0,
            "slot_gold": 0,
            "omitted_slots": [],
            "unregistered_symbols": [],
            "hallucinated_symbols": [],
            "symbol_alias": {},
            "unresolved": 0,
            "unknown_item": True,
            "behavior_matched": 0,
            "behavior_total": len(cases_by_item.get(gold_item.id, ())),
            "behavior_unknown": len(cases_by_item.get(gold_item.id, ())),
            "behavior_atomic_matched": 0,
            "behavior_atomic_total": 0,
            "behavior_joint_matched": 0,
            "behavior_joint_total": 0,
            "behavior_cases": [],
            "entailment": {"gold_to_generated": "unsupported", "generated_to_gold": "unsupported",
                           "equivalent": False, "reason": str(exc), "counterexample": {}},
            "context_hash": "",
            "context_lines": 0,
            "draft_rules": 0,
            "compile": {"errors": [f"evaluation crashed: {type(exc).__name__}: {exc}"]},
            "final_rules": [],
            "review": None,
            "errors": [f"evaluation crashed: {type(exc).__name__}: {exc}"],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "elapsed_ms": 0.0,
        }


def _evaluate_one(gold_item, group, backend, review_backend, cases_by_item, registry_ids) -> dict:
    """跑一条条款, 返回该条的原始预测与分项计数。"""
    item = gold_item_to_item(gold_item)
    mode = MODE_FREE if group == "free" else MODE_REGISTRY
    started = time.perf_counter()
    # 条款上下文必须真正进入编译提示词 (章节作用域 / 定义 / 跨制度引用)
    context_bundle = context_resolver().resolve(item)
    pipeline = compile_item(
        item,
        GOLD_REGISTRY,
        contexts=context_resolver().contexts_for(item),
        backend=backend,
        mode=mode,
    )
    result = pipeline.compile_result

    usage = pipeline.usage
    prompt_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
    completion_tokens = getattr(usage, "completion_tokens", 0) if usage else 0

    rules = list(result.rules) if result else []
    review_payload = None
    if group == "registry+review" and result is not None:
        outcome = run_review(item, result, review_backend)
        review_payload = outcome.to_dict()
        if outcome.usage is not None:
            prompt_tokens += getattr(outcome.usage, "prompt_tokens", 0)
            completion_tokens += getattr(outcome.usage, "completion_tokens", 0)
        rules = list(outcome.revised_rules)

    # 词表对齐: 自由抽取组的自造概念先按词面对齐到共享词表, 三组才能同口径比较
    proposal_surfaces: dict[str, str] = {}
    proposal_kinds: dict[str, str] = {}
    if result is not None:
        for rec in result.proposals:
            proposal_surfaces[rec.proposal_id] = rec.name
            proposal_kinds[rec.proposal_id] = rec.kind.value
    ast_alias = align_concepts(proposal_surfaces, GOLD_REGISTRY, kinds=proposal_kinds)
    draft_symbol_set = draft_symbols(result.draft if result else None)
    # 草稿里的符号就是提议概念的名字, 按名字把对齐结果映射回草稿符号
    draft_alias = {
        rec.name: ast_alias[rec.proposal_id]
        for rec in (result.proposals if result else ())
        if rec.proposal_id in ast_alias
    }
    text_tokens = tokenize(item.text)

    matched = predicted = gold = 0
    omitted: list[str] = []
    agg = remap_slots(item_slots(rules), ast_alias)
    for name in SLOT_NAMES:
        want = set(gold_item.slots.get(name, set()))
        got = agg.get(name, set())
        if not want and not got:
            continue
        gold += len(want)
        predicted += len(got)
        matched += len(want & got)
        omitted.extend(f"{name}:{v}" for v in sorted(want - got))

    unregistered, hallucinated = classify_symbols(
        draft_symbol_set, registry_ids, draft_alias, text_tokens
    )

    behavior = score_cases(
        cases_by_item.get(gold_item.id, ()), rules, gold_item.expect_compilable, ast_alias
    )
    # 双向蕴含: gold IR 与生成 IR 是否互相蕴含 (等价)
    entailment = check_entailment(
        gold_ir_rules(gold_item),
        rules,
        symbol_alias=ast_alias,
        snapshot=GOLD_REGISTRY,
    )
    draft_count = len(result.draft.norms) if result and result.draft else 0

    return {
        "item_id": gold_item.id,
        "accepted_rules": len(rules),
        "rejected_rules": draft_count - len(rules),
        "slot_matched": matched,
        "slot_predicted": predicted,
        "slot_gold": gold,
        "omitted_slots": omitted,
        "unregistered_symbols": unregistered,
        "hallucinated_symbols": hallucinated,
        "symbol_alias": ast_alias,
        "unresolved": len(result.unresolved) if result else 0,
        "unknown_item": not rules or bool(result and result.unresolved),
        "entailment": entailment.to_dict(),
        "context_hash": context_bundle.hash,
        "context_lines": len(context_bundle.as_lines()),
        **behavior,
        "draft_rules": draft_count,
        "compile": {**pipeline.to_dict(), "raw_output": pipeline.raw_output},
        "final_rules": [rule.model_dump(mode="json") for rule in rules],
        "review": review_payload,
        "errors": list(pipeline.errors),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "elapsed_ms": (time.perf_counter() - started) * 1000.0,
    }


def score_cases(cases, rules, expect_compilable, symbol_alias=None) -> dict:
    """三级行为评价: 原子规范级 + 联合约束级。

    旧实现是"任一条生成规范符合预期就算整条条款正确", 会把部分正确的
    编译结果判成完全正确; 现在整条条款必须由全部生成规范共同支撑。
    """
    matched = unknown = 0
    atomic_matched = atomic_total = 0
    joint_matched = joint_total = 0
    legacy_matched = 0
    outcomes = []
    expectations = {
        "violation": ("violated", True),
        "satisfaction": ("satisfied", True),
        "inactive": ("active", False),
    }
    for case in cases:
        if not expect_compilable:
            outcomes.append({
                "case_id": case.id,
                "outcome": "unknown",
                "reason": "该条款预期不可编译",
            })
            unknown += 1
            continue
        # 旧口径同时报告 (任一条生成规范符合即算整条通过), 便于与上一轮比较
        attribute, expected_value = expectations[case.expected]
        legacy_values = [
            getattr(norm_status(rule, ground_case(rule, case.facts, case.binders, symbol_alias)), attribute)
            for rule in rules
        ]
        legacy_outcome = "match" if expected_value in legacy_values else (
            "mismatch" if legacy_values and all(v is not None for v in legacy_values) else "unknown"
        )
        legacy_matched += legacy_outcome == "match"
        verdict = evaluate_case(
            rules,
            case_id=case.id,
            item_id=case.id.split("-c")[0],
            expected=case.expected,
            facts=case.facts,
            bindings=case.binders,
            symbol_alias=symbol_alias,
        )
        row = {
            "case_id": case.id,
            "outcome": verdict.verdict,
            "legacy_outcome": legacy_outcome,
        }
        row.update(verdict.to_dict())
        outcomes.append(row)
        matched += verdict.verdict == "match"
        unknown += verdict.verdict == "unknown"
        for atomic in verdict.atomic:
            atomic_total += 1
            atomic_matched += atomic.relation == "match"
        if verdict.joint is not None:
            joint_total += 1
            joint_matched += verdict.joint.actual == case.expected
    return {
        "behavior_matched": matched,
        "behavior_total": len(cases),
        "behavior_unknown": unknown,
        "behavior_legacy_matched": legacy_matched,
        "behavior_atomic_matched": atomic_matched,
        "behavior_atomic_total": atomic_total,
        "behavior_joint_matched": joint_matched,
        "behavior_joint_total": joint_total,
        "behavior_cases": outcomes,
    }


#: gold IR 的编译结果按条款缓存 (确定性, 不涉及模型)
_GOLD_IR_CACHE: dict[str, object] = {}


def gold_ir_rules(gold_item):
    """把人工 gold IR 编译成 typed AST, 供双向蕴含验证使用。"""
    cached = _GOLD_IR_CACHE.get(gold_item.id)
    if cached is None:
        item = gold_item_to_item(gold_item)
        cached = compile_draft(
            item, build_gold_draft(gold_item.id), GOLD_REGISTRY, strict_registry=True
        ).rules
        _GOLD_IR_CACHE[gold_item.id] = cached
    return cached


def evaluate_group(group, backend, review_backend, limit, concurrency) -> dict:
    registry_ids = {c.id for c in GOLD_REGISTRY.concepts}
    items = GOLD_ITEMS[:limit] if limit else GOLD_ITEMS
    cases_by_item: dict[str, list] = {}
    for case in GOLD_CASES:
        cases_by_item.setdefault(case.id.split("-c")[0], []).append(case)

    per_item: list[dict] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(evaluate_one, gi, group, backend, review_backend, cases_by_item, registry_ids)
            for gi in items
        ]
        for fut in futures:
            per_item.append(fut.result())

    matched = sum(r.get("slot_matched", 0) for r in per_item)
    predicted = sum(r.get("slot_predicted", 0) for r in per_item)
    gold = sum(r.get("slot_gold", 0) for r in per_item)
    behavior_total = sum(r.get("behavior_total", 0) for r in per_item)
    behavior_matched = sum(r.get("behavior_matched", 0) for r in per_item)
    rules_total = sum(r.get("draft_rules", 0) for r in per_item)
    rules_accepted = sum(r.get("accepted_rules", 0) for r in per_item)
    rules_rejected = sum(r.get("rejected_rules", 0) for r in per_item)
    hallucination_total = sum(len(r.get("hallucinated_symbols", [])) for r in per_item)
    items_with_hallucination = sum(1 for r in per_item if r.get("hallucinated_symbols"))
    unregistered_total = sum(len(r.get("unregistered_symbols", [])) for r in per_item)
    aligned_total = sum(len(r.get("symbol_alias", {})) for r in per_item)
    items_with_omission = sum(1 for r in per_item if r.get("omitted_slots"))
    unknown_items = sum(r["unknown_item"] for r in per_item)
    compile_errors = sum(bool(r["errors"]) for r in per_item)
    prompt_tokens = sum(r.get("prompt_tokens", 0) for r in per_item)
    completion_tokens = sum(r.get("completion_tokens", 0) for r in per_item)
    elapsed_ms = sum(r.get("elapsed_ms", 0.0) for r in per_item)
    legacy_matched = sum(r.get("behavior_legacy_matched", 0) for r in per_item)
    atomic_matched = sum(r.get("behavior_atomic_matched", 0) for r in per_item)
    atomic_total = sum(r.get("behavior_atomic_total", 0) for r in per_item)
    joint_matched = sum(r.get("behavior_joint_matched", 0) for r in per_item)
    joint_total = sum(r.get("behavior_joint_total", 0) for r in per_item)
    entail_rows = [r.get("entailment") or {} for r in per_item]
    entail_equivalent = sum(1 for e in entail_rows if e.get("equivalent"))
    entail_gold_to_generated_ok = sum(
        1 for e in entail_rows if e.get("gold_to_generated") == "entailed"
    )
    entail_generated_to_gold_ok = sum(
        1 for e in entail_rows if e.get("generated_to_gold") == "entailed"
    )

    precision = matched / predicted if predicted else 0.0
    recall = matched / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "group": group,
        "items": len(items),
        "slot_matched": matched,
        "slot_predicted": predicted,
        "slot_gold": gold,
        "slot_precision": round(precision, 4),
        "slot_recall": round(recall, 4),
        "slot_f1": round(f1, 4),
        "behavior_matched": behavior_matched,
        "behavior_total": behavior_total,
        "behavior_unknown": sum(r["behavior_unknown"] for r in per_item),
        "behavior_rate": round(behavior_matched / behavior_total, 4) if behavior_total else 0.0,
        "behavior_legacy_matched": legacy_matched,
        "behavior_legacy_rate": (
            round(legacy_matched / behavior_total, 4) if behavior_total else 0.0
        ),
        "behavior_atomic_matched": atomic_matched,
        "behavior_atomic_total": atomic_total,
        "behavior_atomic_rate": (
            round(atomic_matched / atomic_total, 4) if atomic_total else 0.0
        ),
        "behavior_joint_matched": joint_matched,
        "behavior_joint_total": joint_total,
        "behavior_joint_rate": (
            round(joint_matched / joint_total, 4) if joint_total else 0.0
        ),
        "entailment_items": len(entail_rows),
        "entailment_equivalent": entail_equivalent,
        "entailment_equivalent_rate": (
            round(entail_equivalent / len(entail_rows), 4) if entail_rows else 0.0
        ),
        "entailment_gold_to_generated": entail_gold_to_generated_ok,
        "entailment_generated_to_gold": entail_generated_to_gold_ok,
        "rules_total": rules_total,
        "rules_accepted": rules_accepted,
        "rules_rejected": rules_rejected,
        "compilable_items": sum(r["accepted_rules"] > 0 for r in per_item),
        "compilable_coverage": sum(r["accepted_rules"] > 0 for r in per_item) / len(items),
        "acceptance_rate": round(rules_accepted / rules_total, 4) if rules_total else 0.0,
        "rules_with_unresolved": sum(
            1 for r in per_item for _ in range(r.get("unresolved", 0))
        ),
        "hallucination_symbols": hallucination_total,
        "items_with_hallucination": items_with_hallucination,
        "unregistered_symbols": unregistered_total,
        "aligned_symbols": aligned_total,
        "items_with_omission": items_with_omission,
        "items_with_unresolved": unknown_items,
        "compile_errors": compile_errors,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "elapsed_ms": round(elapsed_ms, 2),
        "per_item": per_item,
    }


def run_baseline(limit) -> dict:
    """人工 gold IR 自检基线: 不用模型, 只验证度量管线与 gold 一致性。"""
    items = GOLD_ITEMS[:limit] if limit else GOLD_ITEMS
    matched = predicted = gold = 0
    behavior_total = behavior_matched = behavior_unknown = 0
    legacy_matched = 0
    atomic_matched = atomic_total = joint_matched = joint_total = 0
    rules_total = rules_accepted = 0
    rejected = 0
    cases_by_item: dict[str, list] = {}
    for case in GOLD_CASES:
        cases_by_item.setdefault(case.id.split("-c")[0], []).append(case)
    gaps = []
    for gold_item in items:
        item = gold_item_to_item(gold_item)
        result = compile_draft(item, build_gold_draft(gold_item.id), GOLD_REGISTRY, strict_registry=True)
        rules_total += len(result.draft.norms)
        rules_accepted += len(result.rules)
        rejected += len(result.rejected)
        agg = item_slots(result.rules)
        omitted = []
        for name in SLOT_NAMES:
            want = set(gold_item.slots.get(name, set()))
            got = agg.get(name, set())
            if not want and not got:
                continue
            gold += len(want)
            predicted += len(got)
            matched += len(want & got)
            omitted.extend(f"{name}:{value}" for value in sorted(want - got))
        behavior = score_cases(cases_by_item.get(gold_item.id, ()), result.rules, gold_item.expect_compilable)
        behavior_total += behavior["behavior_total"]
        behavior_matched += behavior["behavior_matched"]
        behavior_unknown += behavior["behavior_unknown"]
        legacy_matched += behavior["behavior_legacy_matched"]
        atomic_matched += behavior["behavior_atomic_matched"]
        atomic_total += behavior["behavior_atomic_total"]
        joint_matched += behavior["behavior_joint_matched"]
        joint_total += behavior["behavior_joint_total"]
        unmatched = [row for row in behavior["behavior_cases"] if row["outcome"] != "match"]
        if omitted or unmatched or result.rejected:
            gaps.append({
                "item_id": gold_item.id,
                "omitted_slots": omitted,
                "behavior_cases": unmatched,
                "rejected_rules": len(result.rejected),
            })
    precision = matched / predicted if predicted else 0.0
    recall = matched / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "mode": "baseline-gold-ir",
        "note": "人工 gold IR 自检基线, 不是模型结果",
        "items": len(items),
        "slot_matched": matched,
        "slot_predicted": predicted,
        "slot_gold": gold,
        "slot_precision": round(precision, 4),
        "slot_recall": round(recall, 4),
        "slot_f1": round(f1, 4),
        "behavior_matched": behavior_matched,
        "behavior_total": behavior_total,
        "behavior_unknown": behavior_unknown,
        "behavior_rate": round(behavior_matched / behavior_total, 4) if behavior_total else 0.0,
        "behavior_legacy_matched": legacy_matched,
        "behavior_legacy_rate": (
            round(legacy_matched / behavior_total, 4) if behavior_total else 0.0
        ),
        "behavior_atomic_matched": atomic_matched,
        "behavior_atomic_total": atomic_total,
        "behavior_atomic_rate": (
            round(atomic_matched / atomic_total, 4) if atomic_total else 0.0
        ),
        "behavior_joint_matched": joint_matched,
        "behavior_joint_total": joint_total,
        "behavior_joint_rate": (
            round(joint_matched / joint_total, 4) if joint_total else 0.0
        ),
        "rules_total": rules_total,
        "rules_accepted": rules_accepted,
        "rules_rejected": rejected,
        "gaps": gaps,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="M2 三组对照实验")
    parser.add_argument("--backend", default="pipechina-glm")
    parser.add_argument("--review-backend", default="pipechina-deepseek")
    parser.add_argument("--groups", default="free,registry,registry+review")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=1)
    # 默认并发降到 1: 本机内存紧张时, 多线程并发编译会在 OpenSSL 握手阶段
    # 触发 native 段错误 (E3 臂实测: 4 并发必崩, 1 并发正常)。
    parser.add_argument("--baseline", action="store_true", help="只跑人工 gold IR 基线")
    parser.add_argument("--out", default="artifacts/local/m2/experiment.json")
    args = parser.parse_args()

    groups = [group.strip() for group in args.groups.split(",") if group.strip()]
    if not groups or any(group not in GROUPS for group in groups):
        parser.error(f"--groups must contain only {', '.join(GROUPS)}")
    if args.concurrency < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--concurrency and --limit must be positive")
    payload: dict = {
        "version": "m2-experiment-1.3.0",
        "prompt_versions": {"compile": COMPILER_PROMPT_VERSION, "review": REVIEWER_PROMPT_VERSION},
    }

    if args.baseline:
        payload["baseline"] = run_baseline(args.limit)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8"
        )
        return 0

    backends = build_pipechina_backends()
    backend = backends.get(args.backend)
    review_backend = backends.get(args.review_backend)
    if backend is None:
        print(
            json.dumps(
                {
                    "error": "backend unavailable",
                    "requested": args.backend,
                    "available": sorted(backends),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 3
    if not backend.real:
        print(json.dumps({"error": "refusing to run a non-real backend"}, ensure_ascii=False))
        return 3
    if "registry+review" in groups and (
        review_backend is None or not review_backend.real or review_backend.model == backend.model
    ):
        print(json.dumps({"error": "independent real review backend unavailable", "requested": args.review_backend}))
        return 3

    payload["backends"] = {
        "compile": {"name": backend.name, "model": backend.model},
        "review": (
            {"name": review_backend.name, "model": review_backend.model}
            if review_backend
            else None
        ),
        "concurrency": args.concurrency,
    }
    results = {}
    for group in groups:
        rb = review_backend if group == "registry+review" else None
        started = time.perf_counter()
        results[group] = evaluate_group(group, backend, rb, args.limit, args.concurrency)
        results[group]["wall_seconds"] = round(time.perf_counter() - started, 2)
    payload["groups"] = results

    print(
        json.dumps(
            {
                k: {kk: vv for kk, vv in v.items() if kk != "per_item"}
                for k, v in results.items()
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8"
    )
    return 3 if any(
        any(error.startswith("模型调用失败:") for error in row["errors"])
        or any(error.startswith("审查调用失败:") for error in (row["review"] or {}).get("errors", ()))
        for group in results.values() for row in group["per_item"]
    ) else 0


if __name__ == "__main__":
    sys.exit(main())
