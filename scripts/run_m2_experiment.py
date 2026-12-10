#!/usr/bin/env python3
"""M2 三组对照实验执行器 (Issue #3 / M2-04).

三组:
  free          -- 自由抽取: 不给候选概念, 模型自定概念名
  registry      -- 受约束: 先检索候选概念, 模型只能绑定候选 id
  registry+review -- 受约束 + 独立双向审查 + 结构化修订

每组都报告 (分子/分母):
  * 关键槽 P/R/F1 (gold 标注 vs typed AST 投影)
  * 行为一致率 (gold 行为案例实际执行)
  * 关键条件遗漏 / 幻觉符号 / unknown
  * token / 耗时

真实模型组要求 backend.real == True; 确定性桩只能用于 --baseline gold 的
自检模式, 结果会明确标注 baseline, 不得当作真实模型结果。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy_comparison.compiler.backends import build_pipechina_backends  # noqa: E402
from policy_comparison.compiler.compile import compile_draft  # noqa: E402
from policy_comparison.compiler.draft import ConceptAtom  # noqa: E402
from policy_comparison.compiler.evaluate import FactBase, norm_status  # noqa: E402
from policy_comparison.compiler.metrics import SLOT_NAMES, slots_of  # noqa: E402
from policy_comparison.compiler.pipeline import MODE_FREE, MODE_REGISTRY, compile_item  # noqa: E402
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


def item_slots(rules) -> dict[str, set[str]]:
    agg: dict[str, set[str]] = {name: set() for name in SLOT_NAMES}
    for rule in rules:
        for key, values in slots_of(rule).items():
            agg.setdefault(key, set()).update(values)
    return agg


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

    for norm in draft.norms:
        walk(norm.scope)
        walk(norm.condition)
        walk(norm.consequent)
        for exc in norm.exceptions:
            walk(exc.condition)
            walk(exc.authorization)
    return out


def evaluate_group(group: str, backend, review_backend, limit: int | None) -> dict:
    registry_ids = {c.id for c in GOLD_REGISTRY.concepts}
    items = GOLD_ITEMS[: limit] if limit else GOLD_ITEMS
    cases_by_item: dict[str, list] = {}
    for case in GOLD_CASES:
        cases_by_item.setdefault(case.id.split("-c")[0], []).append(case)

    matched = predicted = gold = 0
    behavior_total = behavior_matched = 0
    rules_total = rules_accepted = rules_unresolved = 0
    hallucination_total = 0
    items_with_hallucination = 0
    items_with_omission = 0
    unknown_items = 0
    compile_errors = 0
    prompt_tokens = completion_tokens = 0
    elapsed_ms = 0.0
    per_item: list[dict] = []

    for gold_item in items:
        item = gold_item_to_item(gold_item)
        mode = MODE_FREE if group == "free" else MODE_REGISTRY
        started = time.perf_counter()
        pipeline = compile_item(item, GOLD_REGISTRY, backend=backend, mode=mode)
        elapsed_ms += (time.perf_counter() - started) * 1000.0
        result = pipeline.compile_result
        if result is None:
            compile_errors += 1
            per_item.append({"item_id": gold_item.id, "error": list(pipeline.errors)})
            continue

        usage = pipeline.usage
        if usage is not None:
            prompt_tokens += getattr(usage, "prompt_tokens", 0)
            completion_tokens += getattr(usage, "completion_tokens", 0)

        rules = list(result.rules)
        review_payload = None
        if group == "registry+review" and review_backend is not None:
            outcome = run_review(item, result, review_backend)
            review_payload = outcome.to_dict()
            if outcome.revised_rules:
                rules = list(outcome.revised_rules)

        rules_total += len(result.draft.norms) if result.draft else 0
        rules_accepted += len(rules)
        rules_unresolved += sum(1 for r in rules if r.unresolved)
        if result.unresolved:
            unknown_items += 1

        # 关键槽
        agg = item_slots(rules)
        item_matched = item_predicted = item_gold = 0
        omitted: list[str] = []
        for name in SLOT_NAMES:
            want = set(gold_item.slots.get(name, set()))
            got = agg.get(name, set())
            if not want and not got:
                continue
            item_gold += len(want)
            item_predicted += len(got)
            item_matched += len(want & got)
            omitted.extend(f"{name}:{v}" for v in sorted(want - got))
        matched += item_matched
        predicted += item_predicted
        gold += item_gold
        if omitted:
            items_with_omission += 1

        # 幻觉符号: 草稿引用了概念库没有的符号
        registry_ids_local = registry_ids
        invented = {
            s
            for s in draft_symbols(result.draft)
            if s and s not in registry_ids_local
        }
        if invented:
            hallucination_total += len(invented)
            items_with_hallucination += 1

        # 行为案例
        item_behavior_total = 0
        item_behavior_matched = 0
        for case in cases_by_item.get(gold_item.id, []):
            if not gold_item.expect_compilable:
                continue
            item_behavior_total += 1
            behavior_total += 1
            facts = FactBase.build(case.facts, case.binders)
            hit = False
            for rule in rules:
                status = norm_status(rule, facts)
                if case.expected == "violation" and status.violated is True:
                    hit = True
                elif case.expected == "satisfaction" and status.satisfied is True:
                    hit = True
                elif case.expected == "inactive" and status.active is False:
                    hit = True
            if hit:
                item_behavior_matched += 1
                behavior_matched += 1

        per_item.append(
            {
                "item_id": gold_item.id,
                "accepted_rules": len(rules),
                "slot_matched": item_matched,
                "slot_predicted": item_predicted,
                "slot_gold": item_gold,
                "omitted_slots": omitted,
                "invented_symbols": sorted(invented),
                "unresolved": len(result.unresolved),
                "behavior_matched": item_behavior_matched,
                "behavior_total": item_behavior_total,
                "review": review_payload,
            }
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
        "behavior_rate": round(behavior_matched / behavior_total, 4) if behavior_total else 0.0,
        "rules_total": rules_total,
        "rules_accepted": rules_accepted,
        "rules_with_unresolved": rules_unresolved,
        "hallucination_symbols": hallucination_total,
        "items_with_hallucination": items_with_hallucination,
        "items_with_omission": items_with_omission,
        "items_with_unresolved": unknown_items,
        "compile_errors": compile_errors,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "elapsed_ms": round(elapsed_ms, 2),
        "per_item": per_item,
    }


def run_baseline(limit: int | None) -> dict:
    """人工 gold IR 自检基线: 不用模型, 只验证度量管线与 gold 一致性。"""
    items = GOLD_ITEMS[: limit] if limit else GOLD_ITEMS
    matched = predicted = gold = 0
    behavior_total = behavior_matched = 0
    rules_total = rules_accepted = 0
    rejected = 0
    for gold_item in items:
        item = gold_item_to_item(gold_item)
        result = compile_draft(item, build_gold_draft(gold_item.id), GOLD_REGISTRY, strict_registry=True)
        rules_total += len(result.draft.norms)
        rules_accepted += len(result.rules)
        rejected += len(result.rejected)
        agg = item_slots(result.rules)
        for name in SLOT_NAMES:
            want = set(gold_item.slots.get(name, set()))
            got = agg.get(name, set())
            if not want and not got:
                continue
            gold += len(want)
            predicted += len(got)
            matched += len(want & got)
    for case in GOLD_CASES:
        gold_item = next(i for i in items if i.id == case.id.split("-c")[0])
        if not gold_item.expect_compilable:
            continue
        item = gold_item_to_item(gold_item)
        result = compile_draft(item, build_gold_draft(gold_item.id), GOLD_REGISTRY, strict_registry=True)
        facts = FactBase.build(case.facts, case.binders)
        behavior_total += 1
        for rule in result.rules:
            status = norm_status(rule, facts)
            if case.expected == "violation" and status.violated is True:
                behavior_matched += 1
                break
            if case.expected == "satisfaction" and status.satisfied is True:
                behavior_matched += 1
                break
            if case.expected == "inactive" and status.active is False:
                behavior_matched += 1
                break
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
        "behavior_rate": round(behavior_matched / behavior_total, 4) if behavior_total else 0.0,
        "rules_total": rules_total,
        "rules_accepted": rules_accepted,
        "rules_rejected": rejected,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="M2 三组对照实验")
    parser.add_argument("--backend", default="pipechina-glm")
    parser.add_argument("--review-backend", default="pipechina-deepseek")
    parser.add_argument("--groups", default="free,registry,registry+review")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--baseline", action="store_true", help="只跑人工 gold IR 基线")
    parser.add_argument("--out", default="artifacts/local/m2/experiment.json")
    args = parser.parse_args()

    payload: dict = {"version": "m2-experiment-1.0.0"}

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
                    "hint": "网关不可达时先跑 --baseline gold 验证管线",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 3
    if not getattr(backend, "real", False):
        print(json.dumps({"error": "refusing to run a non-real backend"}, ensure_ascii=False))
        return 3

    payload["backends"] = {
        "compile": {"name": backend.name, "model": backend.model},
        "review": (
            {"name": review_backend.name, "model": review_backend.model}
            if review_backend
            else None
        ),
    }
    results = {}
    for group in [g.strip() for g in args.groups.split(",") if g.strip()]:
        if group not in GROUPS:
            continue
        rb = review_backend if group == "registry+review" else None
        results[group] = evaluate_group(group, backend, rb, args.limit)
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
