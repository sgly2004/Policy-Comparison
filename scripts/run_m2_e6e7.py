#!/usr/bin/env python3
"""E6/E7 三阶段编译实验 (Issue #3, R2-03 / R2-04).

E6: Stage1 语义框架 -> Stage2 逐概念绑定 -> Stage3 typed AST
E7: E6 + 诊断驱动修复循环 (扩召回 / 重绑 / 回原文重抽 / 局部 patch)

报告: 分阶段产物、binding trace、修复轮次与增益、逐例错误分类、
三级行为评价、Gold IR 双向蕴含、token 与时延。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from policy_comparison.compiler.behavior_eval import check_entailment  # noqa: E402
from policy_comparison.compiler.compile import compile_draft  # noqa: E402
from policy_comparison.compiler.error_taxonomy import (  # noqa: E402
    ERROR_CLASSES,
    classify_item,
    summarise,
)
from policy_comparison.compiler.stages import compile_item_v2  # noqa: E402
from tests.fixtures.m2_gold import GOLD_REGISTRY  # noqa: E402
from tests.fixtures.m2_gold_ir import build_gold_draft  # noqa: E402
from tests.fixtures.m2_gold_items import GOLD_CASES, GOLD_ITEMS  # noqa: E402

from run_m2_experiment import (  # noqa: E402
    context_resolver,
    gold_item_to_item,
    item_slots,
    score_cases,
)


def _cases_by_item() -> dict:
    out: dict = {}
    for case in GOLD_CASES:
        out.setdefault(case.id.split("-c")[0], []).append(case)
    return out


def run_item(gold_item, backend, cases, resolver, max_rounds: int) -> dict:
    item = gold_item_to_item(gold_item)
    started = time.perf_counter()
    try:
        result = compile_item_v2(
            item,
            GOLD_REGISTRY,
            backend,
            contexts=resolver.contexts_for(item),
            max_rounds=max_rounds,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "item_id": gold_item.id,
            "error": "crash: " + type(exc).__name__ + ": " + str(exc),
            "accepted_rules": 0,
            "behavior_total": len(cases),
            "behavior_matched": 0,
            "slot_matched": 0,
            "slot_predicted": 0,
            "slot_gold": 0,
            "errors": [],
            "error_classes": {},
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "elapsed_ms": 0.0,
        }

    rules = result.rules
    behavior = score_cases(cases, rules, gold_item.expect_compilable, symbol_alias=None)
    gold_result = compile_draft(
        item, build_gold_draft(gold_item.id), GOLD_REGISTRY, strict_registry=True
    )
    entailment = check_entailment(
        gold_result.rules, rules, symbol_alias=None, snapshot=GOLD_REGISTRY
    )

    agg = item_slots(rules)
    matched = predicted = gold = 0
    for name, values in agg.items():
        want = set(gold_item.slots.get(name, set()))
        got = set(values)
        if not want and not got:
            continue
        gold += len(want)
        predicted += len(got)
        matched += len(want & got)

    findings = classify_item(
        gold_item.id,
        {k: set(v) for k, v in gold_item.slots.items()},
        rules,
        text=item.text,
        candidate_ids=[b.symbol_id for b in result.bindings if b.symbol_id],
        registry_ids={c.id for c in GOLD_REGISTRY.concepts},
        rejected_rules=result.rejected,
        expect_compilable=gold_item.expect_compilable,
    )

    return {
        "item_id": gold_item.id,
        "accepted_rules": len(rules),
        "rejected_rules": len(result.rejected),
        "slot_matched": matched,
        "slot_predicted": predicted,
        "slot_gold": gold,
        "frame_norms": len(result.frame.norms) if result.frame else 0,
        "frame_mentions": len(result.frame.mentions) if result.frame else 0,
        "bindings_bound": sum(1 for b in result.bindings if b.status == "bound"),
        "bindings_ambiguous": sum(1 for b in result.bindings if b.status == "ambiguous"),
        "bindings_unbound": sum(1 for b in result.bindings if b.status == "unbound"),
        "rounds": result.rounds,
        "entailment": entailment.to_dict(),
        "errors": [f.to_dict() for f in findings],
        "error_classes": summarise(findings),
        "stage_errors": list(result.errors),
        "binding_trace": [b.to_dict() for b in result.bindings],
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "elapsed_ms": (time.perf_counter() - started) * 1000.0,
        **behavior,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="pipechina-glm")
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="并发度; 本机内存紧张时多线程并发编译会在 OpenSSL 握手阶段段错误",
    )
    parser.add_argument("--out", default="artifacts/local/m2/e6e7.json")
    args = parser.parse_args()

    from policy_comparison.compiler.backends import build_pipechina_backends

    backends = build_pipechina_backends()
    backend = backends.get(args.backend)
    if backend is None or not backend.real:
        print(json.dumps({"error": "backend unavailable or not real"}))
        return 3

    items = GOLD_ITEMS[: args.limit] if args.limit else GOLD_ITEMS
    cases_by_item = _cases_by_item()
    resolver = context_resolver()

    started = time.perf_counter()
    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, int(args.max_workers))) as pool:
        futures = [
            pool.submit(
                run_item, gold_item, backend, cases_by_item.get(gold_item.id, ()),
                resolver, args.max_rounds,
            )
            for gold_item in items
        ]
        for future in futures:
            rows.append(future.result())

    slot_matched = sum(r["slot_matched"] for r in rows)
    slot_predicted = sum(r["slot_predicted"] for r in rows)
    slot_gold = sum(r["slot_gold"] for r in rows)
    precision = slot_matched / slot_predicted if slot_predicted else 0.0
    recall = slot_matched / slot_gold if slot_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    error_counts = {name: 0 for name in ERROR_CLASSES}
    for row in rows:
        for name, count in (row.get("error_classes") or {}).items():
            error_counts[name] = error_counts.get(name, 0) + count

    behavior_total = sum(r["behavior_total"] for r in rows)
    behavior_matched = sum(r["behavior_matched"] for r in rows)
    legacy_matched = sum(r.get("behavior_legacy_matched", 0) for r in rows)
    entail_rows = [r["entailment"] for r in rows if r.get("entailment")]

    payload = {
        "version": "m2-e6e7-1.0.0",
        "arm": "E6+E7",
        "backend": {"name": backend.name, "model": backend.model},
        "max_rounds": args.max_rounds,
        "items": len(rows),
        "slot_matched": slot_matched,
        "slot_predicted": slot_predicted,
        "slot_gold": slot_gold,
        "slot_precision": round(precision, 4),
        "slot_recall": round(recall, 4),
        "slot_f1": round(f1, 4),
        "behavior_matched": behavior_matched,
        "behavior_total": behavior_total,
        "behavior_rate": round(behavior_matched / behavior_total, 4) if behavior_total else 0.0,
        "behavior_legacy_matched": legacy_matched,
        "behavior_legacy_rate": (
            round(legacy_matched / behavior_total, 4) if behavior_total else 0.0
        ),
        "entailment_equivalent": sum(1 for e in entail_rows if e["equivalent"]),
        "entailment_items": len(entail_rows),
        "error_class_counts": error_counts,
        "items_with_error": sum(
            1 for r in rows if any((r.get("error_classes") or {}).values())
        ),
        "items_with_stage_error": sum(1 for r in rows if r.get("stage_errors")),
        "binding_bound": sum(r.get("bindings_bound", 0) for r in rows),
        "binding_ambiguous": sum(r.get("bindings_ambiguous", 0) for r in rows),
        "binding_unbound": sum(r.get("bindings_unbound", 0) for r in rows),
        "repair_rounds": sum(len(r.get("rounds", [])) for r in rows),
        "items_with_repair": sum(1 for r in rows if len(r.get("rounds", [])) > 1),
        "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in rows),
        "completion_tokens": sum(r.get("completion_tokens", 0) for r in rows),
        "wall_seconds": round(time.perf_counter() - started, 2),
        "per_item": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in payload.items() if k != "per_item"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
