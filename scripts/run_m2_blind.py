#!/usr/bin/env python3
"""R2-04: E6/E7 在独立盲测集 (>=60 Item) 上的模型复验.

Issue #3 的 R2-04 要求 E6/E7 在**独立**的盲测集上实跑, 并保留原三组对照
(free / registry / registry+review) 与目标指标 (slot F1>=90%, 行为一致>=90%),
同时报告语义召回、自动覆盖、unknown、错拒/修复、token 与时延。

盲测集与旧冻结集完全分离 (文档 id / 概念族不同), 冻结指纹由
tests/fixtures/m2_blind_items.py::FINGERPRINT 给出; 指纹变化 = 换了测试集,
不得冒充同一集上的复验。产物必须带上指纹。

**分母纪律**: 失败、unknown、unsupported、基础设施故障全部留在分母内,
不得从分母中隐去; 基础设施失败 (模型调用/网络) 与"模型质量差"必须分开上报。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from policy_comparison.compiler.behavior_eval import (  # noqa: E402
    check_entailment,
    evaluate_case,
)
from policy_comparison.compiler.candidates import align_concepts  # noqa: E402
from policy_comparison.compiler.compile import compile_draft  # noqa: E402
from policy_comparison.compiler.error_taxonomy import (  # noqa: E402
    ERROR_CLASSES,
    classify_item,
    summarise,
)
from policy_comparison.compiler.metrics import SLOT_NAMES  # noqa: E402
from policy_comparison.compiler.pipeline import MODE_FREE, MODE_REGISTRY, compile_item  # noqa: E402
from policy_comparison.compiler.review import run_review  # noqa: E402
from policy_comparison.compiler.stages import compile_item_v2  # noqa: E402
from policy_comparison.context import ContextResolver  # noqa: E402
from tests.fixtures.m2_blind_items import (  # noqa: E402
    BLIND_CASES,
    BLIND_ITEMS,
    BLIND_REGISTRY,
    FINGERPRINT,
    blind_fingerprint,
    blind_item_to_item,
    gold_draft,
)

from run_m2_experiment import item_slots, remap_slots, score_cases  # noqa: E402

#: 原三组对照 (Issue #3 的 free / registry / registry+review) + 新架构 E6/E7
GROUPS = ("free", "registry", "registry+review", "E6", "E7")

#: 与旧集一致的三阶段臂: E6 只做三阶段编译, E7 额外跑诊断驱动修复循环
V2_GROUPS = {"E6", "E7"}

#: 基础设施故障的特征串: 这些不是"模型质量", 必须单独上报
INFRA_MARKERS = (
    "模型调用失败",
    "evaluation crashed",
    "urlopen error",
    "SSLError",
    "Name or service not known",
    "Temporary failure in name resolution",
)


def _cases_by_item() -> dict:
    """盲测集案例按条款归组.

    盲测集的案例是 dict, 旧集的案例是对象; 这里统一包成同形状的命名空间,
    这样 score_cases 的评价口径与旧集**完全一致** (可横向比较)。
    """
    out: dict = {}
    for case in BLIND_CASES:
        out.setdefault(case["id"].split("-c")[0], []).append(
            SimpleNamespace(
                id=case["id"],
                expected=case["expected"],
                facts=case["facts"],
                binders=case["binders"],
                kind=case.get("kind", ""),
            )
        )
    return out


def _gold_rules(item) -> tuple:
    """盲测集的人工 gold IR 编译结果 (确定性, 不涉及模型)。"""
    draft = gold_draft(item.id)
    result = compile_draft(
        blind_item_to_item(item), draft, BLIND_REGISTRY, strict_registry=True
    )
    return tuple(result.rules)


def _gold_concept_ids(item) -> set:
    """该条款 gold 真正需要的概念 id (用于候选召回率)。"""
    ids: set = set()
    for name in ("action", "scope_concept", "condition_concept", "proposition_concept"):
        ids |= set(item.slots.get(name, ()))
    return ids


def _is_infra(errors) -> bool:
    if not errors:
        return False
    return all(any(m in str(e) for m in INFRA_MARKERS) for e in errors)


def _candidate_recall(item, candidates) -> tuple:
    want = _gold_concept_ids(item)
    if not want:
        return 0, 0
    got = set(candidates or ())
    return len(want & got), len(want)


def _run_one(item, group, backend, review_backend, resolver, cases_by_item, max_rounds):
    """跑一条盲测条款, 返回原始预测与分项计数。"""
    started = time.perf_counter()
    ir_item = blind_item_to_item(item)
    contexts = resolver.contexts_for(ir_item)
    rules: list = []
    candidates: tuple = ()
    alias: dict = {}
    stage_errors: list = []
    binding_counts = {"bound": 0, "ambiguous": 0, "unbound": 0}
    rounds: list = []
    rejected_rules = 0
    prompt_tokens = 0
    completion_tokens = 0
    unresolved_count = 0
    frame_norms = 0
    frame_mentions = 0

    try:
        if group in V2_GROUPS:
            result = compile_item_v2(
                ir_item,
                BLIND_REGISTRY,
                backend,
                contexts=contexts,
                max_rounds=1 if group == "E6" else max_rounds,
            )
            rules = list(result.rules)
            rejected_rules = len(result.rejected)
            stage_errors = list(result.errors)
            unresolved_count = len(result.unresolved)
            rounds = list(result.rounds)
            prompt_tokens = result.prompt_tokens
            completion_tokens = result.completion_tokens
            frame_norms = len(result.frame.norms) if result.frame else 0
            frame_mentions = len(result.frame.mentions) if result.frame else 0
            for binding in result.bindings:
                binding_counts[binding.status] = binding_counts.get(binding.status, 0) + 1
            # 候选召回用 Stage 2 的绑定结果 (mention 级检索)
            candidates = tuple(b.symbol_id for b in result.bindings if b.symbol_id)
        else:
            mode = MODE_FREE if group == "free" else MODE_REGISTRY
            pipeline = compile_item(
                ir_item,
                BLIND_REGISTRY,
                contexts=contexts,
                backend=backend,
                mode=mode,
            )
            result = pipeline.compile_result
            rules = list(result.rules) if result else []
            stage_errors = list(pipeline.errors)
            candidates = tuple(pipeline.candidates)
            usage = pipeline.usage
            prompt_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
            completion_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
            unresolved_count = len(result.unresolved) if result else 0
            if group == "registry+review" and result is not None:
                outcome = run_review(ir_item, result, review_backend)
                if outcome.usage is not None:
                    prompt_tokens += getattr(outcome.usage, "prompt_tokens", 0)
                    completion_tokens += getattr(outcome.usage, "completion_tokens", 0)
                rules = list(outcome.revised_rules)
                rejected_rules = len(result.rules) - len(rules)
            # 词表对齐: free 组自造的概念先按词面对齐到共享词表 (确定性)
            surfaces: dict = {}
            kinds: dict = {}
            if result is not None:
                for rec in result.proposals:
                    surfaces[rec.proposal_id] = rec.name
                    kinds[rec.proposal_id] = rec.kind.value
            alias = align_concepts(surfaces, BLIND_REGISTRY, kinds=kinds)
            if result is not None:
                alias = {
                    rec.name: alias[rec.proposal_id]
                    for rec in result.proposals
                    if rec.proposal_id in alias
                }
    except Exception as exc:  # noqa: BLE001 - 单条失败必须留痕, 不得中断整轮
        stage_errors = [f"evaluation crashed: {type(exc).__name__}: {exc}"]
        rules = []

    agg = remap_slots(item_slots(rules), alias)
    matched = predicted = gold = 0
    omitted: list = []
    for name in SLOT_NAMES:
        want = set(item.slots.get(name, set()))
        got = set(agg.get(name, set()))
        if not want and not got:
            continue
        gold += len(want)
        predicted += len(got)
        matched += len(want & got)
        omitted.extend(f"{name}:{v}" for v in sorted(want - got))

    behavior = score_cases(
        cases_by_item.get(item.id, ()),
        rules,
        item.expect_compilable,
        alias or None,
    )
    entailment = check_entailment(
        _gold_rules(item),
        rules,
        symbol_alias=alias or None,
        snapshot=BLIND_REGISTRY,
    )
    findings = classify_item(
        item.id,
        {k: set(v) for k, v in item.slots.items()},
        rules,
        text=item.text,
        candidate_ids=list(candidates),
        registry_ids={c.id for c in BLIND_REGISTRY.concepts},
        expect_compilable=item.expect_compilable,
    )
    recall_num, recall_den = _candidate_recall(item, candidates)

    return {
        "item_id": item.id,
        "group": group,
        "family": item.family,
        "accepted_rules": len(rules),
        "rejected_rules": rejected_rules,
        "slot_matched": matched,
        "slot_predicted": predicted,
        "slot_gold": gold,
        "omitted_slots": omitted,
        "unresolved": unresolved_count,
        "unknown_item": (not rules) or unresolved_count > 0,
        "auto_covered": bool(rules) and unresolved_count == 0,
        "candidate_recall_num": recall_num,
        "candidate_recall_den": recall_den,
        "symbol_alias": alias,
        "entailment": entailment.to_dict(),
        "bindings": binding_counts,
        "frame_norms": frame_norms,
        "frame_mentions": frame_mentions,
        "rounds": rounds,
        "errors": [f.to_dict() for f in findings],
        "error_classes": summarise(findings),
        "stage_errors": stage_errors,
        "infra_error": _is_infra(stage_errors),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
        **behavior,
    }


def _summarise(rows: list) -> dict:
    matched = sum(r["slot_matched"] for r in rows)
    predicted = sum(r["slot_predicted"] for r in rows)
    gold = sum(r["slot_gold"] for r in rows)
    precision = matched / predicted if predicted else 0.0
    recall = matched / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    error_counts = {name: 0 for name in ERROR_CLASSES}
    for row in rows:
        for name, count in (row.get("error_classes") or {}).items():
            error_counts[name] = error_counts.get(name, 0) + count
    entail_rows = [r["entailment"] for r in rows]
    infra = sum(1 for r in rows if r["infra_error"])
    behavior_total = sum(r["behavior_total"] for r in rows)
    behavior_matched = sum(r["behavior_matched"] for r in rows)
    return {
        "items": len(rows),
        "slot_matched": matched,
        "slot_predicted": predicted,
        "slot_gold": gold,
        "slot_precision": round(precision, 4),
        "slot_recall": round(recall, 4),
        "slot_f1": round(f1, 4),
        "behavior_matched": behavior_matched,
        "behavior_total": behavior_total,
        "behavior_rate": (
            round(behavior_matched / behavior_total, 4) if behavior_total else 0.0
        ),
        "behavior_legacy_matched": sum(r.get("behavior_legacy_matched", 0) for r in rows),
        "behavior_atomic_matched": sum(r.get("behavior_atomic_matched", 0) for r in rows),
        "behavior_atomic_total": sum(r.get("behavior_atomic_total", 0) for r in rows),
        "behavior_joint_matched": sum(r.get("behavior_joint_matched", 0) for r in rows),
        "behavior_joint_total": sum(r.get("behavior_joint_total", 0) for r in rows),
        "entailment_equivalent": sum(1 for e in entail_rows if e.get("equivalent")),
        "entailment_items": len(entail_rows),
        "unknown_items": sum(1 for r in rows if r["unknown_item"]),
        "auto_covered_items": sum(1 for r in rows if r["auto_covered"]),
        "auto_coverage": (
            round(sum(1 for r in rows if r["auto_covered"]) / len(rows), 4) if rows else 0.0
        ),
        "candidate_recall_num": sum(r["candidate_recall_num"] for r in rows),
        "candidate_recall_den": sum(r["candidate_recall_den"] for r in rows),
        "candidate_recall": (
            round(
                sum(r["candidate_recall_num"] for r in rows)
                / sum(r["candidate_recall_den"] for r in rows),
                4,
            )
            if sum(r["candidate_recall_den"] for r in rows)
            else None
        ),
        "binding_bound": sum(r["bindings"].get("bound", 0) for r in rows),
        "binding_ambiguous": sum(r["bindings"].get("ambiguous", 0) for r in rows),
        "binding_unbound": sum(r["bindings"].get("unbound", 0) for r in rows),
        "repair_rounds": sum(len(r["rounds"]) for r in rows),
        "items_with_repair": sum(1 for r in rows if len(r["rounds"]) > 1),
        "error_class_counts": error_counts,
        "items_with_error": sum(1 for r in rows if any((r.get("error_classes") or {}).values())),
        "items_with_infra_error": infra,
        "status": "BLOCKED" if rows and infra == len(rows) else "PASS",
        "reason": (
            f"{infra}/{len(rows)} 个 item 因基础设施失败未产生编译结果; 本组没有质量结论"
            if rows and infra == len(rows)
            else ""
        ),
        "rules_accepted": sum(r["accepted_rules"] for r in rows),
        "rules_rejected": sum(r["rejected_rules"] for r in rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "completion_tokens": sum(r["completion_tokens"] for r in rows),
        "wall_seconds": round(sum(r["elapsed_ms"] for r in rows) / 1000.0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="pipechina-glm")
    parser.add_argument("--review-backend", default="pipechina-deepseek")
    parser.add_argument("--groups", default=",".join(GROUPS))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=1)
    # 默认并发降到 1: 本机内存紧张时, 多线程并发编译会在 OpenSSL 握手阶段
    # 触发 native 段错误 (E3 臂实测: 4 并发必崩, 1 并发正常)。
    # 并发上限本身也受网关 limitParallel=5 约束。
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--out", default="artifacts/local/m2/blind.json")
    parser.add_argument(
        "--cache-dir",
        default="artifacts/local/m2/llm_cache",
        help="模型响应磁盘缓存目录 (同一请求只打一次网关; 命中数会写入产物)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="禁用响应缓存 (强制每次都真调网关)",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="只跑盲测集 gold IR 的确定性自检 (不调用模型)",
    )
    args = parser.parse_args()

    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    if not groups or any(g not in GROUPS for g in groups):
        parser.error(f"--groups must contain only {', '.join(GROUPS)}")
    if args.concurrency < 1 or args.max_rounds < 1:
        parser.error("--concurrency and --max-rounds must be positive")

    items = BLIND_ITEMS[: args.limit] if args.limit else BLIND_ITEMS
    resolver = ContextResolver([blind_item_to_item(item) for item in BLIND_ITEMS])
    cases_by_item = _cases_by_item()

    payload: dict = {
        "version": "m2-blind-1.0.0",
        "data_source": "independent-blind-set",
        "synthetic": True,
        "blind_fingerprint": FINGERPRINT,
        "blind_fingerprint_recomputed": blind_fingerprint(),
        "items": len(items),
        "cases": sum(len(cases_by_item.get(i.id, ())) for i in items),
        "registry_concepts": len(BLIND_REGISTRY.concepts),
        "groups": {},
    }

    if args.baseline:
        # 自检口径与 tests/test_m2_blind_set.py 完全一致: 逐案例用
        # evaluate_case 判定 (而不是 score_cases) —— 预期不可编译的 open 类
        # 条款在 score_cases 下会记为 unknown, 那是正确处置而不是失败。
        gold_failures = []
        gold_behavior = [0, 0]
        for item in items:
            rules = _gold_rules(item)
            if not rules:
                gold_failures.append(item.id)
                continue
            for case in cases_by_item.get(item.id, ()):
                verdict = evaluate_case(
                    list(rules),
                    case_id=case.id,
                    item_id=item.id,
                    expected=case.expected,
                    facts=case.facts,
                    bindings=case.binders,
                )
                gold_behavior[1] += 1
                gold_behavior[0] += verdict.verdict == "match"
                if verdict.verdict != "match":
                    gold_failures.append(f"{item.id}:{case.id}:{verdict.verdict}")
        payload["baseline"] = {
            "gold_items": len(items),
            "gold_failures": gold_failures,
            "gold_compile_rate": (
                round((len(items) - len(gold_failures)) / len(items), 4) if items else 0.0
            ),
            "gold_behavior_matched": gold_behavior[0],
            "gold_behavior_total": gold_behavior[1],
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8"
        )
        print(json.dumps({k: v for k, v in payload.items() if k != "groups"}, ensure_ascii=False))
        return 0 if not gold_failures else 2

    from policy_comparison.compiler.backends import build_pipechina_backends

    backends = build_pipechina_backends()
    backend = backends.get(args.backend)
    review_backend = backends.get(args.review_backend)
    if backend is None or not backend.real:
        print(json.dumps({"error": "refusing to run a non-real backend", "requested": args.backend}))
        return 3
    if "registry+review" in groups and (
        review_backend is None
        or not review_backend.real
        or review_backend.model == backend.model
    ):
        print(json.dumps({"error": "independent real review backend unavailable"}))
        return 3
    if not args.no_cache:
        from policy_comparison.compiler.backends import CachedChatBackend

        backend = CachedChatBackend(backend, args.cache_dir)
        if review_backend is not None:
            review_backend = CachedChatBackend(review_backend, args.cache_dir)

    payload["backend"] = {"name": backend.name, "model": backend.model}
    payload["review_backend"] = (
        {"name": review_backend.name, "model": review_backend.model} if review_backend else None
    )
    payload["concurrency"] = args.concurrency

    for group in groups:
        rb = review_backend if group == "registry+review" else None
        started = time.perf_counter()
        rows: list = []
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = [
                pool.submit(
                    _run_one, item, group, backend, rb, resolver, cases_by_item, args.max_rounds
                )
                for item in items
            ]
            for fut in futures:
                rows.append(fut.result())
        summary = _summarise(rows)
        summary["wall_seconds"] = round(time.perf_counter() - started, 2)
        summary["per_item"] = rows
        payload["groups"][group] = summary
        print(
            group,
            json.dumps(
                {k: v for k, v in summary.items() if k not in ("per_item", "error_class_counts")},
                ensure_ascii=False,
            ),
            flush=True,
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8"
    )
    print(json.dumps({"written": str(args.out), "fingerprint": FINGERPRINT}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
