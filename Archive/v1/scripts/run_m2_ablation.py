#!/usr/bin/env python3
"""E1-E5 根因消融实验 (Issue #3, R2-02).

目的: 回答"自动形式化准确率低主要来自哪一环", 而不是再报一遍总准确率。

| ID  | 输入条件                                             | 排除/定位            |
|-----|----------------------------------------------------|---------------------|
| E1  | 当前 v1 词面召回 (整条条款 Top12)                  | 基线                |
| E2L | M1 混合召回 (逐概念检索) + 条款上下文, **hash 词法基线** | 候选检索影响 (词法基线对照) |
| E2  | 同 E2L, 但检索接入**真实语义 Embedding** (Qwen3-Embedding-4B + 交叉编码重排) | 候选检索影响 (真实语义) |
| E3  | 完整 gold registry (有限测试域, 预算/截断明确)      | 候选漏召与上下文长度 |
| E4  | 该 Item 的正确必需 concept IDs + 定义 + 签名        | 排除候选召回        |
| E5  | E4 + 人工语义分解 + mention->symbol/参数绑定        | 单独测逻辑编译      |

E3/E4/E5 是 **oracle 上界**, 不是可部署性能; 报告里必须标出来。

**hash 与真实语义必须分组**: E2L 是字符 n-gram 哈希词法基线, E2 才是真实语义
Embedding 实验。E2 的语义服务不可达时必须标 BLOCKED, 不得用 E2L 的结果冒充。
另外 E5/E6/E7/E4 的 E1 目录里 `E5` 需要人工 gold 分解, 不属于自动流程。

所有 arm 使用同一模型、同一提示词版本族、同一评测口径 (三级行为评价 +
逐例错误分类), 失败样例逐条留档。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from policy_comparison.compiler.behavior_eval import check_entailment  # noqa: E402
from policy_comparison.compiler.candidates import retrieve_candidates as lexical_candidates  # noqa: E402
from policy_comparison.compiler.compile import compile_draft  # noqa: E402
from policy_comparison.compiler.error_taxonomy import (  # noqa: E402
    ERROR_CLASSES,
    classify_item,
    summarise,
)
from policy_comparison.compiler.pipeline import MODE_REGISTRY, compile_item  # noqa: E402
from policy_comparison.compiler.prompts import (  # noqa: E402
    COMPILER_PROMPT_VERSION,
    COMPILER_PROMPT_VERSION_V2,
)
from policy_comparison.ontology.retrieval import retrieve_for_clause  # noqa: E402
from policy_comparison.schemas import Concept  # noqa: E402
from tests.fixtures.m2_gold import GOLD_REGISTRY  # noqa: E402
from tests.fixtures.m2_gold_ir import (  # noqa: E402
    build_gold_draft,
    gold_concept_ids,
    render_gold_decomposition,
)
from tests.fixtures.m2_gold_items import GOLD_CASES, GOLD_ITEMS  # noqa: E402

from run_m2_experiment import (  # noqa: E402
    context_resolver,
    gold_item_to_item,
    item_slots,
    score_cases,
)

ARMS = ("E1", "E2L", "E2", "E3", "E4", "E5")

#: oracle 上界 arm: 输入不是自动流程能拿到的
ORACLE_ARMS = ("E3", "E4", "E5")

#: 需要真实语义 Embedding 服务的 arm (Issue #3 的 E2 合同)
SEMANTIC_ARMS = ("E2",)


def _cases_by_item() -> dict[str, list]:
    out: dict[str, list] = {}
    for case in GOLD_CASES:
        out.setdefault(case.id.split("-c")[0], []).append(case)
    return out


def _concept_by_id() -> dict[str, Concept]:
    return {c.id: c for c in GOLD_REGISTRY.concepts}


def build_arm_input(arm: str, gold_item, item, resolver, semantic_encoder=None):
    """给出该 arm 的候选表、上下文与提示块。"""
    concepts = _concept_by_id()
    contexts = resolver.contexts_for(item)
    bindings: tuple[str, ...] = ()
    hints: tuple[str, ...] = ()
    prompt_version = COMPILER_PROMPT_VERSION_V2

    if arm == "E1":
        # 基线: v1 的整条条款词面召回, 不给上下文
        candidates = tuple(lexical_candidates(GOLD_REGISTRY, item.text, limit=12))
        contexts = []
        prompt_version = COMPILER_PROMPT_VERSION
    elif arm == "E2L":
        # hash 词法基线 + M1 混合召回 (只做逐概念检索, 不含真实语义向量)。
        # 与 E2 分组报告, 避免把 hash 结果当成语义实验结果。
        retrieval = retrieve_for_clause(GOLD_REGISTRY, item, limit=16)
        candidates = retrieval.candidates
        bindings = tuple(retrieval.binding_lines())
    elif arm == "E2":
        # Issue #3 的 E2 合同: 同 v1 编译器, 改**真实语义 embedding** +
        # M1 混合召回。语义服务不可达时该臂必须 BLOCKED, 不得退回 hash。
        retrieval = retrieve_for_clause(
            GOLD_REGISTRY, item, limit=16, semantic_encoder=semantic_encoder
        )
        candidates = retrieval.candidates
        bindings = tuple(retrieval.binding_lines())
    elif arm == "E3":
        candidates = tuple(GOLD_REGISTRY.concepts)
    elif arm == "E4":
        ids = gold_concept_ids(gold_item.id)
        candidates = tuple(concepts[cid] for cid in ids if cid in concepts)
    elif arm == "E5":
        ids = gold_concept_ids(gold_item.id)
        candidates = tuple(concepts[cid] for cid in ids if cid in concepts)
        hints = (render_gold_decomposition(gold_item.id, GOLD_REGISTRY),)
    else:
        raise ValueError(f"unknown arm {arm!r}")

    return {
        "candidates": candidates,
        "contexts": contexts,
        "bindings": bindings,
        "hints": hints,
        "prompt_version": prompt_version,
        "candidate_ids": tuple(c.id for c in candidates),
    }


def run_item(arm: str, gold_item, backend, cases, resolver, semantic_encoder=None) -> dict:
    """跑一条条款。失败被记录而不是中断整轮实验 (分母仍保留)。"""
    try:
        return _run_item(arm, gold_item, backend, cases, resolver, semantic_encoder)
    except Exception as exc:  # noqa: BLE001
        return {
            "arm": arm,
            "item_id": gold_item.id,
            "accepted_rules": 0,
            "rejected_rules": 0,
            "slot_matched": 0,
            "slot_predicted": 0,
            "slot_gold": 0,
            "candidate_count": 0,
            "context_lines": 0,
            "entailment": {"gold_to_generated": "unsupported", "generated_to_gold": "unsupported",
                           "equivalent": False, "reason": str(exc), "counterexample": {}},
            "errors": [{"item_id": gold_item.id, "error_class": "source_semantics_missing",
                        "detail": f"evaluation crashed: {type(exc).__name__}: {exc}",
                        "slot": "", "expected": "", "actual": ""}],
            "error_classes": {},
            "compile_errors": [f"evaluation crashed: {type(exc).__name__}: {exc}"],
            "prompt_version": "",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "elapsed_ms": 0.0,
            "behavior_matched": 0,
            "behavior_total": len(cases),
            "behavior_unknown": len(cases),
            "behavior_legacy_matched": 0,
            "behavior_atomic_matched": 0,
            "behavior_atomic_total": 0,
            "behavior_joint_matched": 0,
            "behavior_joint_total": 0,
            "behavior_cases": [],
        }


def _run_item(arm: str, gold_item, backend, cases, resolver, semantic_encoder=None) -> dict:
    item = gold_item_to_item(gold_item)
    spec = build_arm_input(arm, gold_item, item, resolver, semantic_encoder)
    started = time.perf_counter()

    if arm == "E1":
        # E1 用 v1 提示词 (无上下文、无逐概念绑定)
        pipeline = compile_item(
            item,
            GOLD_REGISTRY,
            contexts=(),
            backend=backend,
            mode=MODE_REGISTRY,
            prompt_version=COMPILER_PROMPT_VERSION,
            candidates_override=spec["candidates"],
        )
    else:
        pipeline = compile_item(
            item,
            GOLD_REGISTRY,
            contexts=spec["contexts"],
            backend=backend,
            mode=MODE_REGISTRY,
            prompt_version=spec["prompt_version"],
            candidates_override=spec["candidates"],
            hints=spec["hints"],
        )

    result = pipeline.compile_result
    rules = list(result.rules) if result else []
    rejected = list(result.rejected) if result else []
    usage = pipeline.usage

    behavior = score_cases(
        cases,
        rules,
        gold_item.expect_compilable,
        symbol_alias=None,
    )
    gold_result = compile_draft(
        item, build_gold_draft(gold_item.id), GOLD_REGISTRY, strict_registry=True
    )
    entailment = check_entailment(
        gold_result.rules,
        rules,
        symbol_alias=None,
        snapshot=GOLD_REGISTRY,
    )

    # 槽位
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
        candidate_ids=spec["candidate_ids"],
        registry_ids=set(_concept_by_id()),
        rejected_rules=rejected,
        expect_compilable=gold_item.expect_compilable,
    )

    return {
        "arm": arm,
        "item_id": gold_item.id,
        "accepted_rules": len(rules),
        "rejected_rules": len(rejected),
        "slot_matched": matched,
        "slot_predicted": predicted,
        "slot_gold": gold,
        "candidate_count": len(spec["candidates"]),
        "context_lines": len(spec["contexts"]),
        "entailment": entailment.to_dict(),
        "errors": [f.to_dict() for f in findings],
        "error_classes": summarise(findings),
        "compile_errors": list(pipeline.errors),
        "prompt_version": pipeline.prompt_version,
        "prompt_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
        "completion_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
        "elapsed_ms": (time.perf_counter() - started) * 1000.0,
        **behavior,
    }


def _is_infra_error(errors: Sequence[str]) -> bool:
    """True when every compile error is an infrastructure failure.

    网关断连/DNS 不可解析/模型调用失败都不是"模型质量"问题。若把它们算成
    slot_f1=0.0, 就会把一次基础设施故障伪装成一条研究结论 (Issue #3 的
    R2-02 要求逐例区分根因)。这类 arm 必须标 BLOCKED, 不得当作质量为 0。
    """
    if not errors:
        return False
    markers = (
        "模型调用失败",
        "evaluation crashed",
        "urlopen error",
        "SSLError",
        "Name or service not known",
        "Temporary failure in name resolution",
    )
    return all(any(marker in str(err) for marker in markers) for err in errors)


def run_arm(
    arm: str,
    backend,
    items,
    cases_by_item,
    resolver,
    semantic_encoder=None,
    max_workers: int = 4,
) -> dict:
    started = time.perf_counter()
    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futures = [
            pool.submit(
                run_item, arm, gold_item, backend, cases_by_item.get(gold_item.id, ()),
                resolver, semantic_encoder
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
        for name, count in row["error_classes"].items():
            error_counts[name] = error_counts.get(name, 0) + count

    behavior_total = sum(r["behavior_total"] for r in rows)
    behavior_matched = sum(r["behavior_matched"] for r in rows)
    legacy_matched = sum(r.get("behavior_legacy_matched", 0) for r in rows)
    atomic_matched = sum(r.get("behavior_atomic_matched", 0) for r in rows)
    atomic_total = sum(r.get("behavior_atomic_total", 0) for r in rows)
    joint_matched = sum(r.get("behavior_joint_matched", 0) for r in rows)
    joint_total = sum(r.get("behavior_joint_total", 0) for r in rows)
    entail_rows = [r["entailment"] for r in rows]
    equivalent = sum(1 for e in entail_rows if e["equivalent"])

    # 基础设施失败与"模型质量差"必须分开: 全部 item 都因模型调用失败时,
    # 本臂没有任何质量结论, 只能标 BLOCKED。
    infra_items = sum(1 for r in rows if _is_infra_error(r["compile_errors"]))
    blocked = bool(rows) and infra_items == len(rows)
    reason = ""
    if blocked:
        sample = next(
            (str(e) for r in rows for e in r["compile_errors"]), ""
        )
        reason = (
            f"{infra_items}/{len(rows)} 个 item 因基础设施失败 (模型调用/网络) 未产生任何编译结果; "
            f"本臂没有质量结论, 例如: {sample[:200]}"
        )

    return {
        "arm": arm,
        "oracle_upper_bound": arm in ORACLE_ARMS,
        "status": "BLOCKED" if blocked else "PASS",
        "reason": reason,
        "items": len(rows),
        "items_with_infra_error": infra_items,
        "slot_matched": slot_matched,
        "slot_predicted": slot_predicted,
        "slot_gold": slot_gold,
        "slot_precision": None if blocked else round(precision, 4),
        "slot_recall": None if blocked else round(recall, 4),
        "slot_f1": None if blocked else round(f1, 4),
        "behavior_matched": behavior_matched,
        "behavior_total": behavior_total,
        "behavior_rate": (
            None if blocked
            else (round(behavior_matched / behavior_total, 4) if behavior_total else 0.0)
        ),
        "behavior_legacy_matched": legacy_matched,
        "behavior_legacy_rate": (
            round(legacy_matched / behavior_total, 4) if behavior_total else 0.0
        ),
        "behavior_atomic_matched": atomic_matched,
        "behavior_atomic_total": atomic_total,
        "behavior_joint_matched": joint_matched,
        "behavior_joint_total": joint_total,
        "entailment_equivalent": equivalent,
        "entailment_items": len(entail_rows),
        "entailment_equivalent_rate": (
            None if blocked
            else (round(equivalent / len(entail_rows), 4) if entail_rows else 0.0)
        ),
        "error_class_counts": error_counts,
        "items_with_error": sum(1 for r in rows if r["error_classes"] and any(r["error_classes"].values())),
        "items_with_compile_error": sum(1 for r in rows if r["compile_errors"]),
        "rules_accepted": sum(r["accepted_rules"] for r in rows),
        "rules_rejected": sum(r["rejected_rules"] for r in rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "completion_tokens": sum(r["completion_tokens"] for r in rows),
        "wall_seconds": round(time.perf_counter() - started, 2),
        "per_item": rows,
    }


def gold_sanity() -> dict:
    """gold typed IR -> Z3 的评估器自检 (独立于任何模型)。"""
    ok = 0
    failed: list[str] = []
    for gold_item in GOLD_ITEMS:
        item = gold_item_to_item(gold_item)
        result = compile_draft(
            item, build_gold_draft(gold_item.id), GOLD_REGISTRY, strict_registry=True
        )
        if result.rules:
            ok += 1
        else:
            failed.append(gold_item.id)
    return {
        "items": len(GOLD_ITEMS),
        "compiled": ok,
        "failed": failed,
        "compile_rate": round(ok / len(GOLD_ITEMS), 4) if GOLD_ITEMS else 0.0,
        "note": "人工 gold IR 的确定性编译自检; 通过率必须为 100%, 否则评价器本身不可信",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="pipechina-glm")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="臂内并发度; 本机内存紧张时调低 (OpenSSL 握手在内存耗尽时会段错误)",
    )
    parser.add_argument("--out", default="artifacts/local/m2/ablation_e1_e5.json")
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
        "--resume",
        action="store_true",
        help="断点续跑: 复用 --out 里已完成的 arm, 只补跑缺失的 arm",
    )
    parser.add_argument(
        "--semantic-endpoint",
        default=None,
        help="真实语义 Embedding 服务端点 (默认取 RETRIEVER_ENDPOINT)",
    )
    args = parser.parse_args()

    from policy_comparison.compiler.backends import build_pipechina_backends

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms or any(a not in ARMS for a in arms):
        parser.error(f"--arms must contain only {', '.join(ARMS)}")

    backends = build_pipechina_backends()
    backend = backends.get(args.backend)
    if backend is None or not backend.real:
        print(json.dumps({"error": "backend unavailable or not real", "requested": args.backend}))
        return 3
    if not args.no_cache:
        from policy_comparison.compiler.backends import CachedChatBackend

        backend = CachedChatBackend(backend, args.cache_dir)

    items = GOLD_ITEMS[: args.limit] if args.limit else GOLD_ITEMS
    cases_by_item = _cases_by_item()
    resolver = context_resolver()

    # 真实语义 Embedding 服务 (E2 合同要求)。不可达时 E2 标记 BLOCKED,
    # 绝不用字符 n-gram 哈希基线冒充语义实验结果。
    semantic_encoder = None
    semantic_status: dict = {"enabled": False}
    if any(arm in SEMANTIC_ARMS for arm in arms):
        from policy_comparison.ontology.semantic_service import (
            RemoteSemanticEncoder,
            SemanticServiceConfig,
            ensure_endpoint,
        )

        config = SemanticServiceConfig(
            endpoint=args.semantic_endpoint
            or SemanticServiceConfig.from_env().endpoint
        )
        config, status = ensure_endpoint(config)
        semantic_status = {
            "enabled": bool(status.get("available")),
            "endpoint": config.endpoint,
            "model": status.get("model"),
            "source": status.get("source"),
            "tunnel": status.get("tunnel"),
        }
        if status.get("available"):
            semantic_encoder = RemoteSemanticEncoder(config)
        else:
            semantic_status["reason"] = (
                "真实语义 embedding 服务不可达 (端点 " + config.endpoint + "); "
                "E2 必须标记 BLOCKED, 不得退回字符 n-gram 哈希基线。"
            )

    payload: dict = {
        "version": "m2-ablation-e1e5-1.1.0",
        "backend": {"name": backend.name, "model": backend.model},
        "items": len(items),
        "gold_sanity": gold_sanity(),
        "semantic_service": semantic_status,
        "blocked": [],
        "arms": {},
    }

    # 断点续跑: 复用上一次已经跑完的 arm, 只补跑缺失的 arm。
    # 这不是"用旧结果冒充新结果": 被复用的 arm 保留原封不动的产物,
    # 续跑时会在产物里记录 reused_arms, 便于区分。
    reused_arms: list[str] = []
    carried_arms: list[str] = []
    if args.resume:
        out_path = Path(args.out)
        if out_path.is_file():
            try:
                previous = json.loads(out_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                previous = {}
            prev_arms = previous.get("arms") or {}
            for arm in arms:
                prev = prev_arms.get(arm)
                if not isinstance(prev, dict):
                    continue
                if prev.get("items") != len(items):
                    continue
                payload["arms"][arm] = prev
                reused_arms.append(arm)
            # 本次没有请求、但上一轮已经跑完的臂也必须**原样带回**:
            # 否则只补跑一个臂就会把其余臂的产物覆盖掉 (实测: 补跑 E3 后
            # E1/E2L/E2 从产物里消失)。
            for arm, prev in prev_arms.items():
                if arm in payload["arms"] or arm not in ARMS:
                    continue
                if not isinstance(prev, dict):
                    continue
                if prev.get("items") != len(items):
                    continue
                payload["arms"][arm] = prev
                carried_arms.append(arm)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _flush() -> None:
        cache_stats = backend.stats() if hasattr(backend, "stats") else {}
        payload["llm_cache"] = cache_stats
        payload["reused_arms"] = reused_arms
        payload["carried_arms"] = carried_arms
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8"
        )

    for arm in arms:
        if arm in payload["arms"]:
            continue
        arm_started = time.perf_counter()
        if arm in SEMANTIC_ARMS and semantic_encoder is None:
            payload["blocked"].append({
                "arm": arm,
                "item": "真实语义 embedding 变体",
                "reason": semantic_status.get("reason", "真实语义服务不可达"),
            })
            payload["arms"][arm] = {
                "arm": arm,
                "status": "BLOCKED",
                "reason": semantic_status.get("reason", "真实语义服务不可达"),
                "items": 0,
            }
            continue
        payload["arms"][arm] = run_arm(
            arm,
            backend,
            items,
            cases_by_item,
            resolver,
            semantic_encoder,
            max_workers=args.max_workers,
        )
        arm_data = payload["arms"][arm]
        _flush()
        print(
            "arm-done",
            json.dumps(
                {
                    "arm": arm,
                    "status": arm_data.get("status"),
                    "slot_f1": arm_data.get("slot_f1"),
                    "behavior_rate": arm_data.get("behavior_rate"),
                    "items_with_infra_error": arm_data.get("items_with_infra_error"),
                    "wall_seconds": round(time.perf_counter() - arm_started, 2),
                    "llm_cache": payload["llm_cache"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    _flush()
    summary = {
        arm: {
            "status": data.get("status", "PASS"),
            "reason": data.get("reason", ""),
            "slot_f1": data.get("slot_f1"),
            "behavior_rate": data.get("behavior_rate"),
            "behavior_legacy_rate": data.get("behavior_legacy_rate"),
            "entailment_equivalent_rate": data.get("entailment_equivalent_rate"),
            "error_class_counts": data.get("error_class_counts", {}),
            "items_with_error": data.get("items_with_error"),
            "items_with_infra_error": data.get("items_with_infra_error"),
        }
        for arm, data in payload["arms"].items()
    }
    print(json.dumps({"gold_sanity": payload["gold_sanity"], "arms": summary,
                      "llm_cache": payload["llm_cache"], "reused_arms": reused_arms}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
