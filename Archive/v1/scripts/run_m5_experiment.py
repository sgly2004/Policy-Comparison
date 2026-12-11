"""M5 四组消融实验执行器 (Issue #6 / M5-03).

在**冻结的合成矩阵** (tests/fixtures/m5_matrix.py, T01-T35 x 2 = 70 条) 上
跑 A/B/C/D 四组消融, 输出机器可读指标与逐例归因。

四组定义 (Doc/03):
  A  文本检索 + LLM 判定 (基线, 无概念库/无企业事实)
  B  A + 企业事实/作用域
  C  共享概念库 + 依赖聚合 + LLM 判定
  D  C + IR solver (最终判定由形式化求解器给出)

候选池构造: 每条查询的池 = 该场景自身内规 + 确定性抽取的干扰规则
(与目标/场景/事实不共享符号, 且不得改变参考结论)。见 ablation 模块说明。

**D 组完全确定性**, 不需要模型; A/B/C 需要真实模型后端, 脚本会拒绝
real=False 的确定性桩 (与 run_m2_experiment.py 同一纪律)。

**分母纪律**: 被拒收 / unknown / unsupported 全部计入分母。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy_comparison.compiler.backends import build_pipechina_backends  # noqa: E402
from policy_comparison.evaluation.ablation import (  # noqa: E402
    ARMS,
    ArmResult,
    ArmTask,
    Corpus,
    arm_report,
    build_distractor_pool,
    compare_arms,
    retrieval_metrics,
    run_llm_arm,
    run_solver_arm,
    upstream_error_localization,
)
from policy_comparison.evaluation.classify import classify  # noqa: E402
from policy_comparison.evaluation.protocol import CompareProtocol  # noqa: E402
from policy_comparison.evaluation.runner import evaluate_queries  # noqa: E402
from policy_comparison.schemas import RegistrySnapshot  # noqa: E402
from tests.fixtures.m5_matrix import CONCEPTS, MATRIX  # noqa: E402

REGISTRY = RegistrySnapshot(revision=1, concepts=CONCEPTS)


def matrix_corpus() -> Corpus:
    """候选规则的全局全集 + 共享概念库。

    内规全集 = 所有查询里出现过的内规规则 (干扰项从这里取)。
    """
    rules = []
    seen = set()
    for q in MATRIX:
        for rule in q.rules:
            if rule.rule_id not in seen:
                seen.add(rule.rule_id)
                rules.append(rule)
    return Corpus(rules=tuple(rules), snapshot=REGISTRY)


def matrix_tasks(corpus: Corpus, protocol: CompareProtocol, max_distractors: int = 8) -> tuple[list[ArmTask], dict]:
    """把冻结矩阵转成消融任务, 并为每条任务构造干扰规则池。

    参考结论 = 只用该场景自身内规算出的结论。干扰规则不得改变它。
    """
    tasks: list[ArmTask] = []
    pool_stats = {"accepted": 0, "dropped": 0, "tasks_with_distractors": 0}

    for q in MATRIX:
        scenario_ids = tuple(r.rule_id for r in q.rules)
        scenario_rules = [r for r in q.rules]
        reference = None
        if scenario_rules:
            try:
                outcome = classify(
                    protocol.compare(
                        q.target, scenario_rules, q.facts, snapshot=corpus.snapshot
                    )
                )
                reference = outcome.disposition.value
            except Exception:  # noqa: BLE001 - 不可编码场景没有参考结论
                reference = None

        task = ArmTask(
            id=q.id,
            target=q.target,
            scenario_rule_ids=scenario_ids,
            pool_rule_ids=scenario_ids,
            distractors=(),
            facts=tuple(q.facts),
            text="",
            expected=q.expected.get("disposition"),
            gold_support_rule_ids=scenario_ids,
            scope_hint="",
            unresolved=tuple(q.unresolved),
            reference_disposition=reference,
        )
        if scenario_rules:
            accepted, dropped = build_distractor_pool(
                task, corpus, protocol=protocol, max_distractors=max_distractors
            )
            task.distractors = accepted
            task.pool_rule_ids = scenario_ids + accepted
            pool_stats["accepted"] += len(accepted)
            pool_stats["dropped"] += dropped
            if accepted:
                pool_stats["tasks_with_distractors"] += 1
        tasks.append(task)
    return tasks, pool_stats


def main() -> int:
    parser = argparse.ArgumentParser(description="M5 四组消融实验")
    parser.add_argument("--backend", default="pipechina-glm")
    parser.add_argument("--groups", default="A,B,C,D")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--timeout-ms", type=int, default=5000)
    parser.add_argument("--max-distractors", type=int, default=8)
    parser.add_argument("--out", default="artifacts/local/m5/ablation.json")
    parser.add_argument(
        "--solver-only",
        action="store_true",
        help="只跑 D 组 (不需要模型)",
    )
    args = parser.parse_args()
    groups = [group.strip() for group in args.groups.split(",") if group.strip()]
    if not groups or any(group not in ARMS for group in groups) or len(set(groups)) != len(groups):
        parser.error("--groups must be a comma-separated list of distinct A, B, C, D arms")
    if args.solver_only and groups != ["D"]:
        parser.error("--solver-only requires --groups D")

    corpus = matrix_corpus()
    protocol = CompareProtocol(timeout_ms=args.timeout_ms)
    tasks, pool_stats = matrix_tasks(corpus, protocol, args.max_distractors)
    expected = {t.id: t.expected for t in tasks if t.expected is not None}

    payload = {
        "version": "m5-ablation-1.1.0",
        "data_source": "synthetic-frozen-matrix",
        "synthetic": True,
        "corpus": {
            "internal_rules": len(corpus.rules),
            "queries": len(tasks),
            "registry_concepts": len(REGISTRY.concepts),
            "distractor_pool": pool_stats,
        },
        "groups": {},
    }

    results: list[ArmResult] = []

    need_llm = any(g in ("A", "B", "C") for g in groups)
    backend = None
    if need_llm and not args.solver_only:
        backends = build_pipechina_backends()
        backend = backends.get(args.backend)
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
        if not getattr(backend, "real", False):
            print(
                json.dumps(
                    {"error": "refusing to run a non-real backend"},
                    ensure_ascii=False,
                )
            )
            return 3
        payload["backend"] = {"name": backend.name, "model": backend.model}

    for group in groups:
        started = time.perf_counter()
        if group == "A":
            arm = run_llm_arm(
                "A",
                tasks,
                corpus,
                backend,
                use_facts=False,
                use_scope=False,
                use_concepts=False,
                use_dependency_closure=False,
                top_k=args.top_k,
            )
        elif group == "B":
            arm = run_llm_arm(
                "B",
                tasks,
                corpus,
                backend,
                use_facts=True,
                use_scope=True,
                use_concepts=False,
                use_dependency_closure=False,
                top_k=args.top_k,
            )
        elif group == "C":
            arm = run_llm_arm(
                "C",
                tasks,
                corpus,
                backend,
                use_facts=True,
                use_scope=True,
                use_concepts=True,
                use_dependency_closure=True,
                top_k=args.top_k,
            )
        elif group == "D":
            arm = run_solver_arm(tasks, corpus, timeout_ms=args.timeout_ms)
        else:
            continue
        arm.elapsed_ms = (time.perf_counter() - started) * 1000.0
        results.append(arm)
        payload["groups"][group] = {
            "report": arm_report(arm, expected),
            "retrieval": retrieval_metrics(arm, tasks),
            "raw": arm.to_dict(),
        }

    payload["arm_comparison"] = compare_arms(results)
    payload["upstream_error_localization"] = upstream_error_localization(
        results, expected
    )
    slice_arm = next((arm for arm in results if arm.arm == "D"), None)
    if slice_arm is not None:
        full_arm = run_solver_arm(tasks, corpus, timeout_ms=args.timeout_ms, use_dependency_closure=False)
        differences = [
            {
                "id": task.id,
                "slice": slice_arm.dispositions[task.id],
                "full": full_arm.dispositions[task.id],
            }
            for task in tasks
            if (slice_arm.dispositions[task.id], slice_arm.solver_statuses.get(task.id))
            != (full_arm.dispositions[task.id], full_arm.solver_statuses.get(task.id))
        ]
        payload["full_vs_slice"] = {
            "matched": len(tasks) - len(differences),
            "total": len(tasks),
            "differences": differences,
            "full_ms": full_arm.elapsed_ms,
            "slice_ms": slice_arm.elapsed_ms,
            "full_raw": full_arm.to_dict(),
        }

    # 冻结矩阵自身的协议判定 (不经过消融 arm), 作为 solver 路径的独立基准
    base_results = evaluate_queries(MATRIX, protocol, snapshot=REGISTRY)
    base_matched = sum(1 for r in base_results if r.matches)
    payload["frozen_matrix_protocol"] = {
        "queries": len(base_results),
        "matched": base_matched,
        "agreement": round(base_matched / len(base_results), 4)
        if base_results
        else 0.0,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8"
    )
    summary = {
        g: {
            "matched": v["report"]["matched"],
            "total": v["report"]["total"],
            "f1": v["report"]["f1"],
            "problem_f1": v["report"]["problem_f1"],
            "unknown": v["report"]["unknown"],
            "rejected": v["report"]["rejected"],
            "retrieval_recall": v["retrieval"]["recall"],
            "tokens": v["report"]["total_tokens"],
            "elapsed_ms": v["report"]["elapsed_ms"],
        }
        for g, v in payload["groups"].items()
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("frozen matrix protocol:", payload["frozen_matrix_protocol"])
    print("distractor pool:", payload["corpus"]["distractor_pool"])
    print("written:", str(out))
    return 3 if any(arm.arm in {"A", "B", "C"} and arm.rejected_ids for arm in results) else 0


if __name__ == "__main__":
    sys.exit(main())
