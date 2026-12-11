#!/usr/bin/env python3
"""M3-05 索引与 update CLI 的可执行验收 (Issue #4).

* 用真实可执行入口跑 CLI (policy-comparison index / update-index), 记录退出码、
  stdout/stderr 与产物路径;
* 切片结论与全量结论用**真实求解器** (M4 的 Z3 后端) 对拍, witness 在全量
  约束上重放 (M3 自己的 oracle 重放器);
* 完整小域 fallback 与 unknown 两条路径都实际触发并记录:
  - 闭包超过 max_rules -> 切片标记 incomplete, CLI 给出回退到完整小域的规则集;
  - 切片完整性未证实 -> 协议把结论降级为 unknown (不得报成 covered)。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy_comparison.hashing import snapshot_hash
from policy_comparison.indexing import get_slice, replay_witness
from policy_comparison.schemas import (
    Concept,
    Fact,
    InterpretationStatus,
    Modality,
    ModelBounds,
    Norm,
    RegistrySnapshot,
    Relation,
    RelationType,
    Side,
)
from policy_comparison.solver import Z3Backend, build_specs, compare_with_run
from policy_comparison.solver.ir import collect_slots
from tests.fixtures.m3_queries import BASE, CONCEPTS

REPO = Path(__file__).resolve().parents[1]


def _snapshot(concepts=CONCEPTS, relations=(), facts=(), revision: int = 1) -> RegistrySnapshot:
    snap = RegistrySnapshot(
        revision=revision,
        concepts=tuple(concepts),
        relations=tuple(relations),
        facts=tuple(facts),
    )
    return snap.model_copy(update={"snapshot_hash": snapshot_hash(snap)})


def _bounds(target: Norm, rules, facts=()) -> ModelBounds:
    table = collect_slots((target, *rules), facts)
    out = {}
    for key in table.nums:
        if key in table.enum_domains:
            continue
        if key in table.rational_slots:
            out[key] = (0, 400000000)
        else:
            out[key] = (0, 40)
    return ModelBounds(numeric_bounds=out)


def _run_cli(args, log_dir: Path, name: str) -> dict:
    """跑一次真实 CLI, 记录退出码与日志。"""
    started = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "policy_comparison.cli", *args],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    elapsed = (time.perf_counter() - started) * 1000.0
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}.log"
    log_path.write_text(
        f"$ python -m policy_comparison.cli {' '.join(args)}\n"
        f"exit={proc.returncode}\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}\n",
        encoding="utf-8",
    )
    return {
        "command": ["python", "-m", "policy_comparison.cli", *args],
        "exit_code": proc.returncode,
        "stdout": proc.stdout[-2000:],
        "stderr": proc.stderr[-2000:],
        "log": str(log_path),
        "elapsed_ms": round(elapsed, 2),
    }


def _verdict(target: Norm, rules, facts, snapshot, *, slice_complete: bool):
    """用真实 Z3 后端判定一条目标。"""
    query = type("_Q", (), {})()
    from policy_comparison.solver import SolverQuery

    query = SolverQuery(
        query_id=target.rule_id,
        target=target,
        rules=tuple(rules),
        facts=tuple(facts),
        snapshot=snapshot,
        bounds=_bounds(target, rules, facts),
        background_complete=False,
        slice_complete=slice_complete,
        aligned_model_slots=("p",),
    )
    result, run = compare_with_run(query, Z3Backend())
    return result, run

def _targets():
    """两个外规目标: 总经理审批与董事会审批。"""
    from policy_comparison.builder import BOOL, apply, gt, lit, var
    from policy_comparison.schemas import Binder, EvidenceRef, ExprTypeKind, SourceSpan, ValueType

    entity = ValueType(kind=ExprTypeKind.ENTITY_TYPE)
    fen = ValueType(kind=ExprTypeKind.RATIONAL, unit="fen")

    def ev(item_id, start=0, end=10):
        return EvidenceRef(item_id=item_id, span=SourceSpan(start=start, end=end))

    def make(rule_id, item_id, symbol, threshold):
        return Norm(
            rule_id=rule_id,
            item_ids=(item_id,),
            side=Side.EXTERNAL,
            modality=Modality.OBLIGATION,
            binders=(Binder(name="p", type=entity),),
            scope=apply("C_PURCHASE", [var("p", entity, [ev(item_id)])], BOOL, [ev(item_id)]),
            condition=gt(
                apply("C_AMOUNT", [var("p", entity, [ev(item_id)])], fen, [ev(item_id)]),
                lit(threshold, fen, [ev(item_id)]),
                [ev(item_id)],
            ),
            consequent=apply(symbol, [var("p", entity, [ev(item_id)])], BOOL, [ev(item_id)]),
            interpretation_status=InterpretationStatus.VALIDATED,
            evidence=(ev(item_id, 0, 60),),
        )

    return (
        make("E_GM", "EXT-GM", "C_APPROVED_BY_GM", 100000000),
        make("E_BOARD", "EXT-B1", "C_APPROVED_BY_BOARD", 100000000),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=REPO / "artifacts/local/acceptance/m3-cli")
    args = parser.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"

    targets = _targets()
    internal = tuple(
        BASE[name] for name in ("I_GM", "I_FINANCE", "I_BOARD", "I_BUDGET", "I_BID", "I_COMMITTEE")
    )
    # 一条类型未知的关��: 闭包必须保留它并把完整性标为 unknown, 不能剪掉
    unknown_relation = Relation(
        id="REL-UNKNOWN-1",
        type=RelationType.UNKNOWN,
        lhs="C_APPROVED_BY_GM",
        rhs="C_APPROVED_BY_BOARD",
        status=InterpretationStatus.VALIDATED,
    )
    before_snapshot = _snapshot(relations=(unknown_relation,))
    # The CLI index needs the external targets (it slices for them) *and* the
    # internal rules. The solver protocol, however, accepts only an external
    # target plus internal rules: passing the targets again as rules makes
    # build_specs reject the whole query with "expected an external target and
    # internal rules", which silently turns every check into "unsupported".
    # Keep the two sets apart.
    before_rules = internal + targets
    solver_rules = internal
    before_input = {
        "snapshot": before_snapshot.model_dump(mode="json"),
        "rules": [rule.model_dump(mode="json") for rule in before_rules],
    }
    before_path = out_dir / "index_input_before.json"
    before_path.write_text(json.dumps(before_input, ensure_ascii=False), encoding="utf-8")

    # 变更后: 一条规则改内容 + 一个概念被合并
    merged_concepts = tuple(
        concept.model_copy(update={"replaced_by": "C_APPROVED_BY_BOARD"})
        if concept.id == "C_APPROVED_BY_GM"
        else concept
        for concept in CONCEPTS
    )
    after_snapshot = _snapshot(concepts=merged_concepts, relations=(unknown_relation,), revision=2)
    changed_rule = BASE["I_GM"].model_copy(
        update={"condition": None, "consequent": BASE["I_GM"].consequent.model_copy(update={})}
    )
    after_rules = tuple(
        changed_rule if rule.rule_id == "I_GM" else rule for rule in before_rules
    )
    after_input = {
        "snapshot": after_snapshot.model_dump(mode="json"),
        "rules": [rule.model_dump(mode="json") for rule in after_rules],
    }
    after_path = out_dir / "index_input_after.json"
    after_path.write_text(json.dumps(after_input, ensure_ascii=False), encoding="utf-8")

    runs = {}
    runs["index"] = _run_cli(
        ["index", "--input", str(before_path), "--out", str(out_dir / "index_report.json")],
        log_dir,
        "index",
    )
    runs["index_limited"] = _run_cli(
        [
            "index",
            "--input",
            str(before_path),
            "--max-rules",
            "1",
            "--out",
            str(out_dir / "index_report_limited.json"),
        ],
        log_dir,
        "index_limited",
    )
    runs["update_index"] = _run_cli(
        [
            "update-index",
            "--before",
            str(before_path),
            "--after",
            str(after_path),
            "--out",
            str(out_dir / "update_report.json"),
        ],
        log_dir,
        "update_index",
    )

    index_report = json.loads((out_dir / "index_report.json").read_text(encoding="utf-8"))
    limited_report = json.loads(
        (out_dir / "index_report_limited.json").read_text(encoding="utf-8")
    )
    update_report = json.loads((out_dir / "update_report.json").read_text(encoding="utf-8"))

    # 切片与全量: 真实 Z3 后端对拍, witness 在全量约束上重放
    from policy_comparison.indexing import DependencyIndex

    index = DependencyIndex.build(before_snapshot, list(before_rules))
    rows = []
    matched = 0
    replayed = 0
    fallback_matched = 0
    unknown_downgraded = 0
    for target in targets:
        slice_result = get_slice(target, index)
        slice_rules = [r for r in solver_rules if r.rule_id in set(slice_result.rule_ids)]
        full_result, full_run = _verdict(target, solver_rules, (), before_snapshot, slice_complete=True)
        slice_result_out, slice_run = _verdict(target, slice_rules, (), before_snapshot, slice_complete=True)
        same = full_result.disposition == slice_result_out.disposition
        matched += int(same)
        witness_ok = None
        if slice_result_out.solver_status.value == "sat" and slice_run.checks.get("counterexample"):
            witness = slice_run.checks["counterexample"].witness
            witness_ok = replay_witness(target, list(solver_rules), (), witness)
            replayed += int(bool(witness_ok))
        # 完整小域回退: 回退集合就是全部规则, 结论必须与全量一致
        fallback_rules = list(solver_rules)
        fallback_result, _ = _verdict(target, fallback_rules, (), before_snapshot, slice_complete=True)
        fallback_matched += int(fallback_result.disposition == full_result.disposition)
        # 未证实完整性 -> 结论必须降级为 unknown
        unknown_result, _ = _verdict(target, slice_rules, (), before_snapshot, slice_complete=False)
        unknown_downgraded += int(unknown_result.disposition.value == "unknown")
        rows.append({
            "target_id": target.rule_id,
            "slice_rule_ids": list(slice_result.rule_ids),
            "slice_completeness": slice_result.completeness,
            "slice_paths": {k: list(v) for k, v in slice_result.paths.items()},
            "full_disposition": full_result.disposition.value,
            "slice_disposition": slice_result_out.disposition.value,
            "same": same,
            "witness_replayed_on_full": witness_ok,
            "fallback_disposition": fallback_result.disposition.value,
            "unproven_completeness_disposition": unknown_result.disposition.value,
        })

    limited_slices = limited_report.get("slices", [])
    incomplete_paths = [
        s["target_id"] for s in limited_slices if s.get("completeness") == "incomplete"
    ]
    fallback_present = [
        s["target_id"] for s in limited_slices if s.get("fallback_rule_ids")
    ]
    summary = {
        "cli_runs": {
            name: {
                "exit_code": run["exit_code"],
                "log": run["log"],
                "elapsed_ms": run["elapsed_ms"],
            }
            for name, run in runs.items()
        },
        "index_stats": index_report.get("index", {}),
        "update_changes": update_report.get("changes", {}),
        "update_impacted_rules": update_report.get("impact", {}).get("impacted_rules", []),
        "update_impacted_targets": update_report.get("impact", {}).get("impacted_targets", []),
        "requires_global_recheck": update_report.get("requires_global_recheck"),
        "targets": len(rows),
        "slice_full_same": matched,
        "slice_full_consistency_rate": round(matched / len(rows), 4) if rows else 0.0,
        "witness_replayed": replayed,
        "fallback_matches_full": fallback_matched,
        "unproven_completeness_downgraded_to_unknown": unknown_downgraded,
        "unsupported_dispositions": sum(
            1 for row in rows if row["full_disposition"] == "unsupported"
        ),
        "incomplete_paths": incomplete_paths,
        "fallback_present": fallback_present,
        "solver": "z3 (M4 真实后端)",
    }
    payload = {"summary": summary, "targets": rows}
    (out_dir / "acceptance.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    ok = (
        all(run["exit_code"] == 0 for run in runs.values())
        # a verdict of "unsupported" means the query was rejected before any
        # check ran; comparing unsupported against unsupported would make the
        # slice/full agreement vacuously true, so it must never pass.
        and all(row["full_disposition"] != "unsupported" for row in rows)
        and matched == len(rows)
        and fallback_matched == len(rows)
        and unknown_downgraded == len(rows)
        and bool(incomplete_paths)
        and bool(fallback_present)
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
