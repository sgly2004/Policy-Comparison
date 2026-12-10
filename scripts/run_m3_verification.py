"""Replay the frozen M3 queries on full and sliced Z3 problems."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy_comparison.hashing import content_hash
from policy_comparison.indexing import DependencyIndex, check_query, get_slice, replay_witness
from tests.fixtures.m3_queries import SCENARIOS, scenario_snapshot


def compare_scenario(scenario):
    # The snapshot of the scenario carries its validated relations and its
    # items; they are the only way the registry edges reach the background
    # theory B and the cross-document links reach the dependency closure.
    snapshot = scenario_snapshot(scenario)
    started = time.perf_counter()
    index = DependencyIndex.build(
        snapshot, scenario.universe, scenario.facts, items=scenario.items or None
    )
    index_ms = (time.perf_counter() - started) * 1000
    sliced = get_slice(scenario.target, index)
    selected_ids = set(sliced.rule_ids)
    selected = [rule for rule in scenario.universe if rule.rule_id in selected_ids]
    full = check_query(scenario.target, scenario.universe, scenario.facts, snapshot=snapshot)
    reduced = check_query(scenario.target, selected, scenario.facts, snapshot=snapshot)
    replayed = (
        replay_witness(
            scenario.target, scenario.universe, scenario.facts, reduced.witness, snapshot=snapshot
        )
        if reduced.status == "sat"
        else None
    )
    return {
        "id": scenario.query_id,
        "snapshot_hash": snapshot.snapshot_hash,
        "relations": [
            {"id": rel.id, "type": rel.type.value, "lhs": rel.lhs, "rhs": rel.rhs,
             "status": rel.status.value}
            for rel in scenario.relations
        ],
        "input_hash": content_hash({
            "target": scenario.target.model_dump(mode="json"),
            "rules": [rule.model_dump(mode="json") for rule in scenario.universe],
            "facts": [fact.model_dump(mode="json") for fact in scenario.facts],
            "expected": scenario.expected_status,
        }),
        "gold_solver_status": scenario.expected_status,
        "full_solver_status": full.status,
        "slice_solver_status": reduced.status,
        "full_reason": full.reason,
        "slice_reason": reduced.reason,
        "full_ms": full.timing_ms,
        "slice_solver_ms": reduced.timing_ms,
        "index_ms": index_ms,
        "slice": sliced.to_dict(),
        "full_rule_ids": [rule.rule_id for rule in scenario.universe],
        "slice_rule_ids": [rule.rule_id for rule in selected],
        "witness": reduced.witness,
        "witness_replayed": replayed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [compare_scenario(scenario) for scenario in SCENARIOS]
    disagreements = [
        row["id"] for row in rows
        if len({row["gold_solver_status"], row["full_solver_status"], row["slice_solver_status"]}) != 1
        or row["witness_replayed"] is False
    ]
    summary = {
        "queries": len(rows),
        "matched": len(rows) - len(disagreements),
        "sat_replayed": sum(row["witness_replayed"] is True for row in rows),
        "sat": sum(row["slice_solver_status"] == "sat" for row in rows),
        "slice_rules": sum(len(row["slice_rule_ids"]) for row in rows),
        "full_rules": sum(len(row["full_rule_ids"]) for row in rows),
        "slice_solver_ms": round(sum(row["slice_solver_ms"] for row in rows), 3),
        "closure_ms": round(sum(row["slice"]["timing_ms"] for row in rows), 3),
        "index_ms": round(sum(row["index_ms"] for row in rows), 3),
        "full_solver_ms": round(sum(row["full_ms"] for row in rows), 3),
        "disagreements": disagreements,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "queries": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return int(bool(disagreements))


if __name__ == "__main__":
    raise SystemExit(main())
