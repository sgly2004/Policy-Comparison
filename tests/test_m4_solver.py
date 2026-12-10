"""Independent gold checks and evidence replay for Issue #5."""

from __future__ import annotations

import argparse
import dataclasses
import json
import operator
import platform
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest
import z3

from policy_comparison.builder import and_, apply, not_, or_
from policy_comparison.hashing import content_hash
from policy_comparison.schemas import ConceptKind, ExprTypeKind
from policy_comparison.solver import LeanBackend, SolverQuery, Z3Backend, build_specs, classify, compare_with_run
from policy_comparison.timepoints import parse_time_point
from policy_comparison.solver.ir import collect_slots, render_term
from policy_comparison.solver.protocol import admitted_facts, rule_constraint_expr
from tests.fixtures.m4_gold import BOOL, EV, GOLD_QUERIES, Q01, Q03, Q43, SNAPSHOT, _concept, fact

LEAN_DIR = Path(__file__).resolve().parents[1] / "lean"


def evaluate(expr, assignment):
    """Evaluate the original IR in Python independently of both encoders."""
    if expr.op == "literal":
        if expr.type.kind is ExprTypeKind.TIME_POINT:
            # 时间点按共享编码取整日序号 (与两端求解器同一编码)
            return parse_time_point(expr.value)
        return expr.value
    if expr.op in ("var", "apply"):
        return assignment[render_term(expr)]
    if expr.op == "eq" and expr.args[0].type.kind is ExprTypeKind.ENTITY_TYPE:
        return render_term(expr.args[0]) == render_term(expr.args[1])
    values = [evaluate(arg, assignment) for arg in expr.args]
    if expr.op == "and":
        return all(values)
    if expr.op == "or":
        return any(values)
    if expr.op == "not":
        return not values[0]
    if expr.op == "implies":
        return not values[0] or values[1]
    if expr.op == "add":
        return sum(values)
    operations = {
        "eq": operator.eq, "lt": operator.lt, "le": operator.le,
        "gt": operator.gt, "ge": operator.ge, "sub": operator.sub,
        "mul_const": operator.mul,
    }
    return operations[expr.op](*values)


def replay_assignment(query, sub, assignments):
    table = collect_slots((query.target, *query.rules), admitted_facts(query))
    if assignments.keys() != set((*table.bits, *table.nums)):
        return False
    values = dict(assignments)
    for key in table.nums:
        if key in table.enum_domains:
            if values[key] not in table.enum_domains[key]:
                return False
            continue
        value = Fraction(values[key])
        scale = query.rational_scales.get(key, 1 if key not in table.rational_slots else None)
        if scale is not None and (value * scale).denominator != 1:
            return False
        low, high = query.bounds.numeric_bounds.get(key, (None, None))
        if (low is not None and value < low) or (high is not None and value > high):
            return False
        values[key] = value
    assumptions = {f"fact:{f.id}": f.expr for f in admitted_facts(query)}
    assumptions.update({f"rule:{rule.rule_id}": rule_constraint_expr(rule) for rule in query.rules})
    return bool(evaluate(sub.goal, values) and all(evaluate(assumptions[aid], values) for aid in sub.assumptions))


def available_lean() -> bool:
    return bool(shutil.which("lake") or (Path.home() / ".elan" / "bin" / "lake").is_file())


def run_evidence(out: Path, require_lean: bool = True) -> dict:
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    z3_backend = Z3Backend(artifact_dir=out / "smt2")
    lean_backend = LeanBackend(work_dir=out / "lean") if require_lean else None
    batch = [(case, case.solver_query()) for case in GOLD_QUERIES]
    lean_inputs = [(query, build_specs(query)) for case, query in batch if case.shared]
    build_code, build_log = (-1, "Lean omitted from this invocation")
    lean_wall_ms = None
    lean_runs = {}
    if lean_backend:
        lean_start = time.perf_counter()
        build_code, build_log = lean_backend.ensure_built()
        lean_runs = lean_backend.run_batch(lean_inputs)
        lean_wall_ms = (time.perf_counter() - lean_start) * 1000
    counts = Counter()
    rows = []
    failures = []
    query_hashes = {}

    for case, query in batch:
        result, run = compare_with_run(query, z3_backend)
        query_hashes[case.id] = query.query_hash
        spec_map = {spec.name: spec for spec in build_specs(query)}
        differences = {
            name: {"expected": expected, "actual": run.checks[name].status if name in run.checks else "skip"}
            for name, expected in case.expect.checks.items()
            if (run.checks[name].status if name in run.checks else "skip") != expected
        }
        if result.disposition.value != case.expect.disposition:
            differences["disposition"] = {"expected": case.expect.disposition, "actual": result.disposition.value}
        if result.applicability.status != case.expect.applicability:
            differences["applicability"] = {"expected": case.expect.applicability, "actual": result.applicability.status}
        counts["gold_queries"] += 1
        counts["gold_matches"] += not differences
        counts["z3_disposition_" + result.disposition.value] += 1
        replay_failures = []
        for name, outcome in run.checks.items():
            for row in outcome.sub_results:
                sub = spec_map[name].subs[row["index"]]
                counts["z3_sub_" + row["status"]] += 1
                if row["status"] == "sat":
                    passed = row["witness_replayed"] and replay_assignment(query, sub, row["witness"])
                    counts["z3_sat_replays"] += passed
                    if not passed:
                        replay_failures.append((name, row["index"], "witness"))
                elif row["status"] == "unsat":
                    counts["z3_unsat_core_replays"] += row["core_replayed"]
                    if not row["core_replayed"]:
                        replay_failures.append((name, row["index"], "core"))
                else:
                    continue
                smt2_replay = z3.Solver()
                smt2_replay.from_file(row["smt2"])
                executable_matches = str(smt2_replay.check()) == row["status"]
                counts["smt2_replays"] += executable_matches
                if not executable_matches:
                    replay_failures.append((name, row["index"], "smt2"))

        lean_diff = {}
        lean_run = lean_runs.get(case.id)
        if lean_run is not None:
            counts["lean_shared_queries"] += 1
            lean_diff = {name: (z3_check.status, lean_run.checks[name].status)
                         for name, z3_check in run.checks.items() if z3_check.status != lean_run.checks[name].status}
            counts["lean_shared_checks"] += len(run.checks)
            counts["lean_shared_check_matches"] += len(run.checks) - len(lean_diff)
            verdict = classify(query, lean_run)
            if verdict["disposition"] is not result.disposition:
                lean_diff["disposition"] = (result.disposition.value, verdict["disposition"].value)
            for name, check in lean_run.checks.items():
                for row in check.sub_results:
                    sub = spec_map[name].subs[row["index"]]
                    counts["lean_sub_" + row["status"]] += 1
                    if row["status"] == "sat":
                        passed = row["witness_replayed"] and replay_assignment(query, sub, row["witness"])
                        counts["lean_sat_replays"] += passed
                        if not passed:
                            replay_failures.append((name, row["index"], "Lean witness"))
                    elif row["status"] == "unsat":
                        counts["lean_unsat_core_replays"] += row["core_replayed"]
                        if not row["core_replayed"]:
                            replay_failures.append((name, row["index"], "Lean core"))
            log = (out / "lean" / query.query_hash / "certificate.log").read_text(encoding="utf-8")
            certificate = (out / "lean" / query.query_hash / "certificate.lean").read_text(encoding="utf-8")
            theorem_count = len(re.findall(r"^theorem ", certificate, flags=re.M))
            zero_axiom_count = log.count("does not depend on any axioms")
            counts["lean_theorems"] += theorem_count
            counts["lean_zero_axiom_theorems"] += zero_axiom_count
            if theorem_count == 0 or theorem_count != zero_axiom_count:
                lean_diff["certificate_audit"] = (theorem_count, zero_axiom_count)
            counts["lean_shared_matches"] += not lean_diff

        if differences or lean_diff or replay_failures:
            failures.append(case.id)
        rows.append({
            "id": case.id,
            "category": case.category,
            "title": case.title,
            "reasoning": case.reasoning,
            "expected": dataclasses.asdict(case.expect),
            "query": query.canonical(),
            "result": result.model_dump(mode="json"),
            "z3": dataclasses.asdict(run),
            "lean": dataclasses.asdict(lean_run) if lean_run is not None else None,
            "lean_exclusion": case.lean_exclusion,
            "gold_differences": differences,
            "backend_differences": lean_diff,
            "replay_failures": replay_failures,
        })

    report = {
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "environment": {"python": platform.python_version(), "z3": z3_backend.version,
                        "lean": lean_backend.version if lean_backend else None},
        "query_manifest": query_hashes,
        "query_manifest_hash": content_hash(query_hashes),
        "counts": dict(counts),
        "failure_queries": failures,
        "lean_build_exit_code": build_code,
        "lean_build_log": build_log,
        "lean_wall_ms": lean_wall_ms,
        "wall_ms": (time.perf_counter() - started) * 1000,
        "tokens": 0,
        "rows": rows,
    }
    (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def test_m4_gold_and_replay(tmp_path):
    report = run_evidence(tmp_path, require_lean=False)
    counts = report["counts"]
    assert counts["gold_queries"] >= 40
    assert not report["failure_queries"], report["failure_queries"]
    assert counts["z3_sub_sat"] == counts["z3_sat_replays"]
    assert counts["z3_sub_unsat"] == counts["z3_unsat_core_replays"]
    assert counts["smt2_replays"] == counts["z3_sub_sat"] + counts["z3_sub_unsat"]


@pytest.mark.skipif(not available_lean(), reason="Lean 4 lake executable is unavailable")
def test_m4_lean_kernel_and_crosscheck(tmp_path):
    report = run_evidence(tmp_path)
    counts = report["counts"]
    assert report["lean_build_exit_code"] == 0
    assert not report["failure_queries"], report["failure_queries"]
    assert counts["lean_shared_queries"] >= 15
    assert counts["lean_theorems"] == counts["lean_zero_axiom_theorems"]


def test_m4_independent_target_and_hash():
    q = Q01.solver_query()
    result, _ = compare_with_run(dataclasses.replace(q, aligned_model_slots=()), Z3Backend(keep_smt2=False))
    assert result.disposition.value == "unknown"
    assert any(u.id == "binding:p" for u in result.unresolved)
    background = fact("circular", q.target.consequent).model_copy(update={"evidence": q.target.evidence})
    result, _ = compare_with_run(dataclasses.replace(q, facts=(background,)), Z3Backend(keep_smt2=False))
    assert result.disposition.value == "unsupported"
    assert q.query_hash != dataclasses.replace(q, timeout_ms=50).query_hash
    assert q.query_hash != dataclasses.replace(q, snapshot=SNAPSHOT.model_copy(update={"revision": 2})).query_hash


def test_m4_rational_without_discretization():
    query = dataclasses.replace(Q43.solver_query(), rational_scales={})
    result, run = compare_with_run(query, Z3Backend(keep_smt2=False))
    assert result.disposition.value == "model_gap"
    value = Fraction(run.checks["counterexample"].witness["app:C_AMOUNT(var:p)"])
    assert 0 < value < 1


def test_m4_z3_real_timeout():
    """A pigeonhole query makes Z3 report a genuine machine timeout."""
    holes = 13
    keys = [[f"occupied_{pigeon}_{hole}" for hole in range(holes)] for pigeon in range(holes + 1)]
    occupied = [[apply(key, [], BOOL, EV) for key in pigeon_keys] for pigeon_keys in keys]
    at_least_one = [or_(*row) for row in occupied]
    at_most_one = [not_(and_(occupied[i][hole], occupied[j][hole]))
                   for hole in range(holes) for i in range(holes + 1) for j in range(i + 1, holes + 1)]
    pigeonhole = fact("pigeonhole", and_(*at_least_one, *at_most_one))
    concepts = tuple(_concept(key, key, ConceptKind.PREDICATE) for row in keys for key in row)
    q = Q03.solver_query()
    query = dataclasses.replace(q, timeout_ms=1, facts=(pigeonhole,),
                                snapshot=SNAPSHOT.model_copy(update={"concepts": SNAPSHOT.concepts + concepts}))
    result, run = compare_with_run(query, Z3Backend(keep_smt2=False))
    assert run.checks["background"].status == "timeout", run.checks["background"].reason
    assert result.disposition.value == "unknown"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run_evidence(args.out)
    print(json.dumps({key: report[key] for key in (
        "environment", "query_manifest_hash", "counts", "failure_queries",
        "lean_build_exit_code", "lean_wall_ms", "wall_ms",
    )}, ensure_ascii=False, indent=2))
    sys.exit(bool(report["failure_queries"] or report["lean_build_exit_code"] != 0))
