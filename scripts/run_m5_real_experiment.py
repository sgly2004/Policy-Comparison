"""Prepare a private real-domain evaluation snapshot and blind review packet."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from policy_comparison.evaluation.realdomain import SEED, evaluate_frozen_ir, freeze_domain
from policy_comparison.hashing import hash_file

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO_ROOT / "data" / "第二轮-智网" / "解析与抽取结果"
PRIVATE_OUTPUT = REPO_ROOT / "artifacts" / "local"


def write_frozen(path: Path, payload: str) -> None:
    """Refuse to overwrite an existing freeze with a different input/split."""
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise ValueError("existing freeze differs. Choose a new private output directory")
        return
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=PRIVATE_OUTPUT / "m5" / "real-domain")
    parser.add_argument("--sample-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--typed-ir", type=Path, help="local frozen bundle with registry and Norms")
    parser.add_argument("--timeout-ms", type=int, default=5000)
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    if not out_dir.is_relative_to(PRIVATE_OUTPUT.resolve()):
        parser.error("--out-dir must be within the gitignored artifacts/local directory")
    if args.sample_size < 30:
        parser.error("--sample-size must be at least 30")
    if args.timeout_ms < 1:
        parser.error("--timeout-ms must be positive")
    if not args.root.is_dir():
        parser.error("local input directory is missing")

    started = time.perf_counter()
    os.umask(0o077)
    evidence, packet = freeze_domain(args.root, sample_size=args.sample_size, seed=args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_frozen(out_dir / "freeze.json", json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    write_frozen(
        out_dir / "blind-review.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in packet),
    )
    historical = evidence["historical"]
    independent = evidence["independent"]
    summary = {
        "stage": "freeze_only",
        "freeze_sha256": evidence["freeze_sha256"],
        "corpus": evidence["corpus"],
        "historical": {
            key: value for key, value in historical.items()
            if key not in {"historical_internal_only_absent_from_old_query_ids", "cases"}
        },
        "historical_internal_only_absent_from_old_queries": len(
            historical["historical_internal_only_absent_from_old_query_ids"]
        ),
        "independent": {
            key: value for key, value in independent.items()
            if key not in {
                "test_document_ids", "development_document_ids", "requirements_input_hashes", "targets",
            }
        },
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        "model_tokens": 0,
        "typed_evaluation": {
            "status": "BLOCKED",
            "attempted_targets": 0,
            "frozen_targets": len(packet),
            "missing": [
                "source-backed typed IR bundle",
                "validated organization facts and documented domain completeness",
                "independent human review",
            ],
        },
    }
    if args.typed_ir:
        bundle = json.loads(args.typed_ir.read_text(encoding="utf-8"))
        ir_report = evaluate_frozen_ir(
            args.root, evidence, bundle,
            artifact_dir=out_dir / "solver", timeout_ms=args.timeout_ms,
        )
        ir_report["bundle_sha256"] = hash_file(str(args.typed_ir))
        (out_dir / "typed-evaluation.json").write_text(
            json.dumps(ir_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        summary["stage"] = "typed_ir_diagnostics"
        summary["typed_evaluation"]["attempted_targets"] = ir_report["targets_with_solver_attempts"]
        summary["typed_evaluation"]["missing"].remove("source-backed typed IR bundle")
        summary["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if len(packet) == args.sample_size and not evidence["failed_backlinks"] and not evidence["import_issues"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
