"""Command line interface (Doc/03: validate-items, build-ontology, compile,
index, check, update, evaluate).

Each subcommand writes JSONL / JSON output and structured errors, records the
version of every artefact, and needs no API key for deterministic paths.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from pydantic import BaseModel, ConfigDict, ValidationError

from . import __version__
from .hashing import snapshot_hash
from .ingestion import AtomsGlmAdapter, load_items_jsonl
from .schemas import Fact, Item, ModelBounds, Norm, RegistrySnapshot, Side
from .storage import Store, write_jsonl


def _print_json(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True))


def _output_json(payload: dict, destination: str | None) -> None:
    if destination:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        _print_json(payload)


def cmd_validate_items(args: argparse.Namespace) -> int:
    """Validate an Item List and report the import outcome."""
    items = []
    issues = []
    document_texts: dict[str, str] = {}
    if args.atoms_root:
        adapter = AtomsGlmAdapter(Path(args.atoms_root))
        if args.scope:
            wanted = set(args.scope)
            adapter = AtomsGlmAdapter(
                Path(args.atoms_root),
                doc_filter=lambda d: d.get("id") in wanted,
            )
        report = adapter.import_items()
        items = report.items
        issues = list(report.issues)
        document_texts = report.document_texts
        summary = report.to_dict()
    else:
        loaded, rep = load_items_jsonl(Path(args.input))
        items = loaded
        issues = list(rep.issues)
        summary = {
            "source": str(args.input),
            "accepted_items": len(items),
            "failed_items": len(issues),
        }

    # Backlink verification: every accepted item must resolve back to the
    # source document text it claims to come from.
    anchored = 0
    backlink_failures = []
    for item in items:
        doc_text = document_texts.get(item.doc_id)
        if doc_text is None:
            backlink_failures.append(
                {"item_id": item.id, "error": "no source document text available"}
            )
            continue
        ok, detail = item.verify_backlink(doc_text)
        if ok:
            anchored += 1
        else:
            backlink_failures.append({"item_id": item.id, "error": detail})

    if args.store:
        with Store(Path(args.store)) as st:
            st.put_items(items)
            summary["stored_items"] = st.item_count()

    if args.out:
        write_jsonl(Path(args.out), items)

    summary.update(
        {
            "items": len(items),
            "anchored_items": anchored,
            "backlink_failures": len(backlink_failures),
            "issues": len(issues),
            "issue_codes": sorted({i.code.value for i in issues}),
            "version": __version__,
        }
    )
    if backlink_failures:
        summary["backlink_failure_samples"] = backlink_failures[:10]
    _print_json(summary)
    if issues and args.strict:
        return 2
    return 0


def cmd_export_schema(args: argparse.Namespace) -> int:
    """Export the JSON Schema of every shared contract type."""
    from pydantic import TypeAdapter

    from . import schemas

    names = [
        "Item",
        "Concept",
        "Mention",
        "Relation",
        "Fact",
        "Norm",
        "CheckResult",
        "RegistrySnapshot",
    ]
    out = {}
    for name in names:
        model = getattr(schemas, name)
        out[name] = model.model_json_schema()
    # Expr is a discriminated union alias, not a model: it needs an adapter.
    out["Expr"] = TypeAdapter(schemas.Expr).json_schema()
    payload = {"version": __version__, "schemas": out}
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        _print_json({"written": str(args.out), "types": names})
    else:
        print(text)
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    """把 Item 编译成版本化 typed IR，并可选运行独立审查。

    输出包含: 每条 Item 的原始规则、审查结论与修订链、绑定、未决项、
    新概念提议，以及可复现的模型与提示词版本。
    """
    from .compiler.backends import build_pipechina_backends
    from .compiler.pipeline import MODE_FREE, MODE_REGISTRY, compile_item
    from .compiler.review import run_review
    from .compiler.render import render_norm
    items, report = load_items_jsonl(Path(args.input))
    snapshot = RegistrySnapshot.model_validate_json(Path(args.registry).read_text(encoding="utf-8"))

    backends = build_pipechina_backends()
    compile_name = args.backend
    review_name = args.review_backend or (
        "pipechina-deepseek" if compile_name == "pipechina-glm" else "pipechina-glm"
    )
    if args.review and review_name == compile_name:
        _print_json({"error": "compiler and reviewer must use different backends"})
        return 2
    for name in (compile_name, review_name) if args.review else (compile_name,):
        if name not in backends:
            _print_json({"error": "backend unavailable", "requested": name, "available": sorted(backends)})
            return 3
    backend = backends[compile_name]

    mode = MODE_FREE if args.mode == "free" else MODE_REGISTRY
    results = []
    accepted = 0
    rejected = 0
    unresolved_total = 0
    for item in items:
        entry: dict = {"item_id": item.id, "text": item.text}
        pipeline = compile_item(
            item,
            snapshot,
            contexts=(item.context,) if item.context else (),
            backend=backend,
            mode=mode,
        )
        entry["compile"] = {**pipeline.to_dict(), "raw_output": pipeline.raw_output}
        compile_result = pipeline.compile_result
        rules = list(compile_result.rules) if compile_result else []
        entry["original_rules"] = [
            {
                "rule": r.model_dump(mode="json"),
                "rendered": render_norm(r),
            }
            for r in rules
        ]
        accepted += len(rules)
        rejected += len(compile_result.rejected) if compile_result else 0
        unresolved_total += len(compile_result.unresolved) if compile_result else 0

        if args.review and compile_result is not None:
            outcome = run_review(item, compile_result, backends[review_name])
            entry["review"] = outcome.to_dict()
            entry["revised_rules"] = [
                {
                    "rule": r.model_dump(mode="json"),
                    "rendered": render_norm(r),
                }
                for r in outcome.revised_rules
            ]
        results.append(entry)

    payload = {
        "version": __version__,
        "mode": mode,
        "backend": args.backend,
        "review_backend": review_name if args.review else None,
        "registry_hash": snapshot_hash(snapshot),
        "items": len(items),
        "item_issues": len(report.issues),
        "accepted_rules": accepted,
        "rejected_rules": rejected,
        "unresolved": unresolved_total,
        "results": results,
    }
    if args.out:
        _output_json(payload, args.out)
    _print_json(
        {
            "version": __version__,
            "mode": mode,
            "items": len(items),
            "accepted_rules": accepted,
            "rejected_rules": rejected,
            "unresolved": unresolved_total,
            "written": str(args.out) if args.out else None,
        }
    )
    return 0


class _CheckInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    target: Norm
    rules: tuple[Norm, ...] = ()
    facts: tuple[Fact, ...] | None = None
    bounds: ModelBounds = ModelBounds()
    background_complete: bool = False
    missing_facts: tuple[str, ...] = ()
    slice_complete: bool = False
    protective_permission: bool = False
    mandatory_transposition: bool = False
    carrier_set_complete: bool = False
    verified_priority_refs: tuple[str, ...] = ()
    aligned_model_slots: tuple[str, ...] = ()
    rational_scales: dict[str, int] = {}


def cmd_check(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from .solver import LeanBackend, SolverQuery, Z3Backend, compare_with_run

    entry = _CheckInput.model_validate_json(Path(args.input).read_text(encoding="utf-8"))
    snapshot = RegistrySnapshot.model_validate_json(Path(args.registry).read_text(encoding="utf-8"))
    if entry.target.side is not Side.EXTERNAL or any(rule.side is not Side.INTERNAL for rule in entry.rules):
        raise ValueError("check requires an external target and internal rules")
    if args.timeout_ms <= 0:
        raise ValueError("timeout must be positive")
    fields = {name: getattr(entry, name) for name in type(entry).model_fields if name not in {"id", "facts"}}
    query = SolverQuery(
        query_id=entry.id or entry.target.rule_id,
        facts=snapshot.facts if entry.facts is None else entry.facts,
        snapshot=snapshot,
        timeout_ms=args.timeout_ms,
        **fields,
    )
    artifact_dir = Path(args.artifacts) if args.artifacts else None
    backend = (
        Z3Backend(artifact_dir=artifact_dir)
        if args.backend == "z3"
        else LeanBackend(work_dir=artifact_dir, timeout_s=args.timeout_ms / 1000)
    )
    result, run = compare_with_run(query, backend)
    _output_json({**result.model_dump(mode="json"), "run": asdict(run) if run else None}, args.out)
    return 0


class _IndexInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    snapshot: RegistrySnapshot
    rules: tuple[Norm, ...]
    # The items the rules were compiled from. They carry the explicit
    # cross-document references (Item.references), which the dependency index
    # needs in order to build the rule-level reference edges (Doc/03).
    items: tuple[Item, ...] = ()


def _load_index(path: str):
    from .indexing import DependencyIndex

    source = _IndexInput.model_validate_json(Path(path).read_text(encoding="utf-8"))
    if len({rule.rule_id for rule in source.rules}) != len(source.rules):
        raise ValueError("duplicate rule IDs in index input")
    return source, DependencyIndex.build(
        source.snapshot, source.rules, items=list(source.items)
    )


def _slice_payload(source, index, target, max_rules=None) -> dict:
    """切片的报告; 闭包未被证明完整时同时给出回退到完整小域的规则集。

    Doc/03: 没有充分的 completeness 证据时, 要么回退完整小域, 要么标记 unknown。
    这里两者都给出: 回退集合让调用方能继续算, 完整性未证实仍写在报告里, 
    调用方据此把结论降级为 unknown。
    """
    from .indexing import get_slice

    result = get_slice(target, index, max_rules=max_rules)
    payload = result.to_dict()
    if result.completeness != "complete":
        payload["fallback_rule_ids"] = [rule.rule_id for rule in source.rules]
        payload["fallback_reason"] = result.completeness
    return payload


def cmd_index(args: argparse.Namespace) -> int:
    from .indexing import check_domain_consistency, get_slice

    source, index = _load_index(args.input)
    targets = {rule.rule_id: rule for rule in source.rules if rule.side is Side.EXTERNAL}
    if args.target and args.target not in targets:
        raise ValueError(f"external target not found: {args.target}")
    selected = (targets[args.target],) if args.target else targets.values()
    consistency = check_domain_consistency(source.rules, index, source.snapshot.facts)
    _output_json(
        {
            "snapshot_hash": snapshot_hash(source.snapshot),
            "index": index.stats(),
            "consistency": consistency.to_dict(),
            "slices": [_slice_payload(source, index, target, args.max_rules) for target in selected],
        },
        args.out,
    )
    return 0


def cmd_update_index(args: argparse.Namespace) -> int:
    from .indexing import check_domain_consistency, compute_update_impact, diff_snapshots

    before, old_index = _load_index(args.before)
    after, new_index = _load_index(args.after)
    changes = diff_snapshots(before.snapshot, after.snapshot, before.rules, after.rules)
    targets = tuple(rule for rule in after.rules if rule.side is Side.EXTERNAL)
    previous = tuple(rule for rule in before.rules if rule.side is Side.EXTERNAL)
    impact = compute_update_impact(old_index, new_index, changes, targets, previous_targets=previous)
    old_domain = check_domain_consistency(before.rules, old_index, before.snapshot.facts)
    new_domain = check_domain_consistency(after.rules, new_index, after.snapshot.facts)
    _output_json(
        {
            "before_hash": snapshot_hash(before.snapshot),
            "after_hash": snapshot_hash(after.snapshot),
            "changes": changes.to_dict(),
            "impact": impact.to_dict(),
            "domain_before": old_domain.to_dict(),
            "domain_after": new_domain.to_dict(),
            "requires_global_recheck": old_domain.status != "sat" or new_domain.status != "sat",
            "index_before": old_index.stats(),
            "index_after": new_index.stats(),
        },
        args.out,
    )
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Evaluate a query set against internal rules and report metrics.

    The input is a JSONL file with one query per line:

        {"id": "...", "target": <Norm JSON>, "rules": [<Norm JSON>, ...],
         "facts": [<Fact JSON>, ...], "expected": {"disposition": "..."}}

    Output is a JSONL file with one prediction per line plus a metrics
    summary on stdout. Nothing is filtered: unknown, unsupported and
    rejected queries stay in the denominator.
    """
    from .evaluation.classify import CompareOutcome
    from .evaluation.metrics import score_reports
    from .evaluation.protocol import CompareProtocol
    from .evaluation.runner import QueryResult, QuerySpec, evaluate_queries
    from .schemas import Disposition, SolverStatus

    snapshot = RegistrySnapshot.model_validate_json(
        Path(args.registry).read_text(encoding="utf-8")
    ) if args.registry else None
    protocol = CompareProtocol(timeout_ms=args.timeout_ms)
    results = []
    issues = []
    for line_no, line in enumerate(Path(args.input).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        payload = {}
        try:
            payload = json.loads(line)
            target = Norm.model_validate(payload["target"])
            rules = tuple(Norm.model_validate(r) for r in payload.get("rules", ()))
            facts = tuple(Fact.model_validate(f) for f in payload.get("facts", ()))
            spec = QuerySpec(
                id=str(payload.get("id", f"line{line_no}")),
                t_code=str(payload.get("t_code", "")),
                title=str(payload.get("title", "")),
                target=target,
                rules=rules,
                facts=facts,
                expected=dict(payload.get("expected", {})),
                notes=str(payload.get("notes", "")),
                unresolved=tuple(payload.get("unresolved", ())),
            )
            if snapshot is None:
                results.extend(evaluate_queries((spec,), protocol))
            else:
                keyed = {name: payload[name] for name in _CheckInput.model_fields if name in payload}
                results.append(_evaluate_typed(spec, _CheckInput.model_validate(keyed), snapshot, args.timeout_ms))
        except (KeyError, TypeError, ValueError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            issues.append({"line": line_no, "error": error})
            record = payload if isinstance(payload, dict) else {}
            expected = record.get("expected")
            query_id = str(record.get("id", f"line{line_no}"))
            results.append(QueryResult(
                spec_id=query_id,
                t_code="",
                title="",
                outcome=CompareOutcome(query_id, Disposition.UNKNOWN, SolverStatus.UNKNOWN, reason=error),
                expected=expected if isinstance(expected, dict) else {},
                protocol=None,
                error=error,
                details={"input_line": line_no},
            ))
    report = score_reports(results, group=args.group or "evaluate")

    if args.out:
        rows = [r.to_dict() for r in results]
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows)
            + "\n",
            encoding="utf-8",
        )

    summary = report.to_dict()
    summary["input_issues"] = len(issues)
    summary["version"] = __version__
    summary["written"] = str(args.out) if args.out else None
    if issues:
        summary["issue_samples"] = issues[:10]
    _print_json(summary)
    return 2 if issues else 0


def _evaluate_typed(spec, entry: _CheckInput, snapshot: RegistrySnapshot, timeout_ms: int):
    from .evaluation.classify import CompareOutcome
    from .evaluation.runner import QueryResult
    from .indexing import DependencyIndex, get_slice
    from .solver import SolverQuery, Z3Backend, compare_with_run

    if entry.target.side is not Side.EXTERNAL or any(rule.side is not Side.INTERNAL for rule in entry.rules):
        raise ValueError("evaluate requires an external target and internal rules")
    facts = snapshot.facts if entry.facts is None else entry.facts
    index = DependencyIndex.build(snapshot, entry.rules, facts)
    sliced = get_slice(entry.target, index)
    # A fixed rule set is checked in full so unrelated contradictions can surface.
    # The dependency report identifies the slice and preserves the fallback rationale.
    fields = {name: getattr(entry, name) for name in type(entry).model_fields if name not in {"id", "facts"}}
    query = SolverQuery(query_id=spec.id, facts=facts, snapshot=snapshot, timeout_ms=timeout_ms, **fields)
    result, _ = compare_with_run(query, Z3Backend())
    reason = result.applicability.reason
    outcome = CompareOutcome(
        target_id=result.target_id,
        disposition=result.disposition,
        solver_status=result.solver_status,
        applicability=result.applicability.status,
        conflict=result.permission_conflict is not None,
        carrier_gap=result.carrier_gap is not None,
        witness=result.witness.assignments if result.witness else {},
        unresolved=tuple(u.reason for u in result.unresolved) + spec.unresolved,
        reason=reason,
        timing_ms=result.timing_ms,
    )
    if spec.unresolved:
        from .schemas import Disposition
        outcome.disposition = Disposition.UNKNOWN
    return QueryResult(
        spec_id=spec.id, t_code=spec.t_code, title=spec.title, outcome=outcome,
        expected=spec.expected, protocol=None, spec=spec,
        details={"check": result.model_dump(mode="json"), "slice": sliced.to_dict(), "solver_scope": "full"},
    )


def build_parser() -> argparse.ArgumentParser:
    from .ontology.cli import register_cli

    parser = argparse.ArgumentParser(
        prog="policy-comparison",
        description="External-regulation internalisation compiler and verifier",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate-items", help="validate an Item List")
    p.add_argument("--input", help="Item List JSONL")
    p.add_argument("--atoms-root", help="root of an atoms-glm extraction")
    p.add_argument("--scope", nargs="*", help="explicit document id scope")
    p.add_argument("--store", help="SQLite store to write into")
    p.add_argument("--out", help="write accepted items as JSONL")
    p.add_argument("--strict", action="store_true", help="exit non-zero on issues")
    p.set_defaults(func=cmd_validate_items)

    p = sub.add_parser("export-schema", help="export the shared JSON Schemas")
    p.add_argument("--out", help="destination file")
    p.set_defaults(func=cmd_export_schema)

    p = sub.add_parser("compile", help="compile an Item List into versioned typed IR")
    p.add_argument("--input", required=True, help="Item List JSONL")
    p.add_argument("--registry", required=True, help="RegistrySnapshot JSON")
    p.add_argument("--out", help="destination file for the versioned IR")
    p.add_argument("--mode", choices=["registry", "free"], default="registry")
    p.add_argument("--backend", default="pipechina-glm", help="model backend (pipechina-glm / pipechina-deepseek)")
    p.add_argument("--review", action="store_true", help="run the independent reviewer")
    p.add_argument("--review-backend", help="independent reviewer backend")
    p.set_defaults(func=cmd_compile)

    p = sub.add_parser("evaluate", help="evaluate a query set against internal rules")
    p.add_argument("--input", required=True, help="query JSONL (one query per line)")
    p.add_argument("--registry", help="use the typed M4 solver on this fixed RegistrySnapshot JSON")
    p.add_argument("--out", help="destination file for the per-query predictions")
    p.add_argument("--group", help="label used in the metrics report")
    p.add_argument("--timeout-ms", type=int, default=5000, help="solver timeout")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("check", help="verify an external norm on a fixed typed snapshot")
    p.add_argument("--input", required=True, help="JSON object with target, internal rules and optional facts")
    p.add_argument("--registry", required=True, help="RegistrySnapshot JSON")
    p.add_argument("--backend", choices=("z3", "lean"), default="z3")
    p.add_argument("--timeout-ms", type=int, default=10000)
    p.add_argument("--artifacts", help="directory for query or certificate files")
    p.add_argument("--out", help="destination for the result JSON")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("index", help="build a dependency index and report target slices")
    p.add_argument("--input", required=True, help="JSON object with snapshot and rules")
    p.add_argument("--target", help="external rule ID (default: all external rules)")
    p.add_argument("--max-rules", type=int, help="mark closure incomplete past this limit")
    p.add_argument("--out", help="destination for the index report")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("update-index", help="report dependency invalidations between indexed snapshots")
    p.add_argument("--before", required=True, help="old index input JSON")
    p.add_argument("--after", required=True, help="new index input JSON")
    p.add_argument("--out", help="destination for the invalidation report")
    p.set_defaults(func=cmd_update_index)

    register_cli(sub)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValidationError, ValueError) as exc:
        _print_json({"error": str(exc), "command": args.command})
        return 2


if __name__ == "__main__":
    sys.exit(main())
