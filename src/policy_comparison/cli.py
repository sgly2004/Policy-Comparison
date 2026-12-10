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

from . import __version__
from .hashing import canonical_json
from .ingestion import AtomsGlmAdapter, load_items_jsonl
from .schemas import Item
from .storage import Store, write_jsonl


def _print_json(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True))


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
    from .schemas import RegistrySnapshot

    items, report = load_items_jsonl(Path(args.input))
    snapshot = RegistrySnapshot.model_validate_json(Path(args.registry).read_text(encoding="utf-8"))

    backends = build_pipechina_backends()
    backend = None
    if args.backend:
        if args.backend not in backends:
            print(
                json.dumps(
                    {
                        "error": "backend unavailable",
                        "requested": args.backend,
                        "available": sorted(backends),
                    },
                    ensure_ascii=False,
                )
            )
            return 3
        backend = backends[args.backend]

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
            contexts=None,
            backend=backend,
            mode=mode,
        )
        entry["compile"] = pipeline.to_dict()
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

        if args.review and backend is not None and compile_result is not None:
            outcome = run_review(item, compile_result, backend)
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
        "items": len(items),
        "item_issues": len(report.issues),
        "accepted_rules": accepted,
        "rejected_rules": rejected,
        "unresolved": unresolved_total,
        "results": results,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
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


def build_parser() -> argparse.ArgumentParser:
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
    p.add_argument("--backend", help="model backend (pipechina-glm / pipechina-deepseek)")
    p.add_argument("--review", action="store_true", help="run the independent reviewer")
    p.set_defaults(func=cmd_compile)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
