"""Audit deterministic extraction of the whole locally authorized Item corpus."""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections import Counter
from pathlib import Path
from typing import Sequence

from ..hashing import content_hash
from ..ingestion import AtomsGlmAdapter
from .extract import extract_mentions


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atoms-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    # These outputs contain raw snippets and can only live in the local tree.
    if not args.out.resolve().is_relative_to(Path("artifacts/local").resolve()):
        parser.error("--out must be below artifacts/local for enterprise source records")

    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    report = AtomsGlmAdapter(args.atoms_root).import_items()
    items = report.items
    proposals, extraction = extract_mentions(items, report=True)
    by_id = {item.id: item for item in items}
    anchored = sum(
        by_id[p.item_id].text[p.span.start:p.span.end] == p.surface for p in proposals
    )
    summary = {
        "elapsed_seconds": time.perf_counter() - started,
        "items": len(items),
        "adapter_issues": len(report.issues),
        "documents": len({item.doc_id for item in items}),
        "items_with_mentions": extraction.items_with_mentions,
        "items_unresolved": extraction.items_unresolved,
        "items_accounted": len(extraction.per_item),
        "proposals": len(proposals),
        "exact_source_spans": anchored,
        "with_definitions": sum(bool(p.definition) for p in proposals),
        "with_scope": sum(bool(p.scope) for p in proposals),
        "with_signature": sum(bool(p.signature) for p in proposals),
        "proposals_with_unresolved": sum(bool(p.unresolved) for p in proposals),
        "kind_counts": dict(Counter(p.kind.value for p in proposals)),
        "data_sha256": content_hash(sorted((item.id, item.content_hash) for item in items)),
        "python": platform.python_version(),
        "backend": "deterministic_rule_extractor",
        "model": None,
        "tokens": 0,
    }
    exit_code = int(bool(report.issues) or anchored != len(proposals))
    summary["exit_code"] = exit_code
    with (args.out / "real_extract_items.jsonl").open("w", encoding="utf-8") as output:
        for entry in extraction.per_item:
            output.write(entry.model_dump_json() + "\n")
    summary_json = json.dumps(summary, indent=2) + "\n"
    (args.out / "real_extract_metrics.json").write_text(summary_json, encoding="utf-8")
    print(summary_json, end="")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
