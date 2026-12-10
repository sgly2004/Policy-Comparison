"""Command line interface of the ontology module (Issue #2 / M1).

The root CLI (policy_comparison.cli) owns the parser and calls
register_cli(subparsers); this module only adds the two subcommands of the
contract:

* build-ontology -- batch construction of the registry,
* update         -- incremental maintenance of the registry.

Outputs (all JSON, machine readable):

* the registry snapshot (concepts, mentions, relations, snapshot hash),
* the candidate decisions (one row per judged candidate pair),
* the change log (what was created, merged, split, deprecated or invalidated).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from ..ingestion import AtomsGlmAdapter, load_items_jsonl
from ..storage import write_jsonl
from .classify import DeterministicJudge, LLMJudge
from .extract import LLMExtractor, RuleExtractor
from .llm import GatewayClient, GatewayUnavailable
from .matcher import RecallChannel
from .pipeline import OntologyBuilder
from .registry import RegistryStore

CHANNEL_CHOICES = {channel.value: channel for channel in (*RecallChannel.hybrid(), RecallChannel.DEFINITION)}


def _print_json(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True))


def _load_items(args: argparse.Namespace):
    if getattr(args, "atoms_root", None):
        adapter = AtomsGlmAdapter(Path(args.atoms_root))
        if getattr(args, "scope", None):
            wanted = set(args.scope)
            adapter = AtomsGlmAdapter(
                Path(args.atoms_root),
                doc_filter=lambda d: d.get("id") in wanted,
            )
        report = adapter.import_items()
        return report.items, report.to_dict()
    if not getattr(args, "input", None):
        return [], {"accepted_items": 0, "failed_items": 0}
    loaded, rep = load_items_jsonl(Path(args.input))
    return loaded, {
        "source": str(args.input),
        "accepted_items": len(loaded),
        "failed_items": len(rep.issues),
    }


def _make_judge(args: argparse.Namespace):
    if getattr(args, "judge", "deterministic") == "llm":
        client = GatewayClient(provider=getattr(args, "provider", "glm"))
        if not client.available:
            raise GatewayUnavailable(
                "the LLM judge was requested but no gateway key is present in the "
                "environment"
            )
        return LLMJudge(client)
    return DeterministicJudge()


def _make_extractor(args: argparse.Namespace):
    if getattr(args, "judge", "deterministic") == "llm":
        client = GatewayClient(provider=getattr(args, "provider", "glm"))
        return LLMExtractor(client)
    return RuleExtractor()


def _write(path: Optional[str], payload) -> None:
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def cmd_build_ontology(args: argparse.Namespace) -> int:
    """Batch construction of the concept registry."""
    items, summary = _load_items(args)
    channels = None
    if getattr(args, "channels", None):
        channels = [CHANNEL_CHOICES[c] for c in args.channels]
    builder = OntologyBuilder(
        judge=_make_judge(args),
        extractor=_make_extractor(args),
        channels=channels,
        k=int(getattr(args, "candidates", 20)),
        merge_mode=getattr(args, "merge_mode", "checked"),
    )
    if summary.get("failed_items"):
        raise ValueError(f"{summary['failed_items']} invalid Item records")
    result = builder.build(items)
    snapshot = result.snapshot

    snapshot_payload = {
        "revision": snapshot.revision,
        "snapshot_hash": snapshot.snapshot_hash,
        "concepts": [c.model_dump(mode="json") for c in snapshot.concepts],
        "mentions": [m.model_dump(mode="json") for m in snapshot.mentions],
        "relations": [r.model_dump(mode="json") for r in snapshot.relations],
        "facts": [f.model_dump(mode="json") for f in snapshot.facts],
    }
    decisions_payload = [d.to_dict() for d in result.decisions]
    changelog_payload = {
        "revision": snapshot.revision,
        "snapshot_hash": snapshot.snapshot_hash,
        "summary": result.delta.summary(),
        "log": list(result.delta.log),
        "issues": [i.model_dump(mode="json") for i in result.delta.issues],
        "redirects": [list(r) for r in result.delta.redirects],
        "splits": [s.model_dump(mode="json") for s in result.delta.split],
        "pending": [
            {
                "id": p.id,
                "type": p.type.value,
                "lhs": p.lhs,
                "rhs": p.rhs,
                "grounds": p.grounds,
            }
            for p in result.pending
        ],
        "extraction": (
            result.extraction.model_dump(mode="json")
            if result.extraction is not None
            else {}
        ),
        "timing": result.timing,
    }

    if getattr(args, "store", None):
        with RegistryStore(Path(args.store)) as store:
            digest = store.save_snapshot(snapshot, delta=result.delta)
            changelog_payload["stored_snapshot_hash"] = digest
            changelog_payload["revisions"] = store.revisions()
    if getattr(args, "out", None):
        _write(args.out, snapshot_payload)
    if getattr(args, "decisions", None):
        _write(args.decisions, decisions_payload)
    if getattr(args, "changelog", None):
        _write(args.changelog, changelog_payload)

    out = {
        "items": summary.get("accepted_items", len(items)),
        "concepts": len(snapshot.concepts),
        "mentions": len(snapshot.mentions),
        "relations": len(snapshot.relations),
        "decisions": len(decisions_payload),
        "snapshot_hash": snapshot.snapshot_hash,
        "revision": snapshot.revision,
        "delta": result.delta.summary(),
        "issues": len(result.delta.issues),
        "extraction": {
            "items_seen": result.extraction.items_seen if result.extraction else 0,
            "items_with_mentions": (
                result.extraction.items_with_mentions if result.extraction else 0
            ),
            "items_unresolved": (
                result.extraction.items_unresolved if result.extraction else 0
            ),
        },
        "timing": result.timing,
    }
    _print_json(out)
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    """Incremental maintenance of the concept registry."""
    store_path = Path(args.store)
    with RegistryStore(store_path) as store:
        snapshot = store.load_snapshot()
        changed, summary = _load_items(args)
        if summary.get("failed_items"):
            raise ValueError(f"{summary['failed_items']} invalid Item records")
        deleted = list(getattr(args, "deleted", []) or [])
        builder = OntologyBuilder(
            judge=_make_judge(args),
            extractor=_make_extractor(args),
            channels=None,
            k=int(getattr(args, "candidates", 20)),
            merge_mode=getattr(args, "merge_mode", "checked"),
        )
        result = builder.update(snapshot, changed, deleted)
        new_snapshot = result.snapshot
        digest = store.save_snapshot(new_snapshot, delta=result.delta)

    snapshot_payload = {
        "revision": new_snapshot.revision,
        "snapshot_hash": new_snapshot.snapshot_hash,
        "concepts": [c.model_dump(mode="json") for c in new_snapshot.concepts],
        "mentions": [m.model_dump(mode="json") for m in new_snapshot.mentions],
        "relations": [r.model_dump(mode="json") for r in new_snapshot.relations],
        "facts": [f.model_dump(mode="json") for f in new_snapshot.facts],
    }
    changelog_payload = {
        "revision": new_snapshot.revision,
        "snapshot_hash": new_snapshot.snapshot_hash,
        "stored_snapshot_hash": digest,
        "summary": result.delta.summary(),
        "log": list(result.delta.log),
        "issues": [i.model_dump(mode="json") for i in result.delta.issues],
        "redirects": [list(r) for r in result.delta.redirects],
        "splits": [s.model_dump(mode="json") for s in result.delta.split],
        "invalidated_relations": list(result.delta.invalidated_relations),
        "deprecated": list(result.delta.deprecated),
        "pending": [
            {
                "id": p.id,
                "type": p.type.value,
                "lhs": p.lhs,
                "rhs": p.rhs,
                "grounds": p.grounds,
            }
            for p in result.pending
        ],
        "timing": result.timing,
    }
    if getattr(args, "out", None):
        _write(args.out, snapshot_payload)
    if getattr(args, "decisions", None):
        _write(args.decisions, [d.to_dict() for d in result.decisions])
    if getattr(args, "changelog", None):
        _write(args.changelog, changelog_payload)

    _print_json(
        {
            "previous_revision": snapshot.revision,
            "revision": new_snapshot.revision,
            "snapshot_hash": new_snapshot.snapshot_hash,
            "changed_items": len(changed),
            "deleted_items": len(deleted),
            "delta": result.delta.summary(),
            "timing": result.timing,
        }
    )
    return 0


def register_cli(subparsers) -> None:
    """Add the ontology subcommands to the root parser."""
    p = subparsers.add_parser(
        "build-ontology", help="build the business concept registry"
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="Item List JSONL")
    source.add_argument("--atoms-root", help="root of an atoms-glm extraction")
    p.add_argument("--scope", nargs="*", help="explicit document id scope")
    p.add_argument("--store", help="SQLite store of the registry")
    p.add_argument("--out", help="write the registry snapshot as JSON")
    p.add_argument("--decisions", help="write the candidate decisions as JSON")
    p.add_argument("--changelog", help="write the change log as JSON")
    p.add_argument(
        "--judge",
        choices=["deterministic", "llm"],
        default="deterministic",
        help="relation judge",
    )
    p.add_argument(
        "--provider", choices=["glm", "deepseek"], default="glm", help="gateway model"
    )
    p.add_argument(
        "--channels",
        nargs="*",
        choices=sorted(CHANNEL_CHOICES),
        help="recall channels (default: all)",
    )
    p.add_argument("--candidates", type=int, default=20, help="candidates per mention")
    p.add_argument(
        "--merge-mode",
        choices=["checked", "pairwise"],
        default="checked",
        help="checked = global repair (arm D), pairwise = no repair (arm C)",
    )
    p.set_defaults(func=cmd_build_ontology)

    p = subparsers.add_parser(
        "update", help="apply changed items to the concept registry"
    )
    p.add_argument("--store", required=True, help="SQLite store of the registry")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--input", help="changed Item List JSONL")
    source.add_argument("--atoms-root", help="root of an atoms-glm extraction")
    p.add_argument("--scope", nargs="*", help="explicit document id scope")
    p.add_argument("--deleted", nargs="*", help="ids of the deleted items")
    p.add_argument("--out", help="write the registry snapshot as JSON")
    p.add_argument("--decisions", help="write the candidate decisions as JSON")
    p.add_argument("--changelog", help="write the change log as JSON")
    p.add_argument(
        "--judge",
        choices=["deterministic", "llm"],
        default="deterministic",
        help="relation judge",
    )
    p.add_argument(
        "--provider", choices=["glm", "deepseek"], default="glm", help="gateway model"
    )
    p.add_argument("--candidates", type=int, default=20, help="candidates per mention")
    p.add_argument(
        "--merge-mode",
        choices=["checked", "pairwise"],
        default="checked",
    )
    p.set_defaults(func=cmd_update)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="policy-comparison-ontology")
    register_cli(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (GatewayUnavailable, OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
