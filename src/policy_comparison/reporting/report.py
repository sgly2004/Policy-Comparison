"""V2: the report and the review package.

The report is the human readable part of a run; the review packet is the
machine readable part that an external reviewer can read item by item.

The report contains:

* what was run: the frozen domain, the configuration, the models, the
  prompts, the solver and the source commit;
* what came out of every stage, with the counts and the denominators;
* the three snapshots, K0, Kf and Kfinal, and what changed between them;
* the results of the two verification tasks, including every unknown and
  every unsupported case;
* the diagnostics, the patches, the rejections and the unresolved
  questions;
* the candidate correspondence with the historical results.

Every business difference of the run carries no label.  The label of the
new results is pending; the external reviewer fills it in.
"""
from __future__ import annotations

import collections
import json
from typing import Any, Optional, Sequence

from ..core.records import (
    CheckResult,
    DiagnosticIssue,
    KnowledgeSnapshot,
    LocalBundle,
    OptimizationRound,
    Patch,
)


def _counter(values: Sequence) -> dict:
    counter = collections.Counter(str(v) for v in values)
    return dict(sorted(counter.items()))


def _snapshot_summary(snapshot: Optional[KnowledgeSnapshot]) -> dict:
    if snapshot is None:
        return {}
    merged = sum(1 for m in snapshot.local_to_canonical if m.status == "merged")
    unresolved = sum(1 for m in snapshot.local_to_canonical if m.status == "unresolved")
    return {
        "hash": snapshot.hash(),
        "revision": snapshot.revision,
        "parent_hash": snapshot.parent_hash,
        "canonical_symbols": len(snapshot.canonical_symbols),
        "local_symbols": len(snapshot.local_to_canonical),
        "merged": merged,
        "unresolved_mappings": unresolved,
        "definitions": len(snapshot.definitions),
        "relations": len(snapshot.relations),
        "pending_semantics": len(snapshot.pending_semantics),
        "i_norms": len(snapshot.i_norms),
        "e_norms": len(snapshot.e_norms),
        "b_facts": len(snapshot.b_facts),
    }


def _bundle_summary(bundles: Sequence[LocalBundle]) -> dict:
    return {
        "bundles": len(bundles),
        "status": _counter([b.status for b in bundles]),
        "concepts": sum(len(b.concepts) for b in bundles),
        "rules": sum(len(b.rules) for b in bundles),
        "unresolved": sum(len(b.unresolved) for b in bundles),
    }


def build_report(
    *,
    config: Any,
    store: Any,
    domain: Any,
    clauses: Sequence,
    bundles_a: Sequence,
    bundles_b: Sequence,
    k0: Optional[KnowledgeSnapshot],
    kf: Optional[KnowledgeSnapshot],
    kfinal: Optional[KnowledgeSnapshot],
    equivalence: Sequence,
    compliance: Sequence,
    issues: Sequence,
    patches: Sequence,
    rounds: Sequence,
    equivalence_f0: Sequence = (),
    equivalence_ff: Sequence = (),
    compliance_c0: Sequence = (),
    compliance_cfinal: Sequence = (),
    sensitivity: Sequence = (),
    correspondence: Optional[dict] = None,
) -> dict:
    """Build the report of a run."""
    clauses_by_id = {clause.item_id: clause for clause in clauses}
    summary = {
        "run_id": store.run_id() if store else "",
        "domain": domain.title if domain else "",
        "items": domain.n_total if domain else 0,
        "internal_items": domain.n_internal if domain else 0,
        "external_items": domain.n_external if domain else 0,
        "formalization": {
            "role_a": _bundle_summary(bundles_a),
            "role_b": _bundle_summary(bundles_b),
        },
        "snapshots": {
            "K0": _snapshot_summary(k0),
            "Kf": _snapshot_summary(kf),
            "Kfinal": _snapshot_summary(kfinal),
        },
        "equivalence": {
            "total": len(equivalence),
            "status": _counter([r.status for r in equivalence]),
            "disposition": _counter([r.disposition for r in equivalence]),
        },
        "compliance": {
            "total": len(compliance),
            "status": _counter([r.status for r in compliance]),
            "disposition": _counter([r.disposition for r in compliance]),
        },
        # The four checkpoints of the contract: F0 is the equivalence on
        # K0, Ff the equivalence on Kf, C0 the compliance on Kf and
        # Cfinal the compliance on Kfinal.
        "checkpoints": {
            "F0": {
                "total": len(equivalence_f0),
                "status": _counter([r.status for r in equivalence_f0]),
                "disposition": _counter([r.disposition for r in equivalence_f0]),
            },
            "Ff": {
                "total": len(equivalence_ff),
                "status": _counter([r.status for r in equivalence_ff]),
                "disposition": _counter([r.disposition for r in equivalence_ff]),
            },
            "C0": {
                "total": len(compliance_c0),
                "status": _counter([r.status for r in compliance_c0]),
                "disposition": _counter([r.disposition for r in compliance_c0]),
            },
            "Cfinal": {
                "total": len(compliance_cfinal),
                "status": _counter([r.status for r in compliance_cfinal]),
                "disposition": _counter([r.disposition for r in compliance_cfinal]),
            },
        },
        "sensitivity": {
            "total": len(sensitivity),
            "status": _counter([o.get("status", "") for o in sensitivity]),
        },
        "diagnostics": {
            "total": len(issues),
            "kind": _counter([i.kind for i in issues]),
            "phase": _counter([i.phase for i in issues]),
        },
        "patches": {
            "total": len(patches),
            "status": _counter([p.status for p in patches]),
        },
        "rounds": [r.model_dump(mode="json") for r in rounds],
        "cost": _cost_summary(store),
    }
    if correspondence is not None:
        summary["correspondence"] = correspondence.get("statistics", {})

    review_packet = _review_packet(
        clauses_by_id, equivalence, compliance, issues, patches, k0, kf, kfinal
    )
    report = {
        "run_id": store.run_id() if store else "",
        "summary": summary,
        "config": config.model_dump(mode="json") if hasattr(config, "model_dump") else {},
        "domain": domain.to_dict() if domain is not None else {},
        "formalization": {
            "role_a": _bundle_summary(bundles_a),
            "role_b": _bundle_summary(bundles_b),
        },
        "snapshots": {
            "K0": _snapshot_summary(k0),
            "Kf": _snapshot_summary(kf),
            "Kfinal": _snapshot_summary(kfinal),
        },
        "equivalence": [r.model_dump(mode="json") for r in equivalence],
        "compliance": [r.model_dump(mode="json") for r in compliance],
        "checkpoints": {
            "F0": [r.model_dump(mode="json") for r in equivalence_f0],
            "Ff": [r.model_dump(mode="json") for r in equivalence_ff],
            "C0": [r.model_dump(mode="json") for r in compliance_c0],
            "Cfinal": [r.model_dump(mode="json") for r in compliance_cfinal],
        },
        "sensitivity": list(sensitivity),
        "diagnostics": [i.model_dump(mode="json") for i in issues],
        "patches": [p.model_dump(mode="json") for p in patches],
        "correspondence": correspondence or {},
        "review_packet": review_packet,
        "artifact_index": store.artifact_index() if store else [],
        "events": store.events()[-200:] if store else [],
    }
    return report


def _cost_summary(store: Any) -> dict:
    if store is None:
        return {}
    usage: dict = {}
    for record in store.artifact_index():
        if record["kind"] == "request":
            continue
    for event in store.events("llm.error"):
        usage.setdefault("errors", 0)
        usage["errors"] += 1
    return usage


def _review_packet(
    clauses_by_id: dict,
    equivalence: Sequence,
    compliance: Sequence,
    issues: Sequence,
    patches: Sequence,
    k0: Optional[KnowledgeSnapshot],
    kf: Optional[KnowledgeSnapshot],
    kfinal: Optional[KnowledgeSnapshot],
) -> list:
    """One record per candidate difference, per unresolved case and per merge.

    The record carries the original text, the witness and the rule ids, so
    that an external reviewer can check the finding without the pipeline.
    """
    packet: list = []
    by_query: dict = {}
    for issue in issues:
        by_query.setdefault(issue.origin_query, []).append(issue)
    for result in compliance:
        if result.disposition in ("covered", "permission_respected", "not_applicable"):
            continue
        clause = clauses_by_id.get(result.target_item_ids[0]) if result.target_item_ids else None
        packet.append(
            {
                "kind": "business_candidate",
                "query_id": result.query_id,
                "disposition": result.disposition,
                "status": result.status,
                "business_label": "pending",
                "target_rule_id": result.target_rule_id,
                "target_item_ids": list(result.target_item_ids),
                "article_path": list(clause.article_path) if clause else [],
                "document": clause.doc_title if clause else "",
                "original_text": clause.text if clause else "",
                "mandatory_obligations": list(clause.mandatory_obligations) if clause else [],
                "summary": clause.brief_summary if clause else "",
                "witness": result.witness or {},
                "source_refs": [r.model_dump(mode="json") for r in result.source_refs],
                "note": result.note,
                "diagnostics": [
                    i.to_dict() for i in by_query.get(result.query_id, [])
                ],
                "limitations": list(result.limitations),
            }
        )
    for result in equivalence:
        if result.disposition in ("equivalent",):
            continue
        clause = clauses_by_id.get(result.target_item_ids[0]) if result.target_item_ids else None
        packet.append(
            {
                "kind": "fidelity_candidate",
                "query_id": result.query_id,
                "disposition": result.disposition,
                "status": result.status,
                "business_label": "pending",
                "target_rule_id": result.target_rule_id,
                "target_item_ids": list(result.target_item_ids),
                "document": clause.doc_title if clause else "",
                "original_text": clause.text if clause else "",
                "witness": result.witness or {},
                "note": result.note,
                "diagnostics": [
                    i.to_dict() for i in by_query.get(result.query_id, [])
                ],
            }
        )
    for snapshot, name in ((k0, "K0"), (kf, "Kf"), (kfinal, "Kfinal")):
        if snapshot is None:
            continue
        for pending in snapshot.pending_semantics:
            packet.append(
                {
                    "kind": "pending_semantic",
                    "snapshot": name,
                    "id": pending.id,
                    "relation": pending.kind,
                    "symbols": list(pending.symbol_ids),
                    "interpretations": list(pending.candidate_interpretations),
                    "status": pending.status,
                    "note": pending.note,
                    "business_label": "pending",
                }
            )
    for patch in patches:
        packet.append(
            {
                "kind": "patch",
                "patch_id": patch.patch_id,
                "status": patch.status,
                "operations": list(patch.operations),
                "reason": patch.reason,
                "issue_ids": list(patch.issue_ids),
                "source_refs": [r.model_dump(mode="json") for r in patch.source_refs],
                "rejected_reason": patch.rejected_reason,
            }
        )
    return packet
