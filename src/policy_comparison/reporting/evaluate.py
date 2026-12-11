"""V2: the comparison with the historical results.

This module runs after the automatic output of the run is frozen.  It
never influences the run: it only reads what the run produced and what the
earlier method produced, and it builds the candidate correspondence table
that the external reviewer needs.

The correspondence is by the identity of the business difference:

* the external clause the difference is about;
* the scenario, that is, the internal rule set that would carry it;
* the direction and the modality of the requirement.

The exact pair string is not the identity, because the same difference is
reported by the earlier method with different partners.  Every row of the
table stays *pending*: the business verdict is made by the external
reviewer, not here.

Only the objective statistics are computed here: how many candidates were
produced, how many of them have a candidate counterpart, how many of the
historical records are represented.  The business metrics -- the precision,
the coverage of the confirmed differences -- are computed after the
external review and are not reported by this module.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

from ..core.records import CheckResult
from ..io.baseline import HistoricalRecord


def _candidate_results(results: Sequence[CheckResult]) -> list:
    """The results that are candidate business differences."""
    out = []
    for result in results:
        if result.disposition in ("gap_candidate", "conflict", "permission_restricted"):
            out.append(result)
    return out


def _item_ids(result: CheckResult) -> list:
    return list(result.target_item_ids)


def _doc_of(item_id: str, clauses: dict) -> str:
    clause = clauses.get(item_id)
    return clause.doc_title if clause is not None else ""


def build_correspondence(
    results: Sequence[CheckResult],
    historical: Sequence[HistoricalRecord],
    *,
    clauses: Optional[dict] = None,
) -> dict:
    """The candidate correspondence between the new and the old findings."""
    clauses = clauses or {}
    candidates = _candidate_results(results)
    rows: list = []
    matched_historical: set = set()
    for result in candidates:
        item_ids = _item_ids(result)
        docs = {_doc_of(item_id, clauses) for item_id in item_ids}
        related = []
        for index, record in enumerate(historical):
            if record.query_item_id in item_ids or record.support_item_id in item_ids:
                related.append(index)
            elif record.query_doc and record.query_doc in docs:
                related.append(index)
        rows.append(
            {
                "new_query_id": result.query_id,
                "new_disposition": result.disposition,
                "new_target_item_ids": item_ids,
                "new_documents": sorted(doc for doc in docs if doc),
                "new_status": "pending",
                "historical_candidates": [
                    {
                        "index": index,
                        "source": historical[index].source,
                        "query_item_id": historical[index].query_item_id,
                        "support_item_id": historical[index].support_item_id,
                        "label": historical[index].label,
                        "verdict": historical[index].verdict,
                        "reason": historical[index].reason,
                    }
                    for index in related
                ],
                "correspondence": (
                    "candidate_common"
                    if related
                    else "candidate_new"
                ),
                "note": (
                    "the correspondence is a candidate; the business verdict is made "
                    "by the external reviewer"
                ),
            }
        )
        matched_historical.update(related)
    unmatched_historical = [
        {
            "index": index,
            "source": record.source,
            "query_item_id": record.query_item_id,
            "support_item_id": record.support_item_id,
            "label": record.label,
            "verdict": record.verdict,
            "correspondence": "candidate_missing",
            "note": "the historical difference has no candidate counterpart in this run",
        }
        for index, record in enumerate(historical)
        if index not in matched_historical
    ]
    statistics = {
        "new_candidates": len(candidates),
        "new_candidates_with_a_candidate_counterpart": sum(
            1 for row in rows if row["historical_candidates"]
        ),
        "historical_records": len(historical),
        "historical_records_with_a_candidate_counterpart": len(matched_historical),
        "historical_records_without_a_candidate_counterpart": len(unmatched_historical),
        "denominator_new_candidates": len(candidates),
        "denominator_historical_records": len(historical),
    }
    return {
        "rows": rows,
        "unmatched_historical": unmatched_historical,
        "statistics": statistics,
        "note": (
            "The business metrics are computed after the external review.  The "
            "numbers here are the objective counts of the candidates and of the "
            "historical records, with their denominators."
        ),
    }
