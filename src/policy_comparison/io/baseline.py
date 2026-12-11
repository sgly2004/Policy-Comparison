"""V2: the read only access to the historical results.

The old outputs and the old business review tables are read here, and
only here.  They are never used to select the input of a run and never
used by any of the four modules: the modules work from the original text.

The rules are the ones of the V2 contract:

* the historical labels are transcribed verbatim; they are never
  recomputed and never corrected;
* the new results carry no business label at all.  The correspondence
  between a new candidate and an old confirmed difference is a
  *candidate*, and it stays pending until the external review confirms
  it;
* the comparison is by the identity of the business difference, not by
  the exact pair string: an external clause, the scenario, the direction
  of the obligation and the set of internal clauses that carry it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

#: The files of the second round that hold a historical review.
HISTORICAL_FILES = (
    "review-B.jsonl",
    "review-C.jsonl",
    "review-conflicts.jsonl",
    "review-low.jsonl",
    "judge150-truth-v2.jsonl",
)


@dataclass
class HistoricalRecord:
    """One historical pair with its review, transcribed as it is."""

    source: str
    query_item_id: str
    support_item_id: str
    query_doc: str = ""
    support_doc: str = ""
    query_span: str = ""
    support_span: str = ""
    label: str = ""
    verdict: str = ""
    reason: str = ""
    raw: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "query_item_id": self.query_item_id,
            "support_item_id": self.support_item_id,
            "query_doc": self.query_doc,
            "support_doc": self.support_doc,
            "query_span": self.query_span,
            "support_span": self.support_span,
            "label": self.label,
            "verdict": self.verdict,
            "reason": self.reason,
        }


class BaselineReader:
    """Reads the historical results without changing anything."""

    def __init__(self, data_root: Path) -> None:
        self.data_root = Path(data_root)

    def read(self) -> list:
        records: list = []
        for name in HISTORICAL_FILES:
            path = self.data_root / name
            if not path.is_file():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                record = self._to_record(name, payload)
                if record is not None:
                    records.append(record)
        return records

    @staticmethod
    def _to_record(source: str, payload: dict) -> Optional[HistoricalRecord]:
        if not isinstance(payload, dict):
            return None
        query_id = str(payload.get("query_id") or payload.get("qid") or "")
        support_id = str(payload.get("doc_id") or payload.get("did") or "")
        if not query_id and not support_id:
            return None
        review = payload.get("review")
        verdict = ""
        reason = ""
        if isinstance(review, dict):
            verdict = str(review.get("verdict") or "")
            reason = str(review.get("reason") or "")
        label = str(payload.get("label") or "")
        agent = str(payload.get("agent") or "")
        if not verdict and agent:
            verdict = agent
        if not reason:
            reason = str(payload.get("agent_reason") or payload.get("glm_reason") or "")
        return HistoricalRecord(
            source=source,
            query_item_id=query_id,
            support_item_id=support_id,
            query_doc=str(payload.get("query_doc") or ""),
            support_doc=str(payload.get("doc_doc") or ""),
            query_span=str(payload.get("query_span") or ""),
            support_span=str(payload.get("doc_span") or ""),
            label=label,
            verdict=verdict,
            reason=reason,
            raw=payload,
        )

    @staticmethod
    def read_pending_reviews(path: Path) -> list:
        """The V1 blind review file, whose rows are all pending."""
        out: list = []
        if not Path(path).is_file():
            return out
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out
