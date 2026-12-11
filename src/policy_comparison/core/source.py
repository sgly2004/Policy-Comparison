"""V2 source contract: the read-only view over the existing atomic clauses.

Doc/V2-Architecture.md section 3.1: the existing atomic clause JSON is the
only primary input.  This module does not parse, does not atomise and does
not build a second item representation.  It reads the artefacts that already
exist (the extraction rows, the document trees, the item list) and exposes
them as an ItemContext: a thin view that carries the original text, the
summary, the obligations, the identifiers and the backlink.

The V1 ingestion adapter (Archive/v1/src/policy_comparison/ingestion) is
reused for the anchoring; the enrichment with summary / obligations /
thresholds / exceptions comes from the same extraction rows, so no model is
called and no new extraction is performed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

from .types import Side, SourceRef, SourceSpan


@dataclass(frozen=True)
class AtomicClause:
    """One existing atomic clause, read verbatim from the extraction rows.

    The fields are exactly the ones the extraction already produced:
    mandatory_obligations, prohibited_actions, conditional_requirements and
    timeline_requirements are the atomic obligations of this clause,
    brief_summary its summary, and source_text the original text with the
    backlink span.
    """

    item_id: str
    side: Side
    doc_id: str
    doc_version: str
    article_path: tuple[str, ...]
    text: str
    brief_summary: str = ""
    mandatory_obligations: tuple[str, ...] = ()
    prohibited_actions: tuple[str, ...] = ()
    conditional_requirements: tuple[str, ...] = ()
    timeline_requirements: tuple[str, ...] = ()
    thresholds: tuple[str, ...] = ()
    exceptions: tuple[str, ...] = ()
    penalties: tuple[str, ...] = ()
    enforcement_authority: str = ""
    scope_text: str = ""
    source_span: Optional[SourceSpan] = None
    content_hash: str = ""
    doc_title: str = ""

    @property
    def hash(self) -> str:
        return self.content_hash

    def context_lines(self, extra: Sequence[str] = ()) -> list:
        """The context block that accompanies the clause in a prompt."""
        lines = []
        if self.article_path:
            lines.append("chapter_path: " + " / ".join(self.article_path))
        if self.doc_title:
            lines.append("document: " + self.doc_title)
        if self.scope_text:
            lines.append("scope: " + self.scope_text)
        if self.enforcement_authority:
            lines.append("enforcement_authority: " + self.enforcement_authority)
        if self.brief_summary:
            lines.append("summary: " + self.brief_summary)
        if self.mandatory_obligations:
            lines.append("mandatory_obligations: " + " | ".join(self.mandatory_obligations))
        if self.prohibited_actions:
            lines.append("prohibited_actions: " + " | ".join(self.prohibited_actions))
        if self.conditional_requirements:
            lines.append("conditional_requirements: " + " | ".join(self.conditional_requirements))
        if self.timeline_requirements:
            lines.append("timeline_requirements: " + " | ".join(self.timeline_requirements))
        if self.thresholds:
            lines.append("thresholds: " + " | ".join(self.thresholds))
        if self.exceptions:
            lines.append("exceptions: " + " | ".join(self.exceptions))
        if self.penalties:
            lines.append("penalties: " + " | ".join(self.penalties))
        lines.extend(extra)
        return lines


@dataclass
class DocumentRecord:
    """One source document of the frozen domain."""

    doc_id: str
    title: str
    side: Side
    relative_path: str = ""
    item_count: int = 0
    included: bool = True
    reason: str = ""
    role: str = "target"

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "side": self.side.value,
            "relative_path": self.relative_path,
            "item_count": self.item_count,
            "included": self.included,
            "reason": self.reason,
            "role": self.role,
        }


def anchor_quote(text: str, quote: str) -> Optional[SourceSpan]:
    """Locate a quote inside the original text.

    The span is the *first* occurrence of the quote, which is the same
    convention the V1 adapter used, so the backlinks stay comparable with
    the archived run.
    """
    needle = quote.strip()
    if not needle:
        return None
    start = text.find(needle)
    if start < 0:
        return None
    return SourceSpan(start=start, end=start + len(needle))


def make_source_ref(
    clause: AtomicClause,
    quote: str,
    *,
    span: Optional[SourceSpan] = None,
) -> SourceRef:
    """Build a source ref for a quote of a clause.

    The span is computed from the quote when it is not given, so that a
    source ref always points at a real position in the original text.
    """
    resolved = span or anchor_quote(clause.text, quote)
    return SourceRef(
        doc_id=clause.doc_id,
        doc_version=clause.doc_version,
        item_id=clause.item_id,
        article_path=clause.article_path,
        span=resolved,
        quote=quote.strip(),
        basis="item_text",
    )


def verify_backlink(clause: AtomicClause) -> tuple:
    """Check that the clause resolves back to the original text.

    Returns (ok, detail).  A clause whose own text is not contained in the
    anchored region of the document fails the backlink and must not be used
    as a formalisation source.
    """
    if clause.source_span is None:
        return False, "clause " + clause.item_id + " has no source span"
    text = clause.text
    if clause.source_span.end > len(text):
        return False, "clause " + clause.item_id + " has an out-of-range span"
    anchored = text[clause.source_span.start : clause.source_span.end]
    body = "".join(anchored.split())
    for line in text.split("\n"):
        stripped = "".join(line.split())
        if stripped and stripped not in body:
            return False, (
                "clause " + clause.item_id + " text is not contained in its anchored region"
            )
    return True, ""
