"""V2 M4: the evidence investigation.

The evidence of a diagnostic issue is searched in the frozen domain: the
original text of the clauses that carry the disputed symbols, the
definitions of the chapter, the organisational authority and the business
facts the user provided.

Two rules are absolute:

* the historical evaluation labels are never read here.  The optimiser
  works from the original text and from the evidence of the domain, never
  from a label that was produced by an earlier method;
* the external target that is being examined is not an independent proof
  that it is complied with.  It is evidence of what the target says, and
  nothing more.

Every retrieved snippet keeps its query, its source and its version, so
that the report can point at the original text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

from ..core.records import DiagnosticIssue, KnowledgeSnapshot
from ..core.source import AtomicClause
from ..core.types import SourceRef


@dataclass
class EvidenceItem:
    """One retrieved piece of evidence."""

    query: str
    snippet: str
    source_item_id: str
    doc_id: str = ""
    doc_title: str = ""
    kind: str = "text"
    origin: str = ""
    version: str = ""

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "snippet": self.snippet,
            "source_item_id": self.source_item_id,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "kind": self.kind,
            "origin": self.origin,
            "version": self.version,
        }


@dataclass
class EvidenceBundle:
    """The evidence of one issue."""

    issue_id: str
    items: list = field(default_factory=list)
    queries: list = field(default_factory=list)
    unavailable: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "issue_id": self.issue_id,
            "items": [i.to_dict() for i in self.items],
            "queries": list(self.queries),
            "unavailable": list(self.unavailable),
        }

    def text(self, limit: int = 12) -> str:
        lines = []
        for item in self.items[:limit]:
            lines.append(
                "[" + item.kind + "] " + item.source_item_id + " " + item.doc_title + ": " + item.snippet
            )
        return "\n".join(lines)


class EvidenceProvider:
    """Retrieves the evidence of an issue from the frozen domain."""

    def __init__(
        self,
        clauses: Sequence,
        *,
        snapshot: Optional[KnowledgeSnapshot] = None,
        facts: Optional[dict] = None,
        limit: int = 12,
    ) -> None:
        self.clauses = list(clauses)
        self.by_id = {clause.item_id: clause for clause in self.clauses}
        self.snapshot = snapshot
        #: the business facts the user provided, keyed by their topic
        self.facts = dict(facts or {})
        self.limit = limit

    # -- public ---------------------------------------------------------

    def gather(self, issue: DiagnosticIssue) -> EvidenceBundle:
        bundle = EvidenceBundle(issue_id=issue.id)
        queries = self._queries(issue)
        bundle.queries = list(queries)
        for query in queries:
            for item in self._search(query):
                if len(bundle.items) >= self.limit:
                    break
                bundle.items.append(item)
        for name, value in sorted(self.facts.items()):
            bundle.items.append(
                EvidenceItem(
                    query="business_fact",
                    snippet=str(value),
                    source_item_id="user:" + name,
                    kind="business_fact",
                    origin="user",
                )
            )
        if not bundle.items:
            bundle.unavailable.append("no evidence was found in the frozen domain")
        return bundle

    # -- internals ------------------------------------------------------

    def _queries(self, issue: DiagnosticIssue) -> list:
        out: list = []
        for rule_id in issue.rule_ids:
            clause = self.by_id.get(rule_id)
            if clause is None:
                for item_id in self.by_id:
                    if rule_id.startswith(item_id):
                        clause = self.by_id[item_id]
                        break
            if clause is None:
                continue
            out.append(clause.item_id)
            for term in (clause.brief_summary, *clause.mandatory_obligations):
                if term:
                    out.append(term)
        for symbol_id in issue.symbol_ids:
            out.append(symbol_id)
        return list(dict.fromkeys(out))

    def _search(self, query: str) -> list:
        """The clauses that mention the query, with their original text."""
        needle = "".join(query.split())
        if not needle:
            return []
        hits: list = []
        for clause in self.clauses:
            haystack = "".join(clause.text.split())
            if needle and needle in haystack:
                snippet = clause.text
                index = haystack.find(needle)
                hits.append(
                    EvidenceItem(
                        query=query,
                        snippet=snippet[:600],
                        source_item_id=clause.item_id,
                        doc_id=clause.doc_id,
                        doc_title=clause.doc_title,
                        kind="original_text",
                        origin=clause.item_id,
                        version=clause.doc_version,
                    )
                )
                if len(hits) >= 3:
                    break
        return hits
