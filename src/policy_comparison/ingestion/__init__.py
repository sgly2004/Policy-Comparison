"""Ingestion adapters (Issue #1 / M0-02). 
Two adapters are provided:

* ``load_items_jsonl`` - the exchange format for existing Item Lists.
  Re-parsing PDFs is explicitly out of scope.
* ``AtomsGlmAdapter`` - full import of the existing ``atoms-glm`` extraction
  artefacts. Unlike the earlier pilot it does *not* cap the number of items
  per side: it imports everything it can anchor, and reports every item it
  could not anchor instead of silently dropping it.

Anchoring: atoms carry markdown prose, while the document trees carry the
clean paragraph lines. The adapter rebuilds the document text from the tree
and locates each atom by matching its paragraphs in order, which yields a
genuine half-open Unicode codepoint span into the document text.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from ..errors import ErrorCode, ValidationIssue, ValidationReport
from ..hashing import text_hash
from ..schemas import Item, Side, SourceSpan


def _norm(text: str) -> str:
    """Whitespace-insensitive normalisation used for paragraph matching."""
    return re.sub(r"\s+", "", text)


def _is_noise(line: str) -> bool:
    """Markdown headings and page markers are not document prose."""
    s = line.strip()
    return (
        not s
        or s.startswith("#")
        or s.startswith("<!--")
        or s.startswith("```")
    )


@dataclass
class ImportReport:
    """Outcome of an import run, including every rejection."""

    items: list[Item] = field(default_factory=list)
    issues: list[ValidationIssue] = field(default_factory=list)
    documents_seen: int = 0
    documents_imported: int = 0
    atoms_seen: int = 0
    # document text by document id, used for backlink verification
    document_texts: dict[str, str] = field(default_factory=dict)

    @property
    def accepted(self) -> list[Item]:
        return self.items

    def report(self) -> ValidationReport:
        return ValidationReport(issues=tuple(self.issues))

    def to_dict(self) -> dict[str, Any]:
        by_code: dict[str, int] = {}
        for i in self.issues:
            by_code[i.code.value] = by_code.get(i.code.value, 0) + 1
        return {
            "documents_seen": self.documents_seen,
            "documents_imported": self.documents_imported,
            "atoms_seen": self.atoms_seen,
            "accepted_items": len(self.items),
            "failed_items": len(self.issues),
            "issues_by_code": by_code,
        }


def _authority_text(reg: dict) -> str | None:
    """Enforcement authority as a single string, when the source gives one."""
    value = reg.get("enforcement_authority")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _authority_list(reg: dict) -> tuple[str, ...]:
    """Enforcement authority as a list, when the source gives several bodies."""
    value = reg.get("enforcement_authority")
    if isinstance(value, list):
        return tuple(
            str(v).strip() for v in value if isinstance(v, (str, int)) and str(v).strip()
        )
    if isinstance(value, str) and value.strip():
        return (value.strip(),)
    return ()


def _scope_hint(reg: dict) -> str | None:
    """Free-text scope of a regulation, if the source records one."""
    scope = reg.get("scope") or {}
    if not isinstance(scope, dict):
        return None
    text = scope.get("what_it_covers")
    return text if isinstance(text, str) and text.strip() else None


def _scope_facets(reg: dict) -> tuple[str, ...]:
    """Structured scope facets (jurisdiction / domains) of a regulation."""
    facets: list[str] = []
    jurisdiction = reg.get("jurisdiction") or {}
    if isinstance(jurisdiction, dict):
        for entity in jurisdiction.get("applicable_entities") or []:
            if isinstance(entity, str) and entity.strip():
                facets.append(entity.strip())
    domain = reg.get("domain") or {}
    if isinstance(domain, dict):
        primary = domain.get("primary_domain")
        if isinstance(primary, str) and primary.strip():
            facets.append(primary.strip())
        for sub in domain.get("sub_domains") or []:
            if isinstance(sub, str) and sub.strip():
                facets.append(sub.strip())
    return tuple(dict.fromkeys(facets))


class AtomsGlmAdapter:
    """Full-import adapter for the existing ``atoms-glm`` artefacts. 
    Parameters
    ----------
    root:
        The extraction root that contains ``atoms-glm/``,
        ``structure-candidates/`` and ``manifest.json``.
    doc_filter:
        Optional predicate on the manifest document record. When given, the
        import is explicitly scoped (never silently truncated to N items).
    """ 
    def __init__(self, root: Path, doc_filter=None) -> None:
        self.root = Path(root)
        self.doc_filter = doc_filter

    # -- discovery ------------------------------------------------------
    def _manifest(self) -> dict[str, Any]:
        path = self.root / "manifest.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return {}

    def _trees(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        base = self.root / "structure-candidates"
        if not base.is_dir():
            return out
        for p in sorted(base.glob("*/tree.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            did = d.get("document_id")
            if did:
                out[did] = d
        # Some documents only have a summarised tree; use it as a fallback so
        # no item is dropped for a missing artefact.
        summary_base = self.root / "trees-with-summary"
        if summary_base.is_dir():
            for p in sorted(summary_base.glob("*.json")):
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                did = d.get("doc_id") or p.stem
                if did in out:
                    continue
                out[did] = {"document_id": did, "tree": d.get("tree") or {}}
        return out

    # -- document text --------------------------------------------------
    @staticmethod
    def _paragraphs(tree: dict[str, Any]) -> list[tuple[Optional[int], str]]:
        """Ordered (line, text) paragraphs of a document tree."""
        collected: list[tuple[Optional[int], str]] = []

        def walk(node: dict[str, Any]) -> None:
            for oc in node.get("own_content") or []:
                text = oc.get("text")
                if isinstance(text, str) and text.strip():
                    collected.append((oc.get("line"), text))
            for child in node.get("children") or []:
                walk(child)

        walk(tree.get("tree") or {})
        collected.sort(key=lambda x: (x[0] if x[0] is not None else 0))
        return collected

    @classmethod
    def _document_text(cls, tree: dict[str, Any]) -> tuple[str, list[tuple[int, int]]]:
        """Reconstruct document text plus the codepoint range of each paragraph."""
        paragraphs = cls._paragraphs(tree)
        chunks: list[str] = []
        ranges: list[tuple[int, int]] = []
        offset = 0
        for _, text in paragraphs:
            if chunks:
                chunks.append("\n")
                offset += 1
            start = offset
            chunks.append(text)
            offset += len(text)
            ranges.append((start, offset))
        return "".join(chunks), ranges

    @staticmethod
    def _atom_paragraphs(source_text: str) -> list[str]:
        return [
            line
            for line in source_text.split("\n")
            if not _is_noise(line)
        ]

    def _anchor(
        self,
        paragraphs: list[str],
        norm_paras: list[str],
        ranges: list[tuple[int, int]],
    ) -> Optional[tuple[int, int]]:
        """Locate the atom paragraphs in order and return their codepoint span."""
        if not paragraphs or not ranges:
            return None
        hits: list[int] = []
        cursor = 0
        for para in paragraphs:
            needle = _norm(para)
            if not needle:
                continue
            found: Optional[int] = None
            for i in range(cursor, len(norm_paras)):
                if needle in norm_paras[i]:
                    found = i
                    break
            if found is None:
                for i in range(len(norm_paras)):
                    if needle in norm_paras[i]:
                        found = i
                        break
            if found is None:
                return None
            hits.append(found)
            cursor = found + 1
        if not hits:
            return None
        return ranges[hits[0]][0], ranges[hits[-1]][1]

    def _ocr_documents(self) -> dict[str, str]:
        """Document text for OCR-derived documents, keyed by document id.

        These documents have no paragraph tree, but the parsed pages hold the
        source text. No item may be dropped just because a tree is missing.
        """
        out: dict[str, str] = {}
        base = self.root / "documents"
        if not base.is_dir():
            return out
        for doc_dir in sorted(base.iterdir()):
            parsed = doc_dir / "parsed.json"
            if not parsed.is_file():
                continue
            try:
                payload = json.loads(parsed.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            pages = payload.get("pages")
            if not isinstance(pages, list):
                continue
            chunks = [p for p in pages if isinstance(p, str) and p.strip()]
            if not chunks:
                continue
            out[doc_dir.name] = "\n".join(chunks)
        return out

    # -- import ---------------------------------------------------------
    def import_items(self) -> ImportReport:
        """Import every atom that can be anchored; report every failure."""
        report = ImportReport()
        manifest = self._manifest()
        docs = {
            d["id"]: d
            for d in manifest.get("documents", [])
            if d.get("id") and d.get("included", True)
        }
        trees = self._trees()
        atoms_root = self.root / "atoms-glm"
        if not atoms_root.is_dir():
            report.issues.append(
                ValidationIssue(
                    code=ErrorCode.IO_ERROR,
                    message=f"atoms-glm directory not found under {self.root}",
                    path="atoms-glm",
                )
            )
            return report

        ocr_texts = self._ocr_documents()
        doc_ids = sorted(docs) or sorted(p.name for p in atoms_root.iterdir() if p.is_dir())
        for doc_id in doc_ids:
            doc = docs.get(doc_id, {})
            if self.doc_filter is not None and not self.doc_filter(doc):
                continue
            atoms_path = atoms_root / doc_id / "atoms.json"
            if not atoms_path.is_file():
                continue
            report.documents_seen += 1
            try:
                payload = json.loads(atoms_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                report.issues.append(
                    ValidationIssue(
                        code=ErrorCode.IO_ERROR,
                        message=f"cannot read atoms for {doc_id}: {exc}",
                        path=str(atoms_path),
                        item_id=doc_id,
                    )
                )
                continue

            side = {"upper": Side.EXTERNAL, "lower": Side.INTERNAL}.get(doc.get("side"))
            if side is None:
                side = {"external": Side.EXTERNAL, "internal": Side.INTERNAL}.get(
                    doc.get("side", ""),
                    Side.EXTERNAL,
                )
            tree = trees.get(doc_id)
            doc_text, ranges = ("", [])
            norm_paras: list[str] = []
            if tree is not None:
                doc_text, ranges = self._document_text(tree)
                norm_paras = [_norm(t) for _, t in self._paragraphs(tree)]
            if not doc_text:
                # Fall back to the OCR pages of the source document.
                doc_text = ocr_texts.get(doc_id, "")
                if doc_text:
                    # Offsets must be computed over the *unfiltered* text so
                    # that blank lines do not shift every span.
                    lines: list[str] = []
                    norm_paras = []
                    ranges = []
                    offset = 0
                    for raw in doc_text.split("\n"):
                        start = offset
                        offset += len(raw) + 1
                        if not raw.strip():
                            continue
                        lines.append(raw)
                        norm_paras.append(_norm(raw))
                        ranges.append((start, start + len(raw)))
            if doc_text:
                report.document_texts[doc_id] = doc_text

            version = payload.get("version") or doc.get("sha256")
            if not version:
                report.issues.append(
                    ValidationIssue(
                        code=ErrorCode.MISSING_VERSION,
                        message=f"document {doc_id} has no version or sha256",
                        path="doc_version",
                        item_id=doc_id,
                    )
                )
                version = "unknown"

            seen_ids: set[str] = set()
            imported_for_doc = 0
            for row_index, row in enumerate(payload.get("rows", [])):
                source_text = row.get("source_text")
                if not isinstance(source_text, str) or not source_text.strip():
                    report.issues.append(
                        ValidationIssue(
                            code=ErrorCode.MISSING_ANCHOR,
                            message=f"atom row {row_index} in {doc_id} has no source text",
                            path=f"rows[{row_index}]",
                            item_id=doc_id,
                        )
                    )
                    continue
                report.atoms_seen += 1
                item_id = str(row.get("id") or f"{doc_id}:row:{row_index}")
                if item_id in seen_ids:
                    report.issues.append(
                        ValidationIssue(
                            code=ErrorCode.DUPLICATE_ID,
                            message=f"duplicate item id {item_id!r} in {doc_id}",
                            path="id",
                            item_id=item_id,
                        )
                    )
                    continue
                seen_ids.add(item_id)

                paragraphs = self._atom_paragraphs(source_text)
                span: Optional[SourceSpan] = None
                if tree is not None:
                    anchored = self._anchor(paragraphs, norm_paras, ranges)
                    if anchored is not None:
                        span = SourceSpan(start=anchored[0], end=anchored[1])
                if span is None:
                    report.issues.append(
                        ValidationIssue(
                            code=ErrorCode.MISSING_ANCHOR,
                            message=(
                                f"atom {item_id!r} could not be anchored into the document text of {doc_id}"
                            ),
                            path="source_span",
                            item_id=item_id,
                        )
                    )
                    continue

                reg = row.get("regulation") or {}
                node_path = reg.get("node_path") or row.get("title") or ""
                article_path = tuple(
                    p.strip()
                    for p in str(node_path).split("/")
                    if p.strip()
                )
                requirements = reg.get("requirements") or {}
                refs = requirements.get("references") or []
                references = tuple(
                    str(x) for x in refs if isinstance(x, (str, int))
                )
                item = Item(
                    id=item_id,
                    side=side,
                    doc_id=doc_id,
                    doc_version=str(version),
                    article_path=article_path,
                    text=source_text,
                    source_span=span,
                    context=doc_text[span.start : span.end],
                    references=references,
                    authority=_authority_text(reg),
                    authorities=_authority_list(reg),
                    scope_hint=_scope_hint(reg),
                    scope_facets=_scope_facets(reg),
                    content_hash=text_hash(source_text),
                )
                report.items.append(item)
                imported_for_doc += 1

            if imported_for_doc:
                report.documents_imported += 1

        report.items.sort(key=lambda i: i.id)
        return report


def load_items_jsonl(path: Path) -> tuple[list[Item], ValidationReport]:
    """Load an Item List from the JSONL exchange format. 
    Malformed rows are reported, not silently skipped.
    """
    items: list[Item] = []
    issues: list[ValidationIssue] = []
    path = Path(path)
    if not path.is_file():
        issues.append(
            ValidationIssue(
                code=ErrorCode.IO_ERROR,
                message=f"item list not found: {path}",
                path=str(path),
            )
        )
        return items, ValidationReport(issues=tuple(issues))
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                data = dict(raw)
                data.setdefault("content_hash", text_hash(data.get("text", "")))
                item = Item.model_validate(data)
            except Exception as exc:  # noqa: BLE001
                issues.append(
                    ValidationIssue(
                        code=ErrorCode.SCHEMA_INVALID,
                        message=f"{path}:{line_no}: {exc}",
                        path=f"{path}:{line_no}",
                    )
                )
                continue
            if item.id in seen:
                issues.append(
                    ValidationIssue(
                        code=ErrorCode.DUPLICATE_ID,
                        message=f"{path}:{line_no}: duplicate item id {item.id!r}",
                        path=f"{path}:{line_no}",
                        item_id=item.id,
                    )
                )
                continue
            seen.add(item.id)
            items.append(item)
    return items, ValidationReport(issues=tuple(issues))
