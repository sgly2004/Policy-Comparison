"""V2 corpus adapter: read the existing atomic clauses, never re-extract.

Doc/V2-Architecture.md section 2 names this file as the thin adapter over
the existing AtomsGlmAdapter and ContextResolver.  The anchoring logic is
migrated from the V1 ingestion adapter (Archive/v1/src/policy_comparison/
ingestion/__init__.py, baseline commit
2030a922b20db3970686a6a176162a719386a08e) and the summary / obligation
fields are read from the same extraction rows, so no model is called and no
new atomisation happens.

Three entry points:

* inventory -- read every document of the extraction root and report what
  exists.  No historical label is read here.
* freeze   -- select the domain by document, record the inclusion and
  exclusion reasons, the item ids and their hashes.
* load     -- read the frozen clauses back, with their original text.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from ..core.records import content_hash
from ..core.source import AtomicClause, DocumentRecord
from ..core.types import Side, SourceSpan

#: Default location of the extraction root of the second round.
DEFAULT_EXTRACTION_ROOT = Path("data/第二轮-智网/解析与抽取结果")

_WHITESPACE = re.compile(r"\s+")


def _squash(text: str) -> str:
    return _WHITESPACE.sub("", text)


def _is_noise(line: str) -> bool:
    stripped = line.strip()
    return (
        not stripped
        or stripped.startswith("#")
        or stripped.startswith("<!--")
        or stripped.startswith("```")
    )


@dataclass
class DocumentSource:
    """A document of the extraction root with its atoms and its text."""

    record: DocumentRecord
    atoms: list = field(default_factory=list)
    document_text: str = ""
    paragraphs: list = field(default_factory=list)
    ranges: list = field(default_factory=list)


class CorpusReader:
    """Reads the extraction artefacts of one extraction root.

    The reader is read-only.  It never writes into the data directory and
    never calls a model.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.manifest_path = self.root / "manifest.json"
        self.atoms_root = self.root / "atoms-glm"
        self.trees_root = self.root / "structure-candidates"

    # -- manifest -------------------------------------------------------

    def manifest(self) -> dict:
        if not self.manifest_path.is_file():
            return {}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def manifest_documents(self) -> dict:
        out = {}
        for entry in self.manifest().get("documents", []):
            doc_id = entry.get("id")
            if not doc_id:
                continue
            out[doc_id] = entry
        return out

    # -- documents ------------------------------------------------------

    def _tree(self, doc_id: str) -> Optional[dict]:
        path = self.trees_root / doc_id / "tree.json"
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    @staticmethod
    def _paragraphs(tree: dict) -> list:
        collected = []

        def walk(node: dict) -> None:
            for own in node.get("own_content") or []:
                text = own.get("text")
                if isinstance(text, str) and text.strip():
                    collected.append((own.get("line"), text))
            for child in node.get("children") or []:
                walk(child)

        walk(tree.get("tree") or {})
        collected.sort(key=lambda pair: pair[0] if pair[0] is not None else 0)
        return collected

    @classmethod
    def _document_text(cls, tree: dict) -> tuple:
        paragraphs = cls._paragraphs(tree)
        chunks: list = []
        ranges: list = []
        offset = 0
        for _, text in paragraphs:
            if chunks:
                chunks.append("\n")
                offset += 1
            start = offset
            chunks.append(text)
            offset += len(text)
            ranges.append((start, offset))
        return "".join(chunks), ranges, [text for _, text in paragraphs]

    def _ocr_documents(self) -> dict:
        out = {}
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
            if chunks:
                out[doc_dir.name] = "\n".join(chunks)
        return out

    # -- atoms ----------------------------------------------------------

    def _atoms(self, doc_id: str) -> list:
        path = self.atoms_root / doc_id / "atoms.json"
        if not path.is_file():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        rows = payload.get("rows")
        return rows if isinstance(rows, list) else []

    def _anchor(self, paragraphs: Sequence[str], ranges: list) -> Optional[tuple]:
        """Locate the atom paragraphs inside the document, in order."""
        if not paragraphs or not ranges:
            return None
        norm_paras = [_squash(p) for p in paragraphs]
        hits: list = []
        cursor = 0
        for paragraph in paragraphs:
            needle = _squash(paragraph)
            if not needle:
                continue
            found = None
            for index in range(cursor, len(norm_paras)):
                if needle in norm_paras[index]:
                    found = index
                    break
            if found is None:
                for index in range(len(norm_paras)):
                    if needle in norm_paras[index]:
                        found = index
                        break
            if found is None:
                return None
            hits.append(found)
            cursor = found + 1
        if not hits:
            return None
        return ranges[hits[0]][0], ranges[hits[-1]][1]

    # -- public ---------------------------------------------------------

    def inventory(self) -> list:
        """Every document of the extraction root with its item count."""
        manifest_docs = self.manifest_documents()
        ocr_texts = self._ocr_documents()
        counts: dict = {}
        titles: dict = {}
        for doc_id in manifest_docs:
            rows = self._atoms(doc_id)
            counts[doc_id] = len(rows)
            titles[doc_id] = self._title(manifest_docs[doc_id])
        for doc_id in sorted(ocr_texts):
            if doc_id not in counts:
                counts[doc_id] = 0
                titles[doc_id] = doc_id
        out = []
        for doc_id in sorted(counts):
            entry = manifest_docs.get(doc_id, {})
            side = self._side(entry.get("side", ""))
            out.append(
                DocumentRecord(
                    doc_id=doc_id,
                    title=titles.get(doc_id, ""),
                    side=side,
                    relative_path=entry.get("relative_path", ""),
                    item_count=counts[doc_id],
                    included=bool(entry.get("included", True)),
                    reason="present in the extraction root",
                )
            )
        return out

    @staticmethod
    def _title(entry: dict) -> str:
        path = entry.get("relative_path") or ""
        if not path:
            return ""
        parts = [p for p in path.split("/") if p]
        if not parts:
            return ""
        name = parts[-1]
        if name.lower().endswith(".pdf"):
            name = name[:-4]
        return name

    @staticmethod
    def _side(raw: str) -> Side:
        value = (raw or "").strip().lower()
        if value in ("upper", "external"):
            return Side.EXTERNAL
        return Side.INTERNAL

    def load_document(self, doc_id: str) -> DocumentSource:
        """Load one document with its atoms and its original text."""
        manifest_docs = self.manifest_documents()
        entry = manifest_docs.get(doc_id, {})
        side = self._side(entry.get("side", ""))
        title = self._title(entry)
        record = DocumentRecord(
            doc_id=doc_id,
            title=title,
            side=side,
            relative_path=entry.get("relative_path", ""),
            item_count=len(self._atoms(doc_id)),
            reason="",
        )
        tree = self._tree(doc_id)
        document_text = ""
        ranges: list = []
        paragraphs: list = []
        if tree is not None:
            document_text, ranges, paragraphs = self._document_text(tree)
        if not document_text:
            ocr_texts = self._ocr_documents()
            document_text = ocr_texts.get(doc_id, "")
            paragraphs = [line for line in document_text.split("\n") if line.strip()]
            ranges = []
            offset = 0
            for raw in document_text.split("\n"):
                start = offset
                offset += len(raw) + 1
                if raw.strip():
                    ranges.append((start, start + len(raw)))
        return DocumentSource(
            record=record,
            atoms=self._atoms(doc_id),
            document_text=document_text,
            paragraphs=paragraphs,
            ranges=ranges,
        )

    def load_clauses(
        self,
        doc_ids: Optional[Iterable[str]] = None,
        *,
        require_backlink: bool = True,
    ) -> list:
        """Read the atomic clauses of the selected documents.

        Every clause keeps the original text, the summary, the obligations
        and the backlink.  A clause that cannot be anchored into the
        original document is reported by the caller through the missing
        backlink; it is not silently dropped here.
        """
        manifest_docs = self.manifest_documents()
        targets = sorted(doc_ids) if doc_ids is not None else sorted(manifest_docs)
        out: list = []
        for doc_id in targets:
            source = self.load_document(doc_id)
            if not source.atoms:
                continue
            version = str(
                source.atoms[0].get("source_sha256")
                or manifest_docs.get(doc_id, {}).get("sha256")
                or "unknown"
            )
            for index, row in enumerate(source.atoms):
                clause = self._clause_from_row(
                    row, index, source, side=source.record.side, version=version
                )
                if clause is None:
                    continue
                out.append(clause)
        return out

    def _clause_from_row(
        self,
        row: dict,
        index: int,
        source: DocumentSource,
        *,
        side: Side,
        version: str,
    ) -> Optional[AtomicClause]:
        text = row.get("source_text")
        if not isinstance(text, str) or not text.strip():
            return None
        item_id = str(row.get("id") or source.record.doc_id + ":row:" + str(index))
        regulation = row.get("regulation") or {}
        node_path = regulation.get("node_path") or row.get("title") or ""
        article_path = tuple(p.strip() for p in str(node_path).split("/") if p.strip())
        description = regulation.get("description") or {}
        requirements = regulation.get("requirements") or {}
        scope = regulation.get("scope") or {}
        span = None
        paragraphs = [line for line in text.split("\n") if not _is_noise(line)]
        if source.paragraphs and source.ranges:
            anchored = self._anchor(paragraphs, source.ranges)
            if anchored is not None:
                span = SourceSpan(start=anchored[0], end=anchored[1])
        return AtomicClause(
            item_id=item_id,
            side=side,
            doc_id=source.record.doc_id,
            doc_version=version,
            article_path=article_path,
            text=text,
            brief_summary=str(description.get("brief_summary") or ""),
            mandatory_obligations=tuple(
                str(x) for x in (requirements.get("mandatory_obligations") or []) if str(x).strip()
            ),
            prohibited_actions=tuple(
                str(x) for x in (requirements.get("prohibited_actions") or []) if str(x).strip()
            ),
            conditional_requirements=tuple(
                str(x)
                for x in (requirements.get("conditional_requirements") or [])
                if str(x).strip()
            ),
            timeline_requirements=tuple(
                str(x)
                for x in (requirements.get("timeline_requirements") or [])
                if str(x).strip()
            ),
            thresholds=tuple(
                text
                for text in (
                    _threshold_text(x) for x in (regulation.get("thresholds") or [])
                )
                if text.strip()
            ),
            exceptions=tuple(
                text
                for text in (
                    _threshold_text(x)
                    for x in (
                        (regulation.get("exceptions") or {}).get("general_exceptions") or []
                    )
                )
                if text.strip()
            ),
            penalties=tuple(
                str(x) for x in (regulation.get("penalties") or []) if str(x).strip()
            ),
            enforcement_authority=str(regulation.get("enforcement_authority") or ""),
            scope_text=str(scope.get("what_it_covers") or ""),
            source_span=span,
            content_hash=_sha256(text),
            doc_title=source.record.title,
        )


def _sha256(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _threshold_text(raw: Any) -> str:
    """The readable text of one threshold or one exception.

    The extraction stores a threshold as an object with a metric, a
    value, a unit, a comparison and a condition.  The raw representation
    of that object is a Python dict, and a dict in a prompt is noise:
    the model has to read a data structure instead of a threshold.  The
    object is therefore rendered as one line of text that keeps every
    part of it, so that nothing of the original is lost on the way into
    the request.
    """
    if not isinstance(raw, dict):
        return str(raw)
    parts: list = []
    metric = str(raw.get("metric") or "").strip()
    comparison = str(raw.get("comparison") or "").strip()
    value = raw.get("value")
    unit = str(raw.get("unit") or "").strip()
    condition = str(raw.get("condition") or "").strip()
    if metric:
        parts.append(metric)
    if comparison:
        parts.append(comparison)
    if value is not None and str(value).strip():
        parts.append(str(value).strip())
    if unit:
        parts.append(unit)
    text = " ".join(parts)
    if condition:
        text = (text + " (" + condition + ")").strip()
    return text

# ----------------------------------------------------------------- context


_DEFINITION_PATTERNS = (
    re.compile(r"本(?:办法|规范|细则|制度|规定)?所称([^，,：:。；;]{2,30})[，,]?\s*(?:是指|是|系指)\s*([^。；;]{2,200})"),
    re.compile(r"([^，,：:。；;\n]{2,30})[，,]?\s*(?:是指|系指)\s*([^。；;]{2,200})"),
)

_TITLE_RE = re.compile(r"《([^》]{4,80})》")


def definition_pairs(text: str) -> list:
    """The (term, definition) pairs a text states.

    The pattern is the one the V1 context resolver used: a term that is
    introduced by 是指 or 系指.  It is deterministic and it never calls a
    model.
    """
    found: list = []
    seen: set = set()
    for pattern in _DEFINITION_PATTERNS:
        for match in pattern.finditer(text or ""):
            term = match.group(1).strip()
            definition = match.group(2).strip()
            if not term or not definition:
                continue
            key = "".join(term.split())
            if not key or key in seen:
                continue
            seen.add(key)
            found.append((term, definition))
    return found


@dataclass
class ContextBundle:
    """The context of one clause: definitions, references and siblings."""

    item_id: str
    definitions: list = field(default_factory=list)
    references: list = field(default_factory=list)
    siblings: list = field(default_factory=list)

    def lines(self) -> list:
        out = []
        for term, definition, origin in self.definitions:
            out.append("定义 [" + origin + "] " + term + ": " + definition[:200])
        for title, quote, doc_id in self.references:
            out.append("引用制度 [" + doc_id + "] 《" + title + "》: " + quote[:200])
        for sibling in self.siblings:
            out.append("同章条款: " + sibling[:200])
        return out


class ContextResolver:
    """Resolves the context of every clause of the frozen domain.

    The resolver reads the existing texts only.  It never re-parses a
    regulation and never calls a model.
    """

    def __init__(
        self,
        clauses: Sequence,
        *,
        sibling_limit: int = 3,
        definition_limit: int = 10,
    ) -> None:
        self.clauses = list(clauses)
        self.sibling_limit = sibling_limit
        self.definition_limit = definition_limit
        self.by_id = {clause.item_id: clause for clause in self.clauses}
        self.by_doc: dict = {}
        self.by_chapter: dict = {}
        for clause in self.clauses:
            self.by_doc.setdefault(clause.doc_id, []).append(clause)
            chapter = tuple(clause.article_path[:-1])
            self.by_chapter.setdefault((clause.doc_id, chapter), []).append(clause)
        self.titles: dict = {}
        for clause in self.clauses:
            if clause.doc_title:
                self.titles.setdefault(clause.doc_title, clause.doc_id)

    def resolve(self, clause) -> ContextBundle:
        bundle = ContextBundle(item_id=clause.item_id)
        seen: set = set()
        texts = [clause.text]
        for sibling in self.by_chapter.get((clause.doc_id, tuple(clause.article_path[:-1])), []):
            if sibling.item_id != clause.item_id:
                texts.append(sibling.text)
        for text in texts:
            for term, definition in definition_pairs(text):
                key = "".join(term.split())
                if key in seen or len(bundle.definitions) >= self.definition_limit:
                    continue
                if key not in "".join(clause.text.split()):
                    continue
                seen.add(key)
                bundle.definitions.append((term, definition, "same_chapter"))
        for title in _TITLE_RE.findall(clause.text or ""):
            doc_id = self.titles.get(title)
            if doc_id is None:
                continue
            for other in self.by_doc.get(doc_id, [])[:3]:
                for term, definition in definition_pairs(other.text):
                    bundle.references.append((title, term + ": " + definition, doc_id))
                    break
                break
        siblings: list = []
        seen_siblings: set = set()
        for other in self.by_chapter.get(
            (clause.doc_id, tuple(clause.article_path[:-1])), []
        ):
            if other.item_id == clause.item_id:
                continue
            key = "".join(other.text.split())
            if key in seen_siblings:
                continue
            seen_siblings.add(key)
            siblings.append(other.text)
        bundle.siblings = siblings[: self.sibling_limit]
        return bundle


# --------------------------------------------------------------------- freeze


@dataclass
class FrozenDomain:
    """The frozen scope of one run.

    The freeze is the contract between the inventory and the run: the
    exact document ids, the exact item ids, their hashes, the number of
    items of each side and the reason of every inclusion and exclusion.
    Nothing is selected by a keyword filter at run time, and no historical
    label is read.
    """

    domain_id: str
    title: str
    documents: list
    items: list
    item_hashes: dict
    context_documents: list
    reasons: dict
    n_total: int = 0
    n_internal: int = 0
    n_external: int = 0
    manifest_hash: str = ""

    def to_dict(self) -> dict:
        return {
            "domain_id": self.domain_id,
            "title": self.title,
            "documents": list(self.documents),
            "context_documents": list(self.context_documents),
            "reasons": dict(self.reasons),
            "n_total": self.n_total,
            "n_internal": self.n_internal,
            "n_external": self.n_external,
            "manifest_hash": self.manifest_hash,
            "item_ids": list(self.items),
            "item_hashes": dict(self.item_hashes),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FrozenDomain":
        """Read a frozen domain back from its artefact."""
        return cls(
            domain_id=data.get("domain_id", ""),
            title=data.get("title", ""),
            documents=list(data.get("documents", [])),
            items=list(data.get("item_ids", [])),
            item_hashes=dict(data.get("item_hashes", {})),
            context_documents=list(data.get("context_documents", [])),
            reasons=dict(data.get("reasons", {})),
            n_total=int(data.get("n_total", 0)),
            n_internal=int(data.get("n_internal", 0)),
            n_external=int(data.get("n_external", 0)),
            manifest_hash=data.get("manifest_hash", ""),
        )


def freeze_corpus(
    reader: CorpusReader,
    *,
    include_doc_ids: Sequence[str],
    reasons: Optional[dict] = None,
    context_doc_ids: Sequence[str] = (),
    title: str = "",
    domain_id: str = "v2-procurement",
    include_item_ids: Sequence[str] = (),
    item_reasons: Optional[dict] = None,
) -> FrozenDomain:
    """Freeze the domain: the documents, the items and their hashes.

    Every included and every excluded document carries a reason.  The
    item ids and their content hashes are recorded, so that a later run
    can prove that it used exactly the same input.

    The item selection is explicit as well.  The development preflight
    names the exact items it uses, and every one of them carries a
    reason, so that a sample is never chosen by a keyword filter at run
    time.
    """
    reasons = dict(reasons or {})
    item_reasons = dict(item_reasons or {})
    inventory = {record.doc_id: record for record in reader.inventory()}
    included = [doc_id for doc_id in include_doc_ids if doc_id in inventory]
    clauses = reader.load_clauses(included)
    if include_item_ids:
        wanted = set(include_item_ids)
        available = {clause.item_id for clause in clauses}
        missing = sorted(wanted - available)
        if missing:
            raise ValueError(
                "the frozen item ids are not in the included documents: "
                + ", ".join(missing[:10])
            )
        clauses = [clause for clause in clauses if clause.item_id in wanted]
    documents = []
    for doc_id in included:
        record = inventory[doc_id]
        documents.append(
            {
                "doc_id": doc_id,
                "title": record.title,
                "side": record.side.value,
                "relative_path": record.relative_path,
                "item_count": sum(1 for c in clauses if c.doc_id == doc_id),
                "included": True,
                "reason": reasons.get(doc_id, "selected by the frozen configuration"),
            }
        )
    for doc_id, record in sorted(inventory.items()):
        if doc_id in included:
            continue
        documents.append(
            {
                "doc_id": doc_id,
                "title": record.title,
                "side": record.side.value,
                "relative_path": record.relative_path,
                "item_count": record.item_count,
                "included": False,
                "reason": reasons.get(doc_id, "not part of the frozen business domain"),
            }
        )
    item_hashes = {clause.item_id: clause.content_hash for clause in clauses}
    n_internal = sum(1 for c in clauses if c.side.value == "internal")
    n_external = sum(1 for c in clauses if c.side.value == "external")
    payload = {
        "domain_id": domain_id,
        "title": title,
        "documents": sorted(documents, key=lambda d: d["doc_id"]),
        "items": sorted(clause.item_id for clause in clauses),
        "item_hashes": item_hashes,
        "item_reasons": {
            item_id: item_reasons.get(item_id, "selected by the frozen configuration")
            for item_id in sorted(clause.item_id for clause in clauses)
        },
    }
    manifest_hash = content_hash(payload)
    return FrozenDomain(
        domain_id=domain_id,
        title=title,
        documents=payload["documents"],
        items=payload["items"],
        item_hashes=item_hashes,
        context_documents=list(context_doc_ids),
        reasons=reasons,
        n_total=len(clauses),
        n_internal=n_internal,
        n_external=n_external,
        manifest_hash=manifest_hash,
    )

