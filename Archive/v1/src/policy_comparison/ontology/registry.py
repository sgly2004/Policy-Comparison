"""SQLite persistence of the concept registry (Issue #2 / M1).

The shared store (policy_comparison.storage) owns the items and the norms;
this module owns the *registry* tables and uses its own table prefix so that
both can live in the same SQLite file without colliding.

Tables: concept, alias, mention, relation, evidence, revision, redirect plus
a snapshot history table that keeps the old versions and their hashes.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from ..hashing import snapshot_hash
from ..schemas import (
    Concept,
    Fact,
    Mention,
    Relation,
    RegistrySnapshot,
)
from .types import RegistryDelta, Unknown

SCHEMA = """
CREATE TABLE IF NOT EXISTS m1_concept (
    id TEXT PRIMARY KEY,
    canonical_name TEXT NOT NULL,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    revision INTEGER NOT NULL,
    replaced_by TEXT,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS m1_alias (
    concept_id TEXT NOT NULL,
    alias TEXT NOT NULL,
    PRIMARY KEY (concept_id, alias)
);
CREATE TABLE IF NOT EXISTS m1_mention (
    item_id TEXT NOT NULL,
    span_start INTEGER NOT NULL,
    span_end INTEGER NOT NULL,
    surface TEXT NOT NULL,
    concept_id TEXT,
    status TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (item_id, span_start, span_end, surface)
);
CREATE TABLE IF NOT EXISTS m1_relation (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    lhs TEXT NOT NULL,
    rhs TEXT NOT NULL,
    status TEXT NOT NULL,
    revision INTEGER NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS m1_evidence (
    relation_id TEXT,
    concept_id TEXT,
    item_id TEXT,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS m1_revision (
    revision INTEGER PRIMARY KEY,
    snapshot_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS m1_snapshot (
    revision INTEGER PRIMARY KEY,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS m1_redirect (
    from_id TEXT PRIMARY KEY,
    to_id TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS m1_alias_alias ON m1_alias (alias);
CREATE INDEX IF NOT EXISTS m1_mention_concept ON m1_mention (concept_id);
CREATE INDEX IF NOT EXISTS m1_relation_lhs ON m1_relation (lhs);
"""


def _dump(model) -> str:
    return json.dumps(model.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)


@dataclass
class RegistryStore:
    """SQLite persistence of the concept registry."""

    path: Path

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "RegistryStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- writing ---------------------------------------------------------
    def save_snapshot(
        self,
        snapshot: RegistrySnapshot,
        *,
        delta: Optional[RegistryDelta] = None,
        created_at: str = "",
    ) -> str:
        """Atomically replace the registry contents and record the revision."""
        digest = snapshot.snapshot_hash or snapshot_hash(snapshot)
        cur = self.conn.cursor()
        try:
            cur.execute("BEGIN IMMEDIATE")
            latest = cur.execute("SELECT MAX(revision) FROM m1_revision").fetchone()[0]
            if latest is not None and snapshot.revision < latest:
                raise ValueError("cannot replace a newer registry revision")
            existing = cur.execute(
                "SELECT snapshot_hash FROM m1_revision WHERE revision = ?",
                (snapshot.revision,),
            ).fetchone()
            if existing and existing["snapshot_hash"] != digest:
                raise ValueError("registry revision already refers to a different snapshot")
            cur.execute(
                "INSERT OR REPLACE INTO m1_snapshot (revision, payload) VALUES (?, ?)",
                (snapshot.revision, _dump(snapshot.model_copy(update={"snapshot_hash": digest}))),
            )
            for table in (
                "m1_concept",
                "m1_alias",
                "m1_mention",
                "m1_relation",
                "m1_evidence",
                "m1_redirect",
            ):
                cur.execute("DELETE FROM " + table)
            cur.executemany(
                "INSERT INTO m1_concept (id, canonical_name, kind, status, revision, replaced_by, payload)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        c.id,
                        c.canonical_name,
                        c.kind.value,
                        c.status.value,
                        c.revision,
                        c.replaced_by,
                        _dump(c),
                    )
                    for c in snapshot.concepts
                ],
            )
            alias_rows = []
            for c in snapshot.concepts:
                for alias in c.aliases:
                    alias_rows.append((c.id, alias))
            cur.executemany(
                "INSERT OR REPLACE INTO m1_alias (concept_id, alias) VALUES (?, ?)",
                alias_rows,
            )
            cur.executemany(
                "INSERT OR REPLACE INTO m1_mention (item_id, span_start, span_end, surface, concept_id, status, payload)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        m.item_id,
                        m.span.start,
                        m.span.end,
                        m.surface,
                        m.concept_id,
                        m.status.value,
                        _dump(m),
                    )
                    for m in snapshot.mentions
                ],
            )
            cur.executemany(
                "INSERT OR REPLACE INTO m1_relation (id, type, lhs, rhs, status, revision, payload)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        r.id,
                        r.type.value,
                        r.lhs,
                        r.rhs,
                        r.status.value,
                        r.revision,
                        _dump(r),
                    )
                    for r in snapshot.relations
                ],
            )
            evidence_rows = []
            for r in snapshot.relations:
                for ev in r.evidence:
                    evidence_rows.append((r.id, None, ev.item_id, _dump(ev)))
            for c in snapshot.concepts:
                for ev in c.evidence:
                    evidence_rows.append((None, c.id, ev.item_id, _dump(ev)))
            cur.executemany(
                "INSERT INTO m1_evidence (relation_id, concept_id, item_id, payload) VALUES (?, ?, ?, ?)",
                evidence_rows,
            )
            redirects = [(c.id, c.replaced_by) for c in snapshot.concepts if c.replaced_by]
            cur.executemany(
                "INSERT OR REPLACE INTO m1_redirect (from_id, to_id) VALUES (?, ?)",
                redirects,
            )
            cur.execute(
                "INSERT OR REPLACE INTO m1_revision (revision, snapshot_hash, created_at, payload)"
                " VALUES (?, ?, ?, ?)",
                (
                    snapshot.revision,
                    digest,
                    created_at,
                    json.dumps(
                        delta.summary() if delta is not None else {},
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                ),
            )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        return digest

    # -- reading ---------------------------------------------------------
    def load_snapshot(self, revision: Optional[int] = None) -> RegistrySnapshot:
        if revision is None:
            saved = self.conn.execute(
                "SELECT payload FROM m1_snapshot ORDER BY revision DESC LIMIT 1"
            ).fetchone()
        else:
            saved = self.conn.execute(
                "SELECT payload FROM m1_snapshot WHERE revision = ?", (revision,)
            ).fetchone()
        if saved:
            return RegistrySnapshot.model_validate_json(saved["payload"])
        if revision is not None:
            raise KeyError(f"registry snapshot revision {revision} is unavailable")
        # Older stores retained the current records and the revision hashes.
        concepts = [
            Concept.model_validate_json(r["payload"])
            for r in self.conn.execute(
                "SELECT payload FROM m1_concept ORDER BY id"
            ).fetchall()
        ]
        mentions = [
            Mention.model_validate_json(r["payload"])
            for r in self.conn.execute(
                "SELECT payload FROM m1_mention ORDER BY rowid"
            ).fetchall()
        ]
        relations = [
            Relation.model_validate_json(r["payload"])
            for r in self.conn.execute(
                "SELECT payload FROM m1_relation ORDER BY id"
            ).fetchall()
        ]
        row = self.conn.execute(
            "SELECT revision FROM m1_revision ORDER BY revision DESC LIMIT 1"
        ).fetchone()
        revision = int(row["revision"]) if row else 0
        snapshot = RegistrySnapshot(
            revision=revision,
            concepts=tuple(concepts),
            mentions=tuple(mentions),
            relations=tuple(relations),
            facts=(),
        )
        return snapshot.model_copy(update={"snapshot_hash": snapshot_hash(snapshot)})

    def revisions(self) -> list[dict]:
        """The retained history of the registry (revision + snapshot hash)."""
        rows = self.conn.execute(
            "SELECT revision, snapshot_hash, created_at, payload FROM m1_revision ORDER BY revision"
        ).fetchall()
        out = []
        for row in rows:
            try:
                payload = json.loads(row["payload"])
            except (TypeError, ValueError):
                payload = {}
            out.append(
                {
                    "revision": int(row["revision"]),
                    "snapshot_hash": row["snapshot_hash"],
                    "created_at": row["created_at"],
                    "summary": payload,
                }
            )
        return out

    def aliases(self) -> dict[str, list[str]]:
        rows = self.conn.execute(
            "SELECT concept_id, alias FROM m1_alias ORDER BY concept_id, alias"
        ).fetchall()
        out: dict[str, list[str]] = {}
        for row in rows:
            out.setdefault(row["concept_id"], []).append(row["alias"])
        return out

    def redirects(self) -> dict[str, str]:
        rows = self.conn.execute("SELECT from_id, to_id FROM m1_redirect").fetchall()
        return {row["from_id"]: row["to_id"] for row in rows}


def resolve(symbol_id: str, snapshot: RegistrySnapshot) -> Concept | Unknown:
    """Resolve a symbol id to a concept, following the redirects.

    Returns the Unknown marker when the id is not in the snapshot and no
    redirect chain leads to a concept.
    """
    concepts = snapshot.concept_map()
    seen: set[str] = set()
    current = symbol_id
    while current and current not in seen:
        seen.add(current)
        concept = concepts.get(current)
        if concept is None:
            break
        if concept.status.value == "deprecated" and concept.replaced_by:
            current = concept.replaced_by
            continue
        return concept
    return Unknown(
        symbol_id=symbol_id,
        reason="symbol id is not present in the registry snapshot",
    )


def build_snapshot(
    concepts: Iterable[Concept],
    mentions: Iterable[Mention] = (),
    relations: Iterable[Relation] = (),
    facts: Iterable[Fact] = (),
    revision: int = 0,
) -> RegistrySnapshot:
    """Build a frozen snapshot and fill in its hash."""
    snapshot = RegistrySnapshot(
        revision=revision,
        concepts=tuple(sorted(concepts, key=lambda c: c.id)),
        mentions=tuple(sorted(mentions, key=lambda m: (m.item_id, m.span.start, m.span.end, m.surface))),
        relations=tuple(sorted(relations, key=lambda r: r.id)),
        facts=tuple(sorted(facts, key=lambda f: f.id)),
    )
    return snapshot.model_copy(update={"snapshot_hash": snapshot_hash(snapshot)})
