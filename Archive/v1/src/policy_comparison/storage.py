"""Persistence for items, norms and the concept registry.

Doc/03 requires SQLite plus a JSONL exchange format, deterministic snapshots
and atomic batch commits. This module owns both stores; no other module
writes SQL directly.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from .hashing import content_hash, snapshot_hash, text_hash
from .schemas import (
    Concept,
    Fact,
    Item,
    Mention,
    Norm,
    Relation,
    RegistrySnapshot,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id TEXT PRIMARY KEY,
    side TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    doc_version TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS norms (
    rule_id TEXT PRIMARY KEY,
    side TEXT NOT NULL,
    item_ids TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS concepts (
    id TEXT PRIMARY KEY,
    canonical_name TEXT NOT NULL,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    revision INTEGER NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS mentions (
    item_id TEXT NOT NULL,
    span_start INTEGER NOT NULL,
    span_end INTEGER NOT NULL,
    surface TEXT NOT NULL,
    concept_id TEXT,
    status TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (item_id, span_start, span_end, surface)
);
CREATE TABLE IF NOT EXISTS relations (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    lhs TEXT NOT NULL,
    rhs TEXT NOT NULL,
    status TEXT NOT NULL,
    revision INTEGER NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS facts (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def _dump(model) -> str:
    return json.dumps(model.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)


@dataclass
class Store:
    """SQLite-backed store for items, norms and the registry."""

    path: Path

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- items ---------------------------------------------------------
    def put_items(self, items: Iterable[Item]) -> None:
        rows = [
            (
                i.id,
                i.side.value,
                i.doc_id,
                i.doc_version,
                _dump(i),
            )
            for i in items
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO items (id, side, doc_id, doc_version, payload) VALUES (?, ?, ?, ?, ?)",
            rows,
        )
        self.conn.commit()

    def get_item(self, item_id: str) -> Optional[Item]:
        row = self.conn.execute("SELECT payload FROM items WHERE id = ?", (item_id,)).fetchone()
        return Item.model_validate_json(row["payload"]) if row else None

    def all_items(self) -> list[Item]:
        rows = self.conn.execute("SELECT payload FROM items ORDER BY id").fetchall()
        return [Item.model_validate_json(r["payload"]) for r in rows]

    def item_ids(self) -> set[str]:
        rows = self.conn.execute("SELECT id FROM items").fetchall()
        return {r["id"] for r in rows}

    def item_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) c FROM items").fetchone()["c"])

    # -- norms ---------------------------------------------------------
    def put_norms(self, norms: Iterable[Norm]) -> None:
        rows = [
            (
                n.rule_id,
                n.side.value,
                json.dumps(list(n.item_ids), ensure_ascii=False),
                _dump(n),
            )
            for n in norms
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO norms (rule_id, side, item_ids, payload) VALUES (?, ?, ?, ?)",
            rows,
        )
        self.conn.commit()

    def all_norms(self) -> list[Norm]:
        rows = self.conn.execute("SELECT payload FROM norms ORDER BY rule_id").fetchall()
        return [Norm.model_validate_json(r["payload"]) for r in rows]

    # -- registry ------------------------------------------------------
    def put_snapshot(self, snapshot: RegistrySnapshot) -> None:
        """Atomically replace the registry contents with the given snapshot."""
        cur = self.conn.cursor()
        try:
            cur.execute("BEGIN")
            for table in ("concepts", "mentions", "relations", "facts"):
                cur.execute(f"DELETE FROM {table}")
            cur.executemany(
                "INSERT INTO concepts (id, canonical_name, kind, status, revision, payload) VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        c.id,
                        c.canonical_name,
                        c.kind.value,
                        c.status.value,
                        c.revision,
                        _dump(c),
                    )
                    for c in snapshot.concepts
                ],
            )
            cur.executemany(
                "INSERT INTO mentions (item_id, span_start, span_end, surface, concept_id, status, payload) VALUES (?, ?, ?, ?, ?, ?, ?)",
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
                "INSERT INTO relations (id, type, lhs, rhs, status, revision, payload) VALUES (?, ?, ?, ?, ?, ?, ?)",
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
            cur.executemany(
                "INSERT INTO facts (id, status, payload) VALUES (?, ?, ?)",
                [(f.id, f.status.value, _dump(f)) for f in snapshot.facts],
            )
            cur.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                ("snapshot_hash", snapshot.snapshot_hash or snapshot_hash(snapshot)),
            )
            cur.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                ("revision", str(snapshot.revision)),
            )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def load_snapshot(self) -> RegistrySnapshot:
        def _rows(table: str, model):
            rows = self.conn.execute(f"SELECT payload FROM {table} ORDER BY rowid").fetchall()
            return [model.model_validate_json(r["payload"]) for r in rows]

        concepts = _rows("concepts", Concept)
        mentions = _rows("mentions", Mention)
        relations = _rows("relations", Relation)
        facts = _rows("facts", Fact)
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", ("revision",)).fetchone()
        revision = int(row["value"]) if row else 0
        snap = RegistrySnapshot(
            revision=revision,
            concepts=tuple(concepts),
            mentions=tuple(mentions),
            relations=tuple(relations),
            facts=tuple(facts),
        )
        return snap.model_copy(update={"snapshot_hash": snapshot_hash(snap)})


def write_jsonl(path: Path, models: Iterable) -> None:
    """Write models to JSONL with deterministic key ordering."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for m in models:
            payload = m.model_dump(mode="json") if hasattr(m, "model_dump") else m
            fh.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: Path, model) -> list:
    """Read a JSONL file into models, skipping blank lines."""
    out = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(model.model_validate_json(line))
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return out


def item_from_dict(raw: dict) -> Item:
    """Build an Item from a loose dict, filling the content hash when absent."""
    data = dict(raw)
    data.setdefault("content_hash", text_hash(data.get("text", "")))
    return Item.model_validate(data)
