"""Deterministic serialisation and content hashing.

The contract requires that identical inputs produce identical serialisation
and identical snapshot hashes, independent of dict ordering or process.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from .schemas import RegistrySnapshot

def canonical_json(obj: Any) -> str:
    """Canonical JSON: sorted keys, no insignificant whitespace, UTF-8 kept."""
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump(mode="json")
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def content_hash(obj: Any) -> str:
    """SHA-256 of the canonical JSON encoding."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def text_hash(text: str) -> str:
    """SHA-256 of raw text (for Item.content_hash)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def snapshot_hash(snapshot: RegistrySnapshot) -> str:
    """Hash of the registry content, excluding the hash field itself."""
    payload = {
        "revision": snapshot.revision,
        "concepts": [c.model_dump(mode="json") for c in snapshot.concepts],
        "mentions": [m.model_dump(mode="json") for m in snapshot.mentions],
        "relations": [r.model_dump(mode="json") for r in snapshot.relations],
        "facts": [f.model_dump(mode="json") for f in snapshot.facts],
    }
    return content_hash(payload)


def hash_file(path: str) -> str:
    """SHA-256 of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
