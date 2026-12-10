from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def load_sample(input_dir: Path, per_side: int = 3) -> list[dict[str, Any]]:
    """Load a deterministic, bounded sample of atom rows from both sides.

    Source coordinates are artifact node/chunk identifiers, never inferred character offsets.
    """
    if per_side <= 0:
        raise ValueError("per_side must be positive")
    root = Path(input_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    docs = {d["id"]: d for d in manifest.get("documents", []) if d.get("included", True)}
    side_docs: dict[str, list[dict[str, Any]]] = {"external": [], "internal": []}
    for doc in docs.values():
        side = {"upper": "external", "lower": "internal"}.get(doc.get("side"))
        if side:
            side_docs[side].append(doc)
    items: list[dict[str, Any]] = []
    for side in ("external", "internal"):
        count = 0
        ordered_docs = sorted(side_docs[side], key=lambda d: (not any(k in d.get("relative_path", "") for k in ("采购", "审批")), d.get("relative_path", ""), d["id"]))
        for doc in ordered_docs:
            p = root / "atoms-glm" / doc["id"] / "atoms.json"
            if not p.is_file():
                continue
            payload = json.loads(p.read_text(encoding="utf-8"))
            for row_index, row in enumerate(payload.get("rows", [])):
                source_text = row.get("source_text")
                if not isinstance(source_text, str) or not source_text.strip():
                    continue
                reg = row.get("regulation") or {}
                node_id = row.get("node_id")
                chunk_id = row.get("source_chunk_id")
                coordinate = {"node_id": node_id, "source_chunk_id": chunk_id}
                coordinate["artifact_row_index"] = row_index
                title = reg.get("regulation_name") or Path(doc.get("relative_path", "")).stem
                items.append({
                    "id": str(row.get("id") or f"{doc['id']}:row:{row_index}"),
                    "side": side,
                    "doc_id": doc["id"],
                    "doc_version": payload.get("version") or doc.get("sha256"),
                    "title": title,
                    "article_path": reg.get("node_path") or "",
                    "text": source_text,
                    "source_span": coordinate,
                    "context": {"artifact": "atoms-glm", "row_index": row_index},
                    "references": [],
                    "content_hash": hashlib.sha256(source_text.encode("utf-8")).hexdigest(),
                })
                count += 1
                if count >= per_side:
                    break
            if count >= per_side:
                break
        if count < per_side:
            raise ValueError(f"insufficient {side} items: requested {per_side}, found {count}")
    return items
