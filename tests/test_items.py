import hashlib
import json

from policy_comparison.items import load_sample


def test_load_sample_is_deterministic_and_preserves_coordinates(tmp_path):
    docs = [
        {"id": "e", "side": "upper", "relative_path": "external/a.pdf", "sha256": "rev-e", "included": True},
        {"id": "i", "side": "lower", "relative_path": "internal/a.pdf", "sha256": "rev-i", "included": True},
    ]
    (tmp_path / "manifest.json").write_text(json.dumps({"documents": docs}), encoding="utf-8")
    for did, row in [("e", {"id": "eid", "node_id": "n1", "source_chunk_id": "c1", "source_text": "external text", "regulation": {"regulation_name": "T", "node_path": "Art 1"}}), ("i", {"id": "iid", "source_text": "internal text", "regulation": {"node_path": "Art 2"}})]:
        folder = tmp_path / "atoms-glm" / did
        folder.mkdir(parents=True)
        (folder / "atoms.json").write_text(json.dumps({"version": "v1", "rows": [row]}), encoding="utf-8")
    got = load_sample(tmp_path, 1)
    assert [x["side"] for x in got] == ["external", "internal"]
    assert got[0]["source_span"] == {"node_id": "n1", "source_chunk_id": "c1", "artifact_row_index": 0}
    assert got[1]["source_span"] == {"node_id": None, "source_chunk_id": None, "artifact_row_index": 0}
    assert got[0]["content_hash"] == hashlib.sha256(b"external text").hexdigest()
    assert load_sample(tmp_path, 1) == got
    json.dumps(got, ensure_ascii=False)
