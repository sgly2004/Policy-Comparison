"""M0 ingestion and CLI tests (Issue #1 / M0-02, M0-04).

These run without API keys and without the private corpus; the real-corpus
import is exercised by ``artifacts/local`` runs recorded in the acceptance
receipt.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from policy_comparison.cli import main
from policy_comparison.ingestion import AtomsGlmAdapter, load_items_jsonl
from policy_comparison.schemas import Item, Side, SourceSpan


def _write_atoms(root: Path, doc_id: str, rows: list[dict], tree: dict | None) -> None:
    atoms_dir = root / "atoms-glm" / doc_id
    atoms_dir.mkdir(parents=True, exist_ok=True)
    (atoms_dir / "atoms.json").write_text(
        json.dumps({"version": "v1", "rows": rows}, ensure_ascii=False),
        encoding="utf-8",
    )
    if tree is not None:
        tdir = root / "structure-candidates" / doc_id
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "tree.json").write_text(
            json.dumps({"document_id": doc_id, "tree": tree}, ensure_ascii=False),
            encoding="utf-8",
        )


def _manifest(root: Path, docs: list[dict]) -> None:
    (root / "manifest.json").write_text(
        json.dumps({"documents": docs}, ensure_ascii=False), encoding="utf-8"
    )


@pytest.fixture()
def fake_root(tmp_path: Path) -> Path:
    root = tmp_path / "extract"
    body = "采购金额超过200万元的，应当报总经理审批。"
    tree = {
        "id": "doc1",
        "title": "doc",
        "children": [
            {
                "id": "doc1:1",
                "title": "第一条",
                "own_content": [{"line": 1, "text": body}],
                "children": [],
            }
        ],
    }
    _write_atoms(
        root,
        "doc1",
        [
            {
                "id": "doc1:atom0",
                "source_text": "## 第一条\n" + body + "\n",
                "regulation": {
                    "regulation_name": "测试办法",
                    "node_path": "测试办法 / 第一条",
                    "enforcement_authority": ["财务部", "审计部"],
                    "scope": {"what_it_covers": ""},
                    "jurisdiction": {"applicable_entities": ["集团总部"]},
                    "domain": {"primary_domain": "采购", "sub_domains": []},
                    "requirements": {"references": ["测试办法 / 第二条"]},
                },
            }
        ],
        tree,
    )
    _manifest(root, [{"id": "doc1", "side": "upper", "included": True, "sha256": "abc"}])
    return root


def test_adapter_imports_all_items_without_a_per_side_cap(fake_root: Path):
    """The adapter must not truncate the import to a fixed number of items."""
    report = AtomsGlmAdapter(fake_root).import_items()
    assert len(report.items) == 1
    assert report.atoms_seen == 1
    assert not report.issues


def test_adapter_produces_document_anchored_codepoint_spans(fake_root: Path):
    report = AtomsGlmAdapter(fake_root).import_items()
    item = report.items[0]
    assert item.source_span.basis == "codepoint"
    doc_text = report.document_texts["doc1"]
    anchored = doc_text[item.source_span.start : item.source_span.end]
    assert "总经理审批" in anchored


def test_backlink_verification_succeeds_for_imported_items(fake_root: Path):
    report = AtomsGlmAdapter(fake_root).import_items()
    for item in report.items:
        ok, detail = item.verify_backlink(report.document_texts[item.doc_id])
        assert ok, f"{item.id}: {detail}"


def test_backlink_verification_detects_tampering(fake_root: Path):
    report = AtomsGlmAdapter(fake_root).import_items()
    item = report.items[0]
    tampered = item.model_copy(update={"text": "完全不同的条文内容。"})
    ok, detail = tampered.verify_backlink(report.document_texts[item.doc_id])
    assert not ok
    assert "not present" in detail


def test_list_valued_authority_and_scope_facets_are_modelled(fake_root: Path):
    report = AtomsGlmAdapter(fake_root).import_items()
    item = report.items[0]
    assert item.authorities == ("财务部", "审计部")
    assert item.authority is None
    assert "集团总部" in item.scope_facets
    assert item.references == ("测试办法 / 第二条",)


def test_missing_anchor_is_reported_not_dropped(tmp_path: Path):
    root = tmp_path / "extract"
    _write_atoms(
        root,
        "doc1",
        [{"id": "doc1:atom0", "source_text": "## 第一条\n完全无法对应的正文内容。\n"}],
        None,
    )
    _manifest(root, [{"id": "doc1", "side": "upper", "included": True, "sha256": "abc"}])
    report = AtomsGlmAdapter(root).import_items()
    assert not report.items
    assert [i.code.value for i in report.issues] == ["MISSING_ANCHOR"]


def test_duplicate_item_ids_are_reported(tmp_path: Path):
    root = tmp_path / "extract"
    body = "正文。"
    tree = {
        "id": "d",
        "title": "d",
        "children": [
            {"id": "d:1", "title": "t", "own_content": [{"line": 1, "text": body}], "children": []}
        ],
    }
    _write_atoms(
        root,
        "d",
        [
            {"id": "dup", "source_text": body},
            {"id": "dup", "source_text": body},
        ],
        tree,
    )
    _manifest(root, [{"id": "d", "side": "upper", "included": True, "sha256": "s"}])
    report = AtomsGlmAdapter(root).import_items()
    assert len(report.items) == 1
    assert "DUPLICATE_ID" in [i.code.value for i in report.issues]


def test_jsonl_roundtrip_and_duplicate_detection(tmp_path: Path):
    items = [
        Item(
            id="I1",
            side=Side.INTERNAL,
            doc_id="D1",
            doc_version="v1",
            text="条文",
            source_span=SourceSpan(start=0, end=2),
            content_hash="x",
        )
    ]
    path = tmp_path / "items.jsonl"
    path.write_text(
        json.dumps(items[0].model_dump(mode="json"), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    loaded, report = load_items_jsonl(path)
    assert report.ok
    assert loaded[0].id == "I1"

    # a duplicate id must be reported, not silently accepted
    path.write_text(
        "\n".join(
            [
                json.dumps(items[0].model_dump(mode="json"), ensure_ascii=False),
                json.dumps(items[0].model_dump(mode="json"), ensure_ascii=False),
            ]
        ),
        encoding="utf-8",
    )
    loaded, report = load_items_jsonl(path)
    assert len(loaded) == 1
    assert "DUPLICATE_ID" in report.codes


def test_cli_validate_items_runs_end_to_end(fake_root: Path, tmp_path: Path, capsys):
    store = tmp_path / "items.sqlite"
    out = tmp_path / "items.jsonl"
    code = main(
        [
            "validate-items",
            "--atoms-root",
            str(fake_root),
            "--store",
            str(store),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["items"] == 1
    assert payload["backlink_failures"] == 0
    assert out.exists()


def test_cli_export_schema_covers_every_contract_type(tmp_path: Path):
    out = tmp_path / "schema.json"
    assert main(["export-schema", "--out", str(out)]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    for name in (
        "Item",
        "Concept",
        "Mention",
        "Relation",
        "Fact",
        "Expr",
        "Norm",
        "CheckResult",
    ):
        assert name in payload["schemas"]
    assert "discriminator" in json.dumps(payload["schemas"]["Expr"])
