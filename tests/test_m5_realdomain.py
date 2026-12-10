"""Test the real-data adapter on synthetic source artifacts only."""

import json
from pathlib import Path

import pytest

from policy_comparison.builder import lit
from policy_comparison.evaluation.realdomain import evaluate_frozen_ir, freeze_domain
from policy_comparison.schemas import (
    BOOL_TYPE,
    EvidenceRef,
    InterpretationStatus,
    Modality,
    Norm,
    RegistrySnapshot,
    Side,
    SourceSpan,
)
from tests.test_m0_ingestion import _manifest, _write_atoms


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8",
    )


@pytest.fixture()
def corpus(tmp_path: Path) -> Path:
    docs = [
        {"id": "I", "side": "lower", "relative_path": "采购管理制度.pdf"},
        *({"id": f"E{n}", "side": "upper", "relative_path": f"采购办法{n}.pdf"}
          for n in range(3)),
    ]
    for doc in docs:
        rows = []
        paragraphs = []
        for i in range(6):
            text = f"第{i + 1}项采购应取得审批。"
            rows.append({
                "id": f"{doc['id']}:{i}",
                "source_text": text,
                "regulation": {"requirements": {"mandatory_obligations": ["取得审批"]}},
            })
            paragraphs.append({"line": i, "text": text})
        if doc["id"] == "E0":
            rows.append({**rows[0], "id": "E0:alias"})
        _write_atoms(tmp_path, doc["id"], rows, {"own_content": paragraphs})
    _manifest(tmp_path, docs)
    _write_rows(tmp_path / "judge150-truth-v2.jsonl", [
        {"cid": 1, "qid": "I:0", "did": "E0:0", "truth_diff": 0, "truth_type": "非差异"},
        {"cid": 2, "qid": "I:1", "did": "E1:0", "truth_diff": 1, "truth_type": "明确冲突"},
        {"cid": 3, "qid": "I:1", "did": "E1:1", "truth_diff": 0, "truth_type": "上下位一致"},
    ])
    _write_rows(tmp_path / "review-conflicts.jsonl", [
        {"query_id": "I:0", "doc_id": "E0:0"},
        {"query_id": "I:2", "doc_id": "E0:1"},
        {"query_id": "I:3", "doc_id": "E0:1"},
    ])
    return tmp_path


def test_freeze_uses_unique_clause_direction_and_pair_overlap(corpus):
    evidence, packet = freeze_domain(corpus, sample_size=3)
    assert evidence["corpus"]["item_backlinks_passed"] == 25
    historical = evidence["historical"]
    assert historical["rows"] == 3
    assert historical["distinct_internal_qids"] == 2
    assert historical["old_output_distinct_pairs"] == 3
    assert historical["exact_pair_overlap"] == 1
    assert historical["historical_internal_only_absent_from_old_query_ids"] == ["I:1"]
    assert historical["matched_pair_historical_types"] == {"非差异": 1}
    assert historical["overall_recall"] is None
    assert not historical["historical_human_review_provenance_verified"]
    assert evidence["independent"]["independent_frame_count"] == 14
    assert evidence["independent"]["independent_labels_available"] == 0
    ids = {row["target"]["item_id"] for row in packet}
    assert len(ids) == 3
    assert ids.isdisjoint({"E0:0", "E0:1", "E0:alias", "E1:0", "E1:1"})
    assert all(id_.startswith("E") for id_ in ids)
    assert all(row["expected_disposition"] is None and row["reviewer"] is None for row in packet)
    assert all("historical" not in row for row in packet)
    independent = evidence["independent"]
    assert not set(independent["test_document_ids"]) & set(independent["development_document_ids"])
    assert freeze_domain(corpus, sample_size=3) == (evidence, packet)


def test_typed_ir_retains_zero_attempt_and_conditional_targets(corpus):
    evidence, packet = freeze_domain(corpus, sample_size=3)
    source_id = packet[0]["target"]["item_id"]
    ref = EvidenceRef(item_id=source_id, span=SourceSpan(start=0, end=2))
    target = Norm(
        rule_id="target",
        item_ids=(source_id,),
        side=Side.EXTERNAL,
        modality=Modality.OBLIGATION,
        consequent=lit(True, BOOL_TYPE, (ref,)),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ref,),
    )
    wrong_side = target.model_copy(update={"rule_id": "mismatch", "side": Side.INTERNAL})
    bundle = {
        "freeze_sha256": evidence["freeze_sha256"],
        "registry": RegistrySnapshot().model_dump(mode="json"),
        "norms": [norm.model_dump(mode="json") for norm in (target, wrong_side)],
    }
    report = evaluate_frozen_ir(corpus, evidence, bundle, artifact_dir=corpus / "solver")
    assert report["norms_input"] == 2
    assert report["norms_accepted"] == 1
    assert report["norms_rejected"] == {"mismatch": ["source_side_mismatch"]}
    assert report["targets_total"] == report["targets_unknown"] == 3
    assert report["targets_with_solver_attempts"] == 1
    assert report["atomic_check_status_agreement"] == {"matched": 1, "total": 1}
    assert report["business_precision_recall_f1"] is None
    result = report["raw_predictions"][source_id]
    assert result["disposition"] == "unknown"
    assert result["atomic_targets"][0]["slice"]["checks"]["counterexample"] == "unsat"

    bundle["freeze_sha256"] = "wrong"
    with pytest.raises(ValueError, match="frozen source"):
        evaluate_frozen_ir(corpus, evidence, bundle, artifact_dir=corpus / "solver")


def test_invalid_historical_pair_orientation_is_explicit(corpus):
    _write_rows(corpus / "judge150-truth-v2.jsonl", [
        {"cid": 1, "qid": "E0:0", "did": "I:0", "truth_diff": 0, "truth_type": "非差异"},
    ])
    with pytest.raises(ValueError, match="unexpected direction"):
        freeze_domain(corpus, sample_size=3)
