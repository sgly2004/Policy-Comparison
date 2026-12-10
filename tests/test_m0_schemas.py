"""M0 tests: typed IR validation, storage round-trip and adapter anchoring.

No API key and no network access is required.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from policy_comparison.builder import and_, apply, gt, lit, not_, or_, var
from policy_comparison.errors import ErrorCode
from policy_comparison.hashing import canonical_json, snapshot_hash
from policy_comparison.schemas import (
    Binder,
    ExprTypeKind,
    InterpretationStatus,
    Modality,
    Norm,
    Side,
    ValueType,
)
from policy_comparison.storage import Store, read_jsonl, write_jsonl
from policy_comparison.validation import check_rule_set, validate_norm, validate_snapshot

from tests.fixtures.gold_norms import (
    BOOL,
    CONCEPTS,
    ENTITY,
    FEN,
    GOLD_NORMS,
    ev,
)


@pytest.fixture()
def snapshot():
    from policy_comparison.schemas import RegistrySnapshot

    return RegistrySnapshot(revision=1, concepts=CONCEPTS)


def _norm(**kwargs) -> Norm:
    base = dict(
        rule_id="T1",
        item_ids=("EXT-T1",),
        side=Side.EXTERNAL,
        modality=Modality.OBLIGATION,
        binders=(Binder(name="p", type=ENTITY),),
        scope=apply("C_PURCHASE", [var("p", ENTITY, [ev("EXT-T1", 0, 5)])], BOOL, [ev("EXT-T1", 0, 5)]),
        consequent=apply(
            "C_APPROVED_BY_GM",
            [var("p", ENTITY, [ev("EXT-T1", 5, 10)])],
            BOOL,
            [ev("EXT-T1", 5, 10)],
        ),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("EXT-T1", 0, 10),),
    )
    base.update(kwargs)
    return Norm(**base)


# --- positive cases ----------------------------------------------------


def test_gold_norms_are_valid(snapshot):
    """Every hand-written gold norm must pass the validator."""
    failures = []
    for norm in GOLD_NORMS:
        report = validate_norm(norm, snapshot)
        if not report.ok:
            failures.append((norm.rule_id, report.codes))
    assert not failures, f"gold norms failed validation: {failures}"


def test_gold_norms_cover_all_modalities():
    modalities = {n.modality for n in GOLD_NORMS}
    assert modalities == {
        Modality.OBLIGATION,
        Modality.PROHIBITION,
        Modality.PERMISSION,
        Modality.CONSTITUTIVE,
    }


def test_gold_norms_count_at_least_15():
    assert len(GOLD_NORMS) >= 15


def test_gold_norms_include_exceptions_and_or():
    assert any(n.exceptions for n in GOLD_NORMS)
    assert any(n.consequent.op == "or" for n in GOLD_NORMS)
    assert any(n.consequent.op == "and" for n in GOLD_NORMS)


# --- negative cases ----------------------------------------------------


def test_unknown_symbol_is_rejected(snapshot):
    norm = _norm(
        consequent=apply(
            "C_DOES_NOT_EXIST",
            [var("p", ENTITY, [ev("EXT-T1", 5, 10)])],
            BOOL,
            [ev("EXT-T1", 5, 10)],
        )
    )
    report = validate_norm(norm, snapshot)
    assert not report.ok
    assert ErrorCode.UNKNOWN_SYMBOL.value in report.codes


def test_unbound_variable_is_rejected(snapshot):
    norm = _norm(
        consequent=apply(
            "C_APPROVED_BY_GM",
            [var("q", ENTITY, [ev("EXT-T1", 5, 10)])],
            BOOL,
            [ev("EXT-T1", 5, 10)],
        )
    )
    report = validate_norm(norm, snapshot)
    assert ErrorCode.UNBOUND_VARIABLE.value in report.codes


def test_arity_mismatch_is_rejected(snapshot):
    norm = _norm(
        consequent=apply("C_APPROVED_BY_GM", [], BOOL, [ev("EXT-T1", 5, 10)])
    )
    report = validate_norm(norm, snapshot)
    assert ErrorCode.ARITY_MISMATCH.value in report.codes


def test_unit_conflict_is_rejected(snapshot):
    """Comparing fen against day must be refused, not silently coerced."""
    norm = _norm(
        condition=gt(
            apply("C_AMOUNT", [var("p", ENTITY, [ev("EXT-T1", 5, 10)])], FEN, [ev("EXT-T1", 5, 10)]),
            lit(3, ValueType(kind=ExprTypeKind.DURATION, unit="day"), [ev("EXT-T1", 10, 15)]),
            [ev("EXT-T1", 5, 15)],
        )
    )
    report = validate_norm(norm, snapshot)
    assert ErrorCode.UNIT_CONFLICT.value in report.codes


def test_missing_evidence_is_rejected(snapshot):
    """A node without provenance must not be accepted."""
    norm = _norm(
        consequent=apply("C_APPROVED_BY_GM", [var("p", ENTITY)], BOOL)
    )
    report = validate_norm(norm, snapshot)
    assert ErrorCode.MISSING_SOURCE.value in report.codes


def test_unknown_item_is_rejected(snapshot):
    norm = _norm()
    report = validate_norm(norm, snapshot, known_item_ids={"SOME-OTHER-ITEM"})
    assert ErrorCode.UNKNOWN_ITEM.value in report.codes


def test_non_boolean_consequent_is_rejected(snapshot):
    norm = _norm(
        consequent=apply(
            "C_AMOUNT",
            [var("p", ENTITY, [ev("EXT-T1", 5, 10)])],
            FEN,
            [ev("EXT-T1", 5, 10)],
        )
    )
    report = validate_norm(norm, snapshot)
    assert ErrorCode.TYPE_MISMATCH.value in report.codes


def test_or_must_not_be_split_into_two_obligations(snapshot):
    """Two obligations sharing the same item and span are a mis-split."""
    a = _norm(rule_id="SPLIT-A")
    b = _norm(rule_id="SPLIT-B")
    report = check_rule_set([a, b], snapshot)
    assert ErrorCode.OR_MIS_SPLIT.value in report.codes


def test_validated_norm_with_unresolved_is_rejected():
    with pytest.raises(ValueError):
        Norm(
            rule_id="X",
            item_ids=("I",),
            side=Side.INTERNAL,
            modality=Modality.OBLIGATION,
            consequent=lit(True, BOOL),
            interpretation_status=InterpretationStatus.VALIDATED,
            unresolved=(
                __import__("policy_comparison.schemas", fromlist=["Unresolved"]).Unresolved(
                    id="U", reason="unknown exception boundary"
                ),
            ),
        )


# --- storage round-trip ------------------------------------------------


def test_item_jsonl_roundtrip(tmp_path):
    from policy_comparison.ingestion import load_items_jsonl
    from policy_comparison.schemas import Item, SourceSpan

    items = [
        Item(
            id="I1",
            side=Side.EXTERNAL,
            doc_id="D1",
            doc_version="v1",
            text="hello",
            source_span=SourceSpan(start=0, end=5),
            content_hash="x",
        )
    ]
    path = tmp_path / "items.jsonl"
    write_jsonl(path, items)
    loaded, report = load_items_jsonl(path)
    assert report.ok
    assert len(loaded) == 1
    assert loaded[0].id == "I1"
    # the item span locates the item inside its source document
    assert loaded[0].verify_backlink("hello world")[0] is True
    assert loaded[0].verify_backlink("goodbye")[0] is False


def test_sqlite_roundtrip_is_deterministic(tmp_path):
    from policy_comparison.schemas import RegistrySnapshot

    snap = RegistrySnapshot(revision=3, concepts=CONCEPTS)
    snap = snap.model_copy(update={"snapshot_hash": snapshot_hash(snap)})
    db = tmp_path / "s.sqlite"
    with Store(db) as st:
        st.put_snapshot(snap)
        loaded = st.load_snapshot()
    assert loaded.snapshot_hash == snap.snapshot_hash
    assert len(loaded.concepts) == len(CONCEPTS)


def test_canonical_json_is_order_independent():
    a = {"b": 1, "a": {"y": 2, "x": 3}}
    b = {"a": {"x": 3, "y": 2}, "b": 1}
    assert canonical_json(a) == canonical_json(b)


def test_snapshot_hash_changes_with_content():
    from policy_comparison.schemas import RegistrySnapshot

    s1 = RegistrySnapshot(revision=1, concepts=CONCEPTS)
    s2 = RegistrySnapshot(revision=2, concepts=CONCEPTS)
    assert snapshot_hash(s1) != snapshot_hash(s2)
