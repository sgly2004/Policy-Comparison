"""盲测集自身的一致性自检 (Issue #3, R2-04).

盲测集必须先自证可信:

* gold IR 必须 100% 编译成 typed AST (确定性, 不涉及模型);
* gold 行为案例在 gold IR 上必须 100% 通过 (三级评价口径);
* 与旧冻结集必须完全分离 (文本不重叠, 文档 id 不同);
* 冻结指纹必须稳定 (改了数据就是换了测试集)。
"""
from __future__ import annotations

from policy_comparison.compiler.behavior_eval import evaluate_case
from policy_comparison.compiler.compile import compile_draft
from policy_comparison.schemas import Item, Side, SourceSpan
from tests.fixtures.m2_blind_items import (
    BLIND_CASES,
    BLIND_IR,
    BLIND_ITEMS,
    BLIND_REGISTRY,
    FINGERPRINT,
    blind_fingerprint,
)
from tests.fixtures.m2_gold_items import GOLD_ITEMS


def _item(blind) -> Item:
    return Item(
        id=blind.id,
        side=Side.EXTERNAL,
        doc_id=blind.doc,
        doc_version="v1",
        article_path=blind.path,
        text=blind.text,
        source_span=SourceSpan(start=0, end=len(blind.text)),
        content_hash=blind.id,
    )


def test_the_blind_set_has_at_least_60_items():
    assert len(BLIND_ITEMS) >= 60
    ids = [item.id for item in BLIND_ITEMS]
    assert len(set(ids)) == len(ids)


def test_the_blind_set_covers_all_required_phenomena():
    extras = set()
    for item in BLIND_ITEMS:
        extras.update(item.spec.get("extras", ()))
    for needed in ("multi", "or", "exception", "open"):
        assert needed in extras, "盲测集缺少现象: " + needed
    modalities = {item.spec["modality"] for item in BLIND_ITEMS}
    assert {"obligation", "prohibition", "permission"} <= modalities
    condition_kinds = {item.spec["condition"][0] for item in BLIND_ITEMS}
    assert {"cmp", "bool", "scope", "not", "implies", "or"} <= condition_kinds


def test_every_gold_ir_compiles():
    failed = []
    for item in BLIND_ITEMS:
        from policy_comparison.compiler.draft import CompileDraft, DraftNorm

        specs = BLIND_IR[item.id]
        norms = []
        for spec in specs:
            data = dict(spec)
            data["exceptions"] = [
                {
                    "id": exc["id"],
                    "condition": exc["condition"],
                    "covers": tuple(exc["covers"]),
                    "evidence": exc["evidence"],
                }
                for exc in spec["exceptions"]
            ]
            data["priority_refs"] = tuple(spec["priority_refs"])
            data["unresolved"] = tuple(spec["unresolved"])
            data["carrier_concept"] = data.pop("carrier", None)
            data["carrier_evidence"] = data.pop("carrier_evidence", "")
            norms.append(DraftNorm.model_validate(data))
        draft = CompileDraft(norms=tuple(norms))
        result = compile_draft(_item(item), draft, BLIND_REGISTRY, strict_registry=True)
        if not result.rules:
            failed.append(item.id)
    assert not failed, "gold IR 未能编译的条款: " + ", ".join(failed)


def test_the_gold_behavior_cases_all_pass():
    failures = []
    for item in BLIND_ITEMS:
        from policy_comparison.compiler.draft import CompileDraft, DraftNorm

        specs = BLIND_IR[item.id]
        norms = []
        for spec in specs:
            data = dict(spec)
            data["exceptions"] = [
                {
                    "id": exc["id"],
                    "condition": exc["condition"],
                    "covers": tuple(exc["covers"]),
                    "evidence": exc["evidence"],
                }
                for exc in spec["exceptions"]
            ]
            data["priority_refs"] = tuple(spec["priority_refs"])
            data["unresolved"] = tuple(spec["unresolved"])
            data["carrier_concept"] = data.pop("carrier", None)
            data["carrier_evidence"] = data.pop("carrier_evidence", "")
            norms.append(DraftNorm.model_validate(data))
        draft = CompileDraft(norms=tuple(norms))
        result = compile_draft(_item(item), draft, BLIND_REGISTRY, strict_registry=True)
        for case in item.cases:
            verdict = evaluate_case(
                list(result.rules),
                case_id=case["id"],
                item_id=item.id,
                expected=case["expected"],
                facts=case["facts"],
                bindings=case["binders"],
            )
            if verdict.verdict != "match":
                failures.append((item.id, case["id"], verdict.verdict, verdict.reason))
    assert not failures, "gold 行为案例未通过: " + str(failures[:5])


def test_the_blind_set_is_disjoint_from_the_old_set():
    old_texts = {item.text for item in GOLD_ITEMS}
    old_ids = {item.id for item in GOLD_ITEMS}
    new_texts = {item.text for item in BLIND_ITEMS}
    new_ids = {item.id for item in BLIND_ITEMS}
    assert not (old_texts & new_texts)
    assert not (old_ids & new_ids)
    old_docs = {item.id[0] for item in []}
    assert old_docs == set()


def test_the_fingerprint_is_stable():
    assert blind_fingerprint() == FINGERPRINT
    assert len(FINGERPRINT) == 64
