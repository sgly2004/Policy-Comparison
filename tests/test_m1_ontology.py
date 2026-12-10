"""Acceptance witnesses for the M1 registry, extraction and maintenance."""

import json
import pytest

from policy_comparison.hashing import text_hash
from policy_comparison.ontology import (
    JudgementContext,
    LLMExtractor,
    OntologyBuilder,
    RecallChannel,
    RegistryStore,
    build_snapshot,
    classify_relation,
    extract_mentions,
    reconcile,
    resolve,
    retrieve_candidates,
)
from policy_comparison.ontology.cli import main
from policy_comparison.ontology.experiments import (
    ARM_SPECS,
    compare_incremental_vs_batch,
    load_gold,
    structural_gate,
)
from policy_comparison.ontology.metrics import candidate_recall_metrics, merge_metrics
from policy_comparison.ontology.types import MergeRecord, MentionProposal, RelationProposal
from policy_comparison.schemas import (
    Concept,
    EvidenceRef,
    InterpretationStatus,
    Item,
    Relation,
    Signature,
    SourceSpan,
    ValueType,
)
from tests.fixtures.m1_gold import (
    build_items,
    export_gold_json,
    gold_concepts,
    gold_families,
    gold_items,
    gold_mentions,
    gold_relations,
    mention_spans,
    phenomenon_coverage,
)


VALIDATED = InterpretationStatus.VALIDATED


def item(item_id, text, doc_id="document", **overrides):
    return Item(
        id=item_id, text=text, doc_id=doc_id, side="external",
        doc_version="synthetic-1", source_span=SourceSpan(start=0, end=len(text)),
        content_hash=text_hash(text), **overrides,
    )


def concept(concept_id, name, definition="", **overrides):
    return Concept(
        id=concept_id, canonical_name=name, definition=definition,
        kind=overrides.pop("kind", "object_type"),
        evidence=(EvidenceRef(item_id=concept_id, span=SourceSpan(start=0, end=len(name))),),
        **overrides,
    )


def edge(edge_id, lhs, rhs, kind="equivalent", status=VALIDATED):
    return RelationProposal(
        id=edge_id, lhs=lhs.id, rhs=rhs.id, type=kind, status=status,
        evidence=lhs.evidence + rhs.evidence,
    )


@pytest.mark.parametrize("mention", gold_mentions(), ids=lambda mention: mention.id)
def test_frozen_gold_mention_anchors(mention):
    record = next(it for it in gold_items() if it.id == mention.item_id)
    start, end = mention_spans()[mention.id]
    assert record.text[start:end] == mention.surface
    assert record.family == mention.family and record.split == mention.split
    assert any(c.id == mention.concept_id for c in gold_concepts(mention.split))


def test_frozen_gold_split_and_phenomena(tmp_path):
    assert len(gold_mentions()) >= 100
    assert len(gold_concepts()) - sum(r.type == "equivalent" for r in gold_relations()) >= 50
    assert len({m.id for m in gold_mentions()}) == len(gold_mentions())
    assert {f.family for f in gold_families("dev")}.isdisjoint(f.family for f in gold_families("test"))
    assert {i.doc_id for i in gold_items("dev")}.isdisjoint(i.doc_id for i in gold_items("test"))
    assert {"synonym", "near_synonym", "subsumption", "mutual_exclusion", "homonym",
            "new_concept", "compound", "cross_clause"} <= set(phenomenon_coverage())
    path = tmp_path / "gold.json"
    export_gold_json(path)
    items, gold = load_gold(path, "test")
    assert len(items) == len(gold_items("test"))
    assert gold.mention_count == len(gold_mentions("test"))


def test_extraction_explicit_references_and_unresolved_source():
    source = item("def", "采购标的是指通过合同购买的实物。", doc_id="definition-document")
    referring = item("ref", "采购标的。", references=("def",), article_path=("采购范围",))
    blank = item("none", "然后。")
    proposals, report = extract_mentions([source, referring, blank], report=True)
    assert len(report.per_item) == 3
    assert all(entry.mentions or (entry.unresolved and entry.unresolved[0].span) for entry in report.per_item)
    by_id = {record.id: record for record in (source, referring, blank)}
    assert all(by_id[p.item_id].text[p.span.start:p.span.end] == p.surface for p in proposals)
    found = [p for p in proposals if p.item_id == "ref" and p.surface == "采购标的"]
    assert found and any(e.item_id == "def" for e in found[0].evidence)
    assert found[0].scope == "采购范围"


def test_model_wrong_span_is_rejected_with_structured_unknown():
    class InvalidSpanClient:
        def extract_mentions(self, **kwargs):
            assert "properties" in kwargs["schema"]
            assert kwargs["item"].context == "章节背景"
            return {"mentions": [{"surface": "采购标的", "kind": "object_type", "start": 1, "end": 5}]}

    record = item("m1-model", "采购标的是指通过合同购买的实物。", context="章节背景")
    proposals, report = extract_mentions([record], extractor=LLMExtractor(InvalidSpanClient()), report=True)
    assert not proposals
    assert "span does not match" in report.per_item[0].unresolved[0].reason
    assert report.per_item[0].unresolved[0].span == record.source_span


def test_hybrid_recalls_all_six_channels():
    candidates = (
        concept("name", "付款审查", "确认付款用途和权限"),
        concept("alias", "资金核查", "确认付款用途", aliases=("付款审查",)),
        concept("context", "交易记录", "经过记账的交易"),
    )
    proposal = MentionProposal(
        id="p", item_id="article", surface="付款审查", kind="object_type",
        span=SourceSpan(start=0, end=4), context="交易记录需要进行付款审查",
        definition="确认付款用途和权限",
    )
    recalled = retrieve_candidates(proposal, build_snapshot(candidates), channels=RecallChannel.hybrid())
    channels = {channel for candidate in recalled for channel in candidate.channels}
    assert channels == set(RecallChannel.hybrid())
    assert len({candidate.concept_id for candidate in recalled}) == len(recalled)


@pytest.mark.parametrize(("left", "right", "context", "relation"), [
    (("验收纪要", "记录交付时签收情况"), ("签收纪要", "记录交付时签收情况"), "", "equivalent"),
    (("汽车", "有四个轮子的机动车"), ("交通工具", "包括汽车和自行车的设备"), "", "subclass"),
    (("已验收", ""), ("已检查", ""), "已验收必然已检查", "implies"),
    (("内部审批", ""), ("内部审批流程", ""), "", "related"),
    (("内部交易", "面向内部的交易"), ("外部交易", "不包括内部交易的交易"), "", "disjoint"),
    (("车辆管理", ""), ("生效日期", ""), "", "unknown"),
])
def test_relation_categories(left, right, context, relation):
    verdict = classify_relation(
        concept("left", *left), concept("right", *right),
        JudgementContext(extra_context=context),
    )
    assert verdict.type.value == relation
    assert verdict.status is InterpretationStatus.CANDIDATE
    assert verdict.grounds and verdict.evidence


def test_checked_union_find_blocks_disjoint_bridges_and_missing_sources():
    a, b, c, d = (concept(node, node) for node in "abcd")
    known_disjoint = Relation(
        id="disjoint", lhs=a.id, rhs=c.id, type="disjoint", status=VALIDATED,
        evidence=a.evidence + c.evidence,
    )
    snapshot = build_snapshot([a, b, c, d], relations=[known_disjoint])
    proposals = [
        edge("ab", a, b), edge("bc", b, c),
        edge("cd", c, d).model_copy(update={"evidence": ()}),
    ]
    forward = reconcile(proposals, snapshot)
    reverse = reconcile(list(reversed(proposals)), snapshot)
    assert forward.merged == reverse.merged
    assert [r.id for r in forward.new_relations if r.status == VALIDATED] == ["ab"]
    assert [m.members for m in forward.merged] == [("a", "b")]
    assert any(i.kind == "merge_blocked" for i in forward.issues)


def test_checked_union_find_blocks_signature_conflict():
    a = concept("a", "受理日期", signature=Signature(returns=ValueType(kind="int"), unit="day"))
    b = concept("b", "审理日期", signature=Signature(returns=ValueType(kind="int"), unit="hour"))
    delta = reconcile([edge("incompatible", a, b)], build_snapshot([a, b]))
    assert not delta.merged
    assert delta.new_relations[0].status is InterpretationStatus.CANDIDATE
    assert "signature conflict" in delta.issues[0].detail


def test_changed_source_retires_edge_and_old_snapshot_roundtrips(tmp_path):
    first = item("old", "项目负责人是指协调项目交付的经理。")
    second = item("other", "交付经理是指协调项目交付的经理。")
    builder = OntologyBuilder()
    initial = builder.build([first, second]).snapshot
    candidates = [c for c in initial.concepts if c.canonical_name in {"项目负责人", "交付经理"}]
    assert len(candidates) == 2
    validated = Relation(
        id="reviewed", type="equivalent", lhs=candidates[0].id, rhs=candidates[1].id,
        status=VALIDATED,
        evidence=(EvidenceRef(item_id=first.id, span=SourceSpan(start=0, end=5)),),
    )
    initial = build_snapshot(initial.concepts, initial.mentions, [validated], revision=initial.revision)
    changed = item("old", "项目负责人是指跟踪设备安装的工作人员。")
    updated = builder.update(initial, [changed])
    assert "reviewed" in updated.delta.invalidated_relations
    assert not any(r.id == "reviewed" for r in updated.snapshot.validated_relations())
    assert structural_gate(updated.snapshot)["pass"]
    with RegistryStore(tmp_path / "registry.sqlite") as store:
        assert store.save_snapshot(initial) == initial.snapshot_hash
        assert store.save_snapshot(updated.snapshot, delta=updated.delta) == updated.snapshot.snapshot_hash
        assert store.load_snapshot() == updated.snapshot
        assert store.load_snapshot(initial.revision) == initial
        with pytest.raises(ValueError, match="newer"):
            store.save_snapshot(initial)
    assert all(m.concept_id is None or resolve(m.concept_id, updated.snapshot) for m in updated.snapshot.mentions)


def test_recall_pair_and_wrong_merge_measured_before_redirect():
    nodes = {"mention-a": "a", "mention-b": "b", "mention-c": "c"}
    bindings = {"mention-a": "sys-a", "mention-b": "sys-b", "mention-c": "sys-c"}
    actual = candidate_recall_metrics(
        nodes, bindings, {"mention-a": ["sys-b"]}, [("a", "b"), ("b", "c")],
        node_components={node: "class-a" for node in nodes.values()},
    )
    assert actual["pair_hit"] == 1 and actual["pair_total"] == 2
    merge = MergeRecord(kept_id="sys-a", merged_ids=("sys-c",), members=("sys-a", "sys-c"))
    assert merge_metrics([merge], nodes, bindings)["wrong_merges"] == 1


def test_cli_build_and_delete_roundtrip(tmp_path):
    source = tmp_path / "items.jsonl"
    record = build_items("test")[0]
    source.write_text(record.model_dump_json() + "\n", encoding="utf-8")
    store = tmp_path / "registry.sqlite"
    out = tmp_path / "registry.json"
    changelog = tmp_path / "change.json"
    decisions = tmp_path / "decisions.json"
    assert main(["build-ontology", "--input", str(source), "--store", str(store),
                 "--out", str(out), "--decisions", str(decisions), "--changelog", str(changelog)]) == 0
    assert json.loads(out.read_text())["mentions"]
    assert decisions.is_file() and changelog.is_file()
    assert main(["update", "--store", str(store), "--deleted", record.id, "--out", str(out)]) == 0
    assert not json.loads(out.read_text())["mentions"]


def test_same_surface_two_revised_senses_do_not_redirect_old_id():
    same = "复核员是指核查会计凭证的人员。"
    old_items = [item("a", same), item("b", same), item("unchanged", same)]
    builder = OntologyBuilder()
    baseline = builder.build(old_items).snapshot
    original_id, = {m.concept_id for m in baseline.mentions}
    changed = [
        item("a", "复核员是指核查施工安全的人员。"),
        item("b", "复核员是指审核环境影响的人员。"),
    ]
    updated = builder.update(baseline, changed)
    split, = updated.delta.split
    assert split.old_id == original_id
    assert len(split.new_ids) == 2
    assert not any(src == original_id for src, _ in updated.delta.redirects)
    assert {m.concept_id for m in updated.snapshot.mentions if m.item_id in {"a", "b"}} == set(split.new_ids)
    retained = next(m for m in updated.snapshot.mentions if m.item_id == "unchanged")
    assert retained.concept_id == original_id
    assert retained.status is VALIDATED
    assert any(m.item_id == retained.item_id for m in updated.delta.rebound_mentions)
    # The remaining base occurrence without its defining context needs review.
    ungrounded_mentions = [
        m.model_copy(update={"context": "现在请复核员办理。"}) if m.item_id == "unchanged" else m
        for m in baseline.mentions
    ]
    ungrounded = builder.update(
        build_snapshot(baseline.concepts, ungrounded_mentions, baseline.relations), changed
    )
    retained = next(m for m in ungrounded.snapshot.mentions if m.item_id == "unchanged")
    assert retained.status is InterpretationStatus.UNRESOLVED and retained.concept_id is None
    assert ungrounded.delta.unresolved[0].span == retained.span


def test_homonym_incompatible_scopes_are_kept_separate():
    same = "复核员是指核查会计凭证的人员。"
    records = [item("a", same, scope_hint="境内采购"), item("b", same, scope_hint="境外采购")]
    builder = OntologyBuilder()
    forward = builder.build(records, preserve_order=True).snapshot
    backward = builder.build(records[::-1], preserve_order=True).snapshot
    assert {m.concept_id for m in forward.mentions} == {m.concept_id for m in backward.mentions}
    assert len({m.concept_id for m in forward.mentions}) == 2
    assert not forward.validated_relations()


def test_three_incremental_partitions_report_every_stage(tmp_path):
    path = tmp_path / "gold.json"
    export_gold_json(path)
    items, gold = load_gold(path, "test")
    report = compare_incremental_vs_batch(ARM_SPECS["D"], items, gold)
    assert report["seeds"] == [11, 23, 37]
    for run in report["runs"]:
        assert len(run["batches"]) == 3
        assert {i for batch in run["batches"] for i in batch["item_ids"]} == {i.id for i in items}
        assert sum(len(batch["item_ids"]) for batch in run["batches"]) == len(items)
        assert run["structural"]["pass"]


def test_deleting_one_equivalence_source_retires_alias_redirect():
    first = item("a", "交接记录是指记载货物交接的文档。")
    second = item("b", "签收记录是指记载货物交接的文档。")
    builder = OntologyBuilder()
    baseline = builder.build([first, second]).snapshot
    assert len(baseline.validated_relations()) == 1
    retired, = [c for c in baseline.concepts if c.replaced_by]
    revision = builder.update(baseline, [], ["b"])
    assert not revision.snapshot.validated_relations()
    assert not revision.snapshot.concept_map()[retired.id].replaced_by
    assert not any("签收记录" in c.aliases for c in revision.snapshot.concepts)
    assert baseline.concept_map()[retired.id].replaced_by
