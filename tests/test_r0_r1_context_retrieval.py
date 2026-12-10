"""上下文解析与逐概念检索的测试 (Issue #1 R0, Issue #2 R1).

覆盖:
* ContextResolver: 章节作用域 / 定义 / 跨制度引用, 以及上下文真正进入
  M1 的概念抽取;
* Mention-Level Retrieval: 逐概念召回、消歧、绑定、候选不足时申请注册新概念,
  并且 M1 与 M2 使用同一套检索接口。
"""
from __future__ import annotations

from policy_comparison.context import ContextResolver
from policy_comparison.ontology.extract import extract_mentions
from policy_comparison.ontology.retrieval import (
    MentionQuery,
    retrieve_for_clause,
    retrieve_for_mention,
)
from policy_comparison.schemas import (
    Item,
    Side,
    SourceSpan,
)
from tests.fixtures.m2_gold import GOLD_REGISTRY


def _item(
    item_id: str,
    doc_id: str,
    text: str,
    *,
    article_path: tuple[str, ...] = (),
    references: tuple[str, ...] = (),
) -> Item:
    return Item(
        id=item_id,
        side=Side.EXTERNAL,
        doc_id=doc_id,
        doc_version="v1",
        article_path=article_path,
        text=text,
        source_span=SourceSpan(start=0, end=len(text)),
        references=references,
        content_hash=item_id,
    )


# ---------------------------------------------------------------- ContextResolver


def test_the_chapter_siblings_are_part_of_the_context():
    items = [
        _item("A1", "DOC-A", "本章适用于全部采购业务。", article_path=("第二编", "采购管理", "第三章")),
        _item("A2", "DOC-A", "采购金额超过200万元的，应当报分管总经理批准。",
              article_path=("第二编", "采购管理", "第二节")),
        _item("B1", "DOC-B", "其他制度的条款。", article_path=("第一编", "其他", "第一章")),
    ]
    bundle = ContextResolver(items).resolve(items[1])
    assert any("本章适用于全部采购业务" in text for text in bundle.siblings)
    assert not any("其他制度" in text for text in bundle.siblings)
    assert bundle.article_path == ("第二编", "采购管理", "第二节")


def test_a_cross_document_reference_brings_its_text_and_definitions():
    items = [
        _item("A1", "DOC-A", "分管总经理，是指公司分管业务的总经理。"),
        _item("B1", "DOC-B", "采购申请应当由分管总经理审批。", references=("A1",)),
    ]
    bundle = ContextResolver(items).resolve(items[1])
    assert [ref.item_id for ref in bundle.references] == ["A1"]
    assert "分管业务的总经理" in bundle.references[0].text
    hits = [d for d in bundle.definitions if d.term == "分管总经理"]
    assert hits and hits[0].origin == "referenced"
    assert hits[0].source_item_id == "A1"


def test_the_context_hash_changes_with_the_context():
    items = [
        _item("A1", "DOC-A", "本章适用于全部采购业务。", article_path=("第二编", "采购管理", "第三章")),
        _item("A2", "DOC-A", "采购金额超过200万元的，应当报分管总经理批准。",
              article_path=("第二编", "采购管理", "第二节")),
    ]
    resolver = ContextResolver(items)
    first = resolver.resolve(items[1]).hash
    # 章节变了 -> 适用范围与同章条款都变了 -> 上下文 hash 必须跟着变
    moved = items[1].model_copy(
        update={"article_path": ("第三编", "结算管理", "第一节")}
    )
    second = resolver.resolve(moved).hash
    assert first != second
    # 同一条款的上下文 hash 是稳定的 (可复现)
    assert resolver.resolve(items[1]).hash == first


def test_the_resolved_context_reaches_the_m1_extraction():
    """跨制度引用的定义必须真正绑到 mention 上。"""
    items = [
        _item("A1", "DOC-A", "分管总经理，是指公司分管业务的总经理。"),
        _item("B1", "DOC-B", "采购申请应当由分管总经理审批。", references=("A1",)),
    ]
    proposals = extract_mentions(items)
    by_item = {p.item_id: p for p in proposals if p.item_id == "B1"}
    assert by_item, "B1 应当至少抽出一个提及"
    bound = [
        p for p in by_item.values()
        if p.surface == "分管总经理" and p.definition
    ]
    assert bound, "跨制度引用的定义没有绑到提及上"
    assert any(ev.item_id == "A1" for ev in bound[0].evidence)


# ---------------------------------------------------------------- 逐概念检索


def test_an_exact_surface_is_bound_to_one_concept():
    result = retrieve_for_mention(
        GOLD_REGISTRY, MentionQuery(surface="采购经办人", kind=None or _role_kind())
    )
    assert result.decision == "bound"
    assert result.bound_concept_id == "R_PURCHASER"


def test_an_unregistered_surface_asks_for_a_new_concept():
    result = retrieve_for_mention(
        GOLD_REGISTRY, MentionQuery(surface="绿色通道审批专员", kind=_role_kind())
    )
    assert result.decision == "unbound"
    assert result.needs_new_concept is True


def test_the_clause_retrieval_is_mention_driven():
    """只出现在提及里的概念也必须进入候选表。"""
    item = _item("C1", "DOC-C", "采购经办人应当提交采购需求。")
    retrieval = retrieve_for_clause(GOLD_REGISTRY, item)
    ids = {c.id for c in retrieval.candidates}
    assert "R_PURCHASER" in ids
    assert retrieval.mentions
    assert retrieval.binding_lines()


def _role_kind():
    from policy_comparison.schemas import ConceptKind

    return ConceptKind.ROLE
