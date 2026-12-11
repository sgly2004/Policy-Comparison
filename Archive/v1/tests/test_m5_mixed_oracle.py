"""R5-02 混合 oracle 的对齐与 IR 重写测试 (Issue #6 / R5-02).

这些测试是纯确定性的: 不调用模型, 不调用求解器, 不发网络请求。
它们锁住三件事:

1. exact 对齐只认规范名完全一致, 同名多义 (kind 不同) 按失败计;
2. 语义对齐必须同时满足"分数达标"和"与次高候选分差达标", 任何一条
   不满足都记为 missing —— 绝不静默补齐;
3. IR 重写后符号确实换成对齐后的 id, 且未对齐的符号原样保留并报出来。
"""
from __future__ import annotations

from policy_comparison.evaluation.mixed_oracle import (
    align_symbols,
    align_symbols_semantic,
    remap_facts,
    remap_norm,
)
from policy_comparison.schemas import (
    ApplyExpr,
    Binder,
    Concept,
    ConceptKind,
    Expr,
    ExprTypeKind,
    Fact,
    Modality,
    Norm,
    Side,
    ValueType,
    VarExpr,
)


def _concept(cid: str, name: str, kind: ConceptKind) -> Concept:
    return Concept(id=cid, kind=kind, canonical_name=name)


def _norm(symbol: str, rule_id: str = "R1") -> Norm:
    return Norm(
        rule_id=rule_id,
        item_ids=("I1",),
        side=Side.INTERNAL,
        modality=Modality.OBLIGATION,
        scope=None,
        condition=VarExpr(type=ValueType(kind=ExprTypeKind.BOOL), name="c"),
        consequent=ApplyExpr(
            type=ValueType(kind=ExprTypeKind.BOOL),
            symbol_id=symbol,
            args=(),
        ),
    )


class _FakeHit:
    def __init__(self, doc_id: str, score: float) -> None:
        self.doc_id = doc_id
        self.score = score


class _FakeRetrieval:
    def __init__(self, hits: dict) -> None:
        self.hits = hits


class _FakeEncoder:
    """按查询文本返回预设的候选列表。"""

    def __init__(self, hits: dict) -> None:
        self.hits = hits

    def retrieve(self, queries, documents, **kwargs) -> _FakeRetrieval:
        return _FakeRetrieval({q: list(self.hits.get(q, [])) for q in queries})


def test_exact_alignment_requires_same_name_and_kind():
    gold = [
        _concept("C_A", "采购金额", ConceptKind.ATTRIBUTE),
        _concept("C_B", "经董事会批准", ConceptKind.ACTION),
    ]
    auto = [
        _concept("C-hash-1", "采购金额", ConceptKind.ATTRIBUTE),
        _concept("C-hash-2", "经董事会批准", ConceptKind.ENTITY_TYPE),
    ]
    result = align_symbols(gold, auto)
    assert result.mapping == {"C_A": "C-hash-1"}
    assert "C_B" in result.missing
    assert "概念类型不同" in result.missing["C_B"]


def test_exact_alignment_ambiguous_name_fails():
    gold = [_concept("C_A", "金额", ConceptKind.ATTRIBUTE)]
    auto = [
        _concept("C-hash-1", "金额", ConceptKind.ATTRIBUTE),
        _concept("C-hash-2", "金额", ConceptKind.ATTRIBUTE),
    ]
    result = align_symbols(gold, auto)
    assert result.mapping == {}
    assert "无法确定对应关系" in result.missing["C_A"]


def test_semantic_alignment_needs_score_and_margin():
    gold = [_concept("C_A", "采购金额", ConceptKind.ATTRIBUTE)]
    auto = [_concept("C-hash-1", "金额", ConceptKind.ATTRIBUTE)]

    # 分数不达标 -> missing
    encoder = _FakeEncoder({"采购金额": [_FakeHit("C-hash-1", -5.0)]})
    low = align_symbols_semantic(gold, auto, encoder, min_score=-1.0, min_margin=1.0)
    assert low.mapping == {}
    assert "低于阈值" in low.missing["C_A"]

    # 分数达标但分差不足 -> missing (看着像但分不清)
    encoder = _FakeEncoder({
        "采购金额": [_FakeHit("C-hash-1", 3.0), _FakeHit("C-hash-2", 2.5)],
    })
    ambiguous = align_symbols_semantic(gold, auto, encoder, min_score=-1.0, min_margin=1.0)
    assert ambiguous.mapping == {}
    assert "无法确定对应关系" in ambiguous.missing["C_A"]

    # 分数与分差都达标 -> 对齐
    encoder = _FakeEncoder({
        "采购金额": [_FakeHit("C-hash-1", 3.0), _FakeHit("C-hash-2", 0.5)],
    })
    good = align_symbols_semantic(gold, auto, encoder, min_score=-1.0, min_margin=1.0)
    assert good.mapping == {"C_A": "C-hash-1"}
    assert good.missing == {}


def test_exact_alignment_is_injective():
    """两个同名 gold 概念不能映射到同一个自动概念 (塌缩按失败计)。"""
    gold = [
        _concept("C_A", "经董事会批准", ConceptKind.ACTION),
        _concept("C_B", "经董事会批准", ConceptKind.ACTION),
    ]
    auto = [_concept("C-hash-1", "经董事会批准", ConceptKind.ACTION)]
    result = align_symbols(gold, auto)
    assert len(result.mapping) == 1
    assert "对齐塌缩" in list(result.missing.values())[0]


def test_semantic_alignment_is_injective():
    """两个不同的 gold 概念不能映射到同一个自动概念。

    塌缩会把"经财务负责人审核"与"设有财务负责人"变成同一个符号, 求解器
    就会当成同一个东西 —— 这是 Issue #6 禁止的静默补齐, 必须按失败计。
    """
    gold = [
        _concept("C_FIN", "经财务负责人审核", ConceptKind.ACTION),
        _concept("C_HAS", "设有财务负责人", ConceptKind.PREDICATE),
    ]
    auto = [_concept("C-hash-1", "财务负责人", ConceptKind.ROLE)]
    encoder = _FakeEncoder({
        "经财务负责人审核": [_FakeHit("C-hash-1", 3.0)],
        "设有财务负责人": [_FakeHit("C-hash-1", 2.0)],
    })
    result = align_symbols_semantic(gold, auto, encoder, min_score=-1.0, min_margin=1.0)
    assert len(result.mapping) == 1
    assert "C_HAS" in result.missing
    assert "对齐塌缩" in result.missing["C_HAS"]


def test_remap_norm_rewrites_binder_concept_ids():
    """binder 的 concept_id 也是符号引用, 必须一起重写。"""
    norm = _norm("C_A")
    norm = norm.model_copy(update={
        "binders": (
            Binder(
                name="p",
                type=ValueType(kind=ExprTypeKind.ENTITY_TYPE),
                concept_id="C_A",
            ),
        ),
    })
    remapped, unmatched = remap_norm(norm, {"C_A": "C-hash-1"})
    assert remapped.binders[0].concept_id == "C-hash-1"
    assert unmatched == set()

    remapped, unmatched = remap_norm(norm, {})
    assert remapped.binders[0].concept_id == "C_A"
    assert unmatched == {"C_A"}


def test_remap_norm_rewrites_symbols_and_reports_unmatched():
    norm = _norm("C_A")
    remapped, unmatched = remap_norm(norm, {"C_A": "C-hash-1"})
    assert remapped.consequent.symbol_id == "C-hash-1"
    assert unmatched == set()

    remapped, unmatched = remap_norm(norm, {})
    assert remapped.consequent.symbol_id == "C_A"
    assert unmatched == {"C_A"}


def test_remap_facts_rewrites_and_keeps_unmatched():
    fact = Fact(
        id="F1",
        expr=VarExpr(type=ValueType(kind=ExprTypeKind.BOOL), name="x"),
    )
    facts, unmatched = remap_facts([fact], {"C_A": "C-hash-1"})
    assert len(facts) == 1
    assert unmatched == set()
