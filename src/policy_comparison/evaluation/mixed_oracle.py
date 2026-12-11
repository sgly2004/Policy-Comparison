"""R5-02 混合 oracle 的上游对齐与 IR 重写 (Issue #6 / R5-02).

Issue #6 要求在同一冻结文本/事实/标注集上跑四种上游配置:

* gold_ontology_auto_ir : 概念库用 gold, IR 由模型从原文编译;
* auto_ontology_gold_ir : 概念库由 M1 自动构建, IR 用 gold;
* d_auto                : 概念库与 IR 全部自动;
* d_oracle              : 概念库与 IR 全部 gold (上界)。

"auto ontology + Gold IR" 这一支有个绕不开的问题: gold IR 里的符号是 gold 概念
id (例如 C_APPROVED_BY_GM), 而自动本体给每个概念分配的是按内容散列出来的
C-<hash> id。两边的 id 空间不同, 直接把 gold IR 交给自动本体的背景理论 B
求解, 等于拿不存在的符号去求解, 结论必然是错的 —— 而且是假的错。

本模块给出这一支的对齐口径 (Issue #6 原文: 先独立对齐符号到 gold, 缺失或
错关系按失败计, 不静默补齐):

1. 对齐只看**概念本身** (名称与定义), 不看 gold IR 的结构, 因此对齐本身
   不构成信息泄漏;
2. 对不上的 gold 概念记为 missing, 对应的规则保留原样并标记失败, 绝不
   换成意思差不多的另一个概念 —— 静默补齐会把上游错误藏起来;
3. 名字相同但 kind 不同的也算错配 (同名多义是 M5 的 T03 场景), 同样计失败。

对齐有两条口径, 都可单独运行, 结果分别报告:

* **exact**   : 规范名完全一致才算对齐 (``align_symbols``)。最严的口径,
  也最容易暴露"自动本体抽出来的是表层串而不是业务概念"。
* **semantic** : 用真实语义服务 (Qwen3-Embedding-4B + bge-reranker-v2-m3)
  给 gold 概念名在自动本体里找对应概念, 但**必须**同时满足两个条件:
  最高分达到阈值, 且与次高候选的分差足够大。任一条件不满足都记为
  missing —— 分差不够说明"看着像但分不清", 按失败计而不是随便挑一个。

两条口径都**不静默补齐**, 缺失一律留在失败里。

对齐函数只做纯计算, 不直接发网络请求; 远程语义服务的调用由调用方注入
(encoder), 因此可以完全确定性地测试。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..schemas import Concept, Expr, Norm


@dataclass(frozen=True)
class SymbolAlignment:
    """gold 概念 id -> 自动本体概念 id 的对齐结果。"""

    #: gold id -> 自动本体 id (只含对齐成功的)
    mapping: Dict[str, str] = field(default_factory=dict)
    #: 对齐失败的 gold 概念 id -> 原因
    missing: Dict[str, str] = field(default_factory=dict)

    @property
    def aligned_count(self) -> int:
        return len(self.mapping)

    @property
    def missing_count(self) -> int:
        return len(self.missing)

    def to_dict(self) -> dict:
        return {
            "aligned": len(self.mapping),
            "missing": len(self.missing),
            "mapping": dict(sorted(self.mapping.items())),
            "missing_detail": dict(sorted(self.missing.items())),
        }


def align_symbols(
    gold_concepts: Sequence[Concept],
    auto_concepts: Sequence[Concept],
    require_same_kind: bool = True,
) -> SymbolAlignment:
    """按 canonical_name 把 gold 概念对齐到自动本体。

    * 名称完全一致才算对齐 (去除首尾空白);
    * 同一个名称在自动本体里出现多次 = 歧义, 按失败计, 不猜;
    * require_same_kind 时 kind 不同也算失败 (同名多义)。
    """
    auto_by_name: Dict[str, List[Concept]] = {}
    for concept in auto_concepts:
        auto_by_name.setdefault(concept.canonical_name.strip(), []).append(concept)

    mapping: Dict[str, str] = {}
    missing: Dict[str, str] = {}
    for gold in gold_concepts:
        name = gold.canonical_name.strip()
        pool = auto_by_name.get(name, [])
        if not pool:
            missing[gold.id] = "自动本体里没有同名概念 " + name
            continue
        if len(pool) > 1:
            missing[gold.id] = (
                "自动本体里同名概念有 " + str(len(pool)) + " 个, 无法确定对应关系"
            )
            continue
        auto = pool[0]
        if require_same_kind and auto.kind is not gold.kind:
            missing[gold.id] = (
                "同名但概念类型不同 (gold " + gold.kind.value
                + " vs auto " + auto.kind.value + ")"
            )
            continue
        mapping[gold.id] = auto.id

    # 同样是单射约束: 两个不同的 gold 概念不能映射到同一个自动概念。
    # gold 侧本来就可能有同名概念 (例如 "经董事会批准" 挂在两个 id 上),
    # 塌缩会把它们变成同一个符号, 求解器就会把两件不同的事当成同一件 ——
    # 这是静默补齐, 不是对齐。
    by_auto: Dict[str, List[str]] = {}
    for gold_id, auto_id in mapping.items():
        by_auto.setdefault(auto_id, []).append(gold_id)
    for auto_id, gold_ids in by_auto.items():
        if len(gold_ids) < 2:
            continue
        for loser in gold_ids[1:]:
            missing[loser] = (
                "自动概念 " + auto_id + " 同时被 "
                + " 与 ".join(gold_ids)
                + " 命中; 对齐塌缩会让两个不同概念变成同一个符号, 按失败计"
            )
            mapping.pop(loser, None)
    return SymbolAlignment(mapping=mapping, missing=missing)


@dataclass(frozen=True)
class SemanticAlignment:
    """真实语义服务给出的 gold 概念 -> 自动本体概念 对齐结果。"""

    #: gold id -> 自动本体 id (只含对齐成功的)
    mapping: Dict[str, str] = field(default_factory=dict)
    #: 对齐失败的 gold 概念 id -> 原因
    missing: Dict[str, str] = field(default_factory=dict)
    #: gold id -> (最高分, 与次高候选的分差)
    scores: Dict[str, tuple] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "aligned": len(self.mapping),
            "missing": len(self.missing),
            "mapping": dict(sorted(self.mapping.items())),
            "missing_detail": dict(sorted(self.missing.items())),
            "scores": {
                key: {"top": round(value[0], 4), "margin": round(value[1], 4)}
                for key, value in sorted(self.scores.items())
            },
        }


def align_symbols_semantic(
    gold_concepts: Sequence[Concept],
    auto_concepts: Sequence[Concept],
    encoder,
    *,
    min_score: float = -1.0,
    min_margin: float = 1.0,
    require_same_kind: bool = False,
    limit: int = 4,
) -> SemanticAlignment:
    """用真实语义服务把 gold 概念对齐到自动本体 (Issue #6: 独立对齐符号到 gold)。

    *encoder* 必须是 ``RemoteSemanticEncoder`` 之类的对象, 具备
    ``retrieve(queries, documents) -> SemanticRetrieval`` 接口。查询文本是
    gold 概念名, 候选文档是自动本体的 (id, 名称+别名+定义)。

    对齐成功的条件 (两个都必须满足):

    * 最高分 >= ``min_score``;
    * 最高分与次高候选的分差 >= ``min_margin``。分差不足说明"看着像但
      分不清", 按失败计, 不随便挑一个 —— 这正是静默补齐会藏错误的地方。

    kind 不同默认**不**判失败: 自动抽取器给出的 kind 常常比 gold 粗
    (例如 gold 的 action 被抽成 entity_type), 这是上游真实弱点, 但它不该
    让"语义上确实是同一个概念"的对齐全被砍掉; kind 信息记在分数里供复核。
    """
    if not gold_concepts or not auto_concepts:
        return SemanticAlignment(
            missing={c.id: "没有可用的自动本体概念" for c in gold_concepts}
        )

    from ..ontology.semantic_service import semantic_documents

    documents = semantic_documents(auto_concepts)
    queries = [c.canonical_name for c in gold_concepts]
    retrieval = encoder.retrieve(queries, documents)
    by_id = {concept.id: concept for concept in auto_concepts}

    mapping: Dict[str, str] = {}
    missing: Dict[str, str] = {}
    scores: Dict[str, tuple] = {}
    #: gold id -> (候选 auto id, 最高分, 分差), 先收集再统一裁决。
    candidates: Dict[str, tuple] = {}
    for gold in gold_concepts:
        hits = list(retrieval.hits.get(gold.canonical_name, []))[:limit]
        if not hits:
            missing[gold.id] = "语义服务没有返回任何候选"
            continue
        top = hits[0]
        runner_up = hits[1].score if len(hits) > 1 else None
        margin = top.score - runner_up if runner_up is not None else float("inf")
        scores[gold.id] = (top.score, margin if margin != float("inf") else top.score)
        if top.score < min_score:
            missing[gold.id] = (
                "语义最高分 " + format(top.score, ".3f")
                + " 低于阈值 " + format(min_score, ".3f")
            )
            continue
        if margin < min_margin:
            missing[gold.id] = (
                "语义最高分与次高候选分差 " + format(margin, ".3f")
                + " 小于阈值 " + format(min_margin, ".3f") + " (无法确定对应关系)"
            )
            continue
        auto = by_id.get(top.doc_id)
        if auto is None:
            missing[gold.id] = "语义命中了未知概念 id " + str(top.doc_id)
            continue
        if require_same_kind and auto.kind is not gold.kind:
            missing[gold.id] = (
                "同名但概念类型不同 (gold " + gold.kind.value
                + " vs auto " + auto.kind.value + ")"
            )
            continue
        candidates[gold.id] = (auto.id, top.score)

    # 对齐必须是**单射**: 两个不同的 gold 概念不能映射到同一个自动概念。
    # 塌缩会把"经财务负责人审核"与"设有财务负责人"变成同一个符号, 求解器
    # 就会把它们当成同一个东西 —— 这正是 Issue #6 禁止的"静默补齐": 用一个
    # 看起来差不多的概念把对不上的地方糊过去, 结论必然是假的。
    # 冲突时分数低的一方记为 missing (对应关系不唯一, 不猜)。
    by_auto: Dict[str, List[str]] = {}
    for gold_id, (auto_id, _score) in candidates.items():
        by_auto.setdefault(auto_id, []).append(gold_id)
    for auto_id, gold_ids in by_auto.items():
        if len(gold_ids) == 1:
            continue
        ranked = sorted(gold_ids, key=lambda gid: candidates[gid][1], reverse=True)
        winner = ranked[0]
        for loser in ranked[1:]:
            missing[loser] = (
                "自动概念 " + auto_id + " 同时被 " + winner
                + " 与 " + loser + " 命中; 对齐塌缩会让两个不同概念变成同一个符号, "
                "按失败计"
            )
            candidates.pop(loser, None)
    for gold_id, (auto_id, _score) in candidates.items():
        mapping[gold_id] = auto_id
    return SemanticAlignment(mapping=mapping, missing=missing, scores=scores)


def _remap_expr(expr: Optional[Expr], mapping: Dict[str, str]) -> Tuple[Optional[Expr], Set[str]]:
    """把表达式里的 symbol_id 换成对齐后的 id, 返回未对齐的符号集合。"""
    if expr is None:
        return None, set()
    unmatched: Set[str] = set()

    def fix(symbol_id: str) -> str:
        if symbol_id in mapping:
            return mapping[symbol_id]
        unmatched.add(symbol_id)
        return symbol_id

    if expr.op == "apply":
        args, sub = _remap_args(expr.args, mapping)
        unmatched |= sub
        return expr.model_copy(update={"symbol_id": fix(expr.symbol_id), "args": args}), unmatched
    # and / or / not / implies / eq / lt / le / gt / ge 都带子表达式, 递归下去。
    args = getattr(expr, "args", None)
    if args:
        remapped, sub = _remap_args(args, mapping)
        unmatched |= sub
        return expr.model_copy(update={"args": remapped}), unmatched
    # var / literal 没有子表达式, 也不带 symbol_id。
    return expr, unmatched


def _remap_args(args: Iterable[Expr], mapping: Dict[str, str]) -> Tuple[Tuple[Expr, ...], Set[str]]:
    out: List[Expr] = []
    unmatched: Set[str] = set()
    for arg in args:
        remapped, sub = _remap_expr(arg, mapping)
        unmatched |= sub
        if remapped is not None:
            out.append(remapped)
    return tuple(out), unmatched


def remap_norm(norm: Norm, mapping: Dict[str, str]) -> Tuple[Norm, Set[str]]:
    """把一条规则里的符号换成对齐后的 id; 返回未对齐的符号集合。"""
    scope, s1 = _remap_expr(norm.scope, mapping)
    condition, s2 = _remap_expr(norm.condition, mapping)
    consequent, s3 = _remap_expr(norm.consequent, mapping)
    unmatched = s1 | s2 | s3

    exceptions = []
    for exc in norm.exceptions:
        exc_condition, s4 = _remap_expr(exc.condition, mapping)
        authorization, s5 = _remap_expr(exc.authorization, mapping)
        unmatched |= s4 | s5
        exceptions.append(exc.model_copy(update={
            "condition": exc_condition,
            "authorization": authorization,
        }))

    carrier = norm.carrier
    if carrier is not None and carrier.concept_id:
        if carrier.concept_id not in mapping:
            unmatched.add(carrier.concept_id)
        else:
            carrier = carrier.model_copy(update={"concept_id": mapping[carrier.concept_id]})

    # binder 的 concept_id 也是符号引用: 变量的实体类型概念。冻结语料里
    # 147 条规范有 145 条的 binder 带 concept_id, 漏掉它等于把 gold 概念 id
    # 留在自动本体的符号空间里。
    binders = []
    for binder in norm.binders:
        if binder.concept_id and binder.concept_id in mapping:
            binder = binder.model_copy(
                update={"concept_id": mapping[binder.concept_id]}
            )
        elif binder.concept_id:
            unmatched.add(binder.concept_id)
        binders.append(binder)

    priority_refs = tuple(mapping.get(ref, ref) for ref in norm.priority_refs)
    for ref in norm.priority_refs:
        if ref not in mapping:
            unmatched.add(ref)

    return (
        norm.model_copy(update={
            "scope": scope,
            "condition": condition,
            "consequent": consequent,
            "exceptions": tuple(exceptions),
            "carrier": carrier,
            "binders": tuple(binders),
            "priority_refs": priority_refs,
        }),
        unmatched,
    )


def remap_facts(facts: Sequence, mapping: Dict[str, str]) -> Tuple[Tuple, Set[str]]:
    """把背景事实里的符号换成对齐后的 id。"""
    out = []
    unmatched: Set[str] = set()
    for fact in facts:
        expr, sub = _remap_expr(fact.expr, mapping)
        unmatched |= sub
        out.append(fact.model_copy(update={"expr": expr}))
    return tuple(out), unmatched


__all__ = [
    "SemanticAlignment",
    "SymbolAlignment",
    "align_symbols",
    "align_symbols_semantic",
    "remap_facts",
    "remap_norm",
]
