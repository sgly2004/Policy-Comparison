"""统一的概念检索接口: Mention-Level Retrieval (Issue #2, R1-02).

M1 (概念库构建) 与 M2 (规范编译) 之前各有一套检索口径:

* M1 用 ontology.matcher 的六路混合通道, 输入是**一个提及**;
* M2 用 compiler.candidates 的**整条条款**词面匹配, 输入是条款全文。

口径不同, 两边的实验结果不可比, 而且条款级检索无法回答"这个词到底绑定到
哪个概念"。本模块给出**唯一**的逐概念检索接口:

* 对每个 mention 单独召回候选概念 (复用 M1 的六路混合通道);
* 做消歧: 明确胜出 -> 绑定; 多个候选接近 -> 歧义; 没有候选 -> 未绑定;
* 候选不足时显式给出"扩大候选"与"申请注册新概念"的结论, 而不是静默降级。

M1 的构建流水线与 M2 的编译流水线都消费本模块的输出。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from ..schemas import Concept, ConceptKind, Item, RegistrySnapshot, SourceSpan
from .matcher import RegistryIndex, retrieve_candidates
from .types import Candidate, MentionProposal

#: 候选分数是 RRF 融合分 (量级 ~0.01-0.09), 不是 0..1 的概率。
#: 判定因此基于"强匹配"与"相对分差", 而不是绝对阈值。
DEFAULT_MIN_SCORE = 0.0

#: 最高候选与次高候选的相对分差, 低于此值判为歧义
DEFAULT_MARGIN = 0.30

#: 歧义时的扩大检索倍数
EXPANSION_FACTOR = 3


@dataclass(frozen=True)
class MentionQuery:
    """一次逐概念检索的输入。"""

    surface: str
    kind: ConceptKind = ConceptKind.PREDICATE
    context: str = ""
    item_id: str = ""
    definition: str = ""
    span_start: int = 0
    span_end: int = 0

    @staticmethod
    def from_proposal(proposal: MentionProposal) -> "MentionQuery":
        return MentionQuery(
            surface=proposal.surface,
            kind=proposal.kind,
            context=proposal.context,
            item_id=proposal.item_id,
            definition=proposal.definition,
            span_start=proposal.span.start,
            span_end=proposal.span.end,
        )

    def to_dict(self) -> dict:
        return {
            "surface": self.surface,
            "kind": self.kind.value,
            "item_id": self.item_id,
            "span": [self.span_start, self.span_end],
        }


@dataclass(frozen=True)
class MentionRetrieval:
    """一个提及的检索与绑定结论。"""

    mention: MentionQuery
    candidates: tuple[Candidate, ...] = ()
    #: bound | ambiguous | unbound
    decision: str = "unbound"
    bound_concept_id: Optional[str] = None
    #: 候选不足, 检索已被扩大过一次
    expanded: bool = False
    #: 扩大后仍无候选, 需要申请注册新概念
    needs_new_concept: bool = False
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "mention": self.mention.to_dict(),
            "decision": self.decision,
            "bound_concept_id": self.bound_concept_id,
            "expanded": self.expanded,
            "needs_new_concept": self.needs_new_concept,
            "reason": self.reason,
            "candidates": [
                {
                    "concept_id": c.concept_id,
                    "score": round(c.score, 4),
                    "channel": c.channel.value,
                    "channels": [ch.value for ch in c.channels],
                }
                for c in self.candidates
            ],
        }


@dataclass(frozen=True)
class ClauseRetrieval:
    """一条条款的逐概念检索结果。"""

    item_id: str
    mentions: tuple[MentionRetrieval, ...] = ()
    candidates: tuple[Concept, ...] = ()
    #: 明确需要注册新概念的表层形式
    needs_new_concepts: tuple[str, ...] = ()
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "candidates": [c.id for c in self.candidates],
            "needs_new_concepts": list(self.needs_new_concepts),
            "mentions": [m.to_dict() for m in self.mentions],
            "reason": self.reason,
        }

    def binding_lines(self) -> list[str]:
        """逐概念的候选绑定, 供提示词展示。"""
        lines: list[str] = []
        for retrieval in self.mentions:
            if retrieval.decision == "bound" and retrieval.bound_concept_id:
                lines.append(
                    f"- 「{retrieval.mention.surface}」-> {retrieval.bound_concept_id}"
                )
                continue
            ids = ", ".join(
                f"{c.concept_id}({c.score:.2f})" for c in retrieval.candidates[:4]
            )
            if retrieval.decision == "ambiguous":
                lines.append(
                    f"- 「{retrieval.mention.surface}」-> 歧义, 候选: {ids or '无'}"
                )
            else:
                lines.append(
                    f"- 「{retrieval.mention.surface}」-> 未找到候选"
                    f"{', 建议注册新概念' if retrieval.needs_new_concept else ''}"
                )
        return lines


def _dedupe(candidates: Sequence[Candidate]) -> tuple[Candidate, ...]:
    best: dict[str, Candidate] = {}
    for candidate in candidates:
        current = best.get(candidate.concept_id)
        if current is None or candidate.score > current.score:
            merged = (
                candidate
                if current is None
                else candidate.model_copy(
                    update={
                        "channels": tuple(
                            dict.fromkeys(current.channels + candidate.channels)
                        )
                    }
                )
            )
            best[candidate.concept_id] = merged
    ordered = sorted(
        best.values(), key=lambda c: (-c.score, c.concept_id)
    )
    return tuple(ordered)


def retrieve_for_mention(
    snapshot: RegistrySnapshot,
    mention: MentionQuery | MentionProposal,
    *,
    index: Optional[RegistryIndex] = None,
    limit: int = 8,
    min_score: float = DEFAULT_MIN_SCORE,
    margin: float = DEFAULT_MARGIN,
    expand: bool = True,
    semantic_hits: Optional[Sequence[tuple[str, float]]] = None,
) -> MentionRetrieval:
    """逐概念召回 + 消歧 + 绑定判定。

    候选不足时先扩大检索 (更大的候选池与更低的阈值), 仍然没有候选才给出
    "需要注册新概念"的结论。
    """
    query = (
        mention
        if isinstance(mention, MentionQuery)
        else MentionQuery.from_proposal(mention)
    )
    index = index or RegistryIndex.build(snapshot)
    proposal = MentionProposal(
        id=f"retrieval-{query.item_id}-{query.span_start}",
        item_id=query.item_id,
        span=SourceSpan(start=query.span_start, end=query.span_end),
        surface=query.surface,
        context=query.context,
        kind=query.kind,
        definition=query.definition,
        evidence=(),
    )

    raw = retrieve_candidates(
        proposal,
        snapshot,
        index=index,
        k=limit,
        semantic_hits=semantic_hits,
    )
    candidates = _dedupe([c for c in raw if c.score >= min_score])
    expanded = False

    if not candidates and expand:
        expanded = True
        raw = retrieve_candidates(
            proposal,
            snapshot,
            index=index,
            k=limit * EXPANSION_FACTOR,
            pool=limit * EXPANSION_FACTOR * 2,
            semantic_hits=semantic_hits,
        )
        candidates = _dedupe([c for c in raw if c.score >= min_score * 0.6])

    if not candidates:
        return MentionRetrieval(
            mention=query,
            candidates=(),
            decision="unbound",
            bound_concept_id=None,
            expanded=expanded,
            needs_new_concept=True,
            reason="扩大检索后仍无候选, 需要注册新概念",
        )

    best = candidates[0]
    second = candidates[1] if len(candidates) > 1 else None

    # 1. 强匹配 (名称/别名精确命中一个非泛化表层形式) -> 直接绑定
    strong = [c for c in candidates if c.strong]
    if len(strong) == 1:
        return MentionRetrieval(
            mention=query,
            candidates=candidates[:limit],
            decision="bound",
            bound_concept_id=strong[0].concept_id,
            expanded=expanded,
            needs_new_concept=False,
            reason=f"名称精确命中 {strong[0].concept_id}",
        )
    if len(strong) > 1:
        return MentionRetrieval(
            mention=query,
            candidates=candidates[:limit],
            decision="ambiguous",
            bound_concept_id=None,
            expanded=expanded,
            needs_new_concept=False,
            reason="多个概念的名称同时命中: "
            + ", ".join(c.concept_id for c in strong[:4]),
        )

    # 2. 只有名称/别名命中但不是强匹配 -> 相对分差足够大才绑定
    named = [c for c in candidates if c.matched]
    if named:
        top = named[0]
        runner = named[1] if len(named) > 1 else None
        if runner is None or top.score >= runner.score * (1.0 + margin):
            return MentionRetrieval(
                mention=query,
                candidates=candidates[:limit],
                decision="bound",
                bound_concept_id=top.concept_id,
                expanded=expanded,
                needs_new_concept=False,
                reason=f"绑定到 {top.concept_id} (分 {top.score:.4f})",
            )
        return MentionRetrieval(
            mention=query,
            candidates=candidates[:limit],
            decision="ambiguous",
            bound_concept_id=None,
            expanded=expanded,
            needs_new_concept=False,
            reason=(
                f"候选 {top.concept_id} 与 {runner.concept_id} 分差不足, 无法消歧"
            ),
        )

    # 3. 没有任何名称命中: 只有 n-gram / 词面 / 语义通道的弱命中 -> 未绑定
    return MentionRetrieval(
        mention=query,
        candidates=candidates[:limit],
        decision="unbound",
        bound_concept_id=None,
        expanded=expanded,
        needs_new_concept=not expanded,
        reason=(
            "没有名称命中, 只有弱召回"
            if expanded
            else "扩大检索后仍没有名称命中, 需要注册新概念"
        ),
    )


def retrieve_for_clause(
    snapshot: RegistrySnapshot,
    item: Item,
    *,
    index: Optional[RegistryIndex] = None,
    limit: int = 16,
    mentions: Optional[Iterable[MentionProposal]] = None,
    min_score: float = DEFAULT_MIN_SCORE,
    margin: float = DEFAULT_MARGIN,
    semantic_encoder: Optional[object] = None,
    semantic_limit: int = 8,
) -> ClauseRetrieval:
    """对一条条款做逐概念检索, 并合并成候选词表。

    候选词表按"被多少个提及指向"排序, 因此逐概念召回的结果比整条款词面
    匹配更贴近条款真正用到的概念。
    """
    index = index or RegistryIndex.build(snapshot)
    if mentions is None:
        from .extract import extract_mentions

        mentions = extract_mentions([item])
    mentions = list(mentions)

    # 真实语义通道: 一次远程请求批量召回所有提及的语义候选。
    semantic_by_surface: dict[str, list[tuple[str, float]]] = {}
    if semantic_encoder is not None and mentions:
        from .semantic_service import semantic_recall_for_mentions

        surfaces = [proposal.surface for proposal in mentions]
        semantic_by_surface = semantic_recall_for_mentions(
            semantic_encoder, list(snapshot.concepts), surfaces, limit=semantic_limit
        )

    retrievals: list[MentionRetrieval] = []
    for proposal in mentions:
        retrievals.append(
            retrieve_for_mention(
                snapshot,
                proposal,
                index=index,
                min_score=min_score,
                margin=margin,
                semantic_hits=semantic_by_surface.get(proposal.surface),
            )
        )

    concept_by_id = {c.id: c for c in snapshot.concepts}
    weight: dict[str, float] = {}
    for retrieval in retrievals:
        # 进入词表的候选: 名称/别名命中的, 以及该提及的最佳候选 (即使只是
        # 弱召回)。后者保证表层形式被截断时词表仍然可用 —— 否则编译器会拿到
        # 一张空表, 任何比较都失去意义。
        for rank, candidate in enumerate(retrieval.candidates):
            named = bool(candidate.matched) or candidate.strong
            if not named and rank > 0:
                continue
            weight[candidate.concept_id] = weight.get(candidate.concept_id, 0.0) + candidate.score
        if retrieval.bound_concept_id:
            weight[retrieval.bound_concept_id] = weight.get(retrieval.bound_concept_id, 0.0) + 1.0

    ordered = sorted(
        (cid for cid in weight if cid in concept_by_id),
        key=lambda cid: (-weight[cid], cid),
    )[:limit]
    candidates = tuple(concept_by_id[cid] for cid in ordered)
    needs_new = tuple(
        retrieval.mention.surface
        for retrieval in retrievals
        if retrieval.needs_new_concept
    )
    return ClauseRetrieval(
        item_id=item.id,
        mentions=tuple(retrievals),
        candidates=candidates,
        needs_new_concepts=needs_new,
        reason=(
            f"{len(retrievals)} 个提及, {len(candidates)} 个候选概念, "
            f"{len(needs_new)} 个提及需要注册新概念"
        ),
    )
