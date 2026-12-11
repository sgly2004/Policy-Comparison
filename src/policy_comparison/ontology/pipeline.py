"""Batch construction and incremental maintenance of the registry.

Doc/01:

    extract_mentions(items) -> list[MentionProposal]
    retrieve_candidates(proposal, snapshot) -> list[Candidate]
    classify_relation(a, b, context) -> RelationProposal
    reconcile(proposals, snapshot) -> RegistryDelta
    apply_items(snapshot, changed_items) -> RegistryDelta
    resolve(symbol_id, snapshot) -> Concept | Unknown

This module wires the stages together and implements the incremental
behaviour that Doc/01 demands:

* add / delete / change / split / evidence invalidation,
* batch atomicity (a batch is committed as one revision),
* redirects for the history,
* re-binding of the mentions of a split (never a blind redirect),
* retention of the old snapshots and their version hashes,
* dependency invalidation of the concepts and relations that are affected.

Two merge modes are supported, which is exactly the C/D ablation of the
acceptance list:

* "pairwise" -- a validated equivalent edge is applied immediately, without
  any conflict check: the result depends on the order of the items.
* "checked" -- the edges are collected and applied by the union-find of
  reconcile.py with the cluster conflict checks: the result does not depend on
  the order of the items.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from ..schemas import (
    Concept,
    ConceptKind,
    EvidenceRef,
    InterpretationStatus,
    Mention,
    Relation,
    RelationType,
    RegistrySnapshot,
    SourceSpan,
    Unresolved,
)
from .classify import (
    JudgementContext,
    RelationJudge,
    DeterministicJudge,
    judge_deterministic,
    relation_id,
    scope_conflict,
    signature_conflict,
)
from .extract import (
    DocumentContext,
    Extractor,
    RuleExtractor,
    build_document_contexts,
    extract_mentions,
)
from .matcher import RegistryIndex, retrieve_candidates
from .reconcile import UnionFind, reconcile
from .registry import build_snapshot
from .text import normalise, specificity
from .types import (
    Candidate,
    ExtractReport,
    MentionProposal,
    MergeRecord,
    RecallChannel,
    RelationProposal,
    RegistryDelta,
    SplitRecord,
)


def _proposal_concept_id(proposal: MentionProposal) -> str:
    """Keep defined senses stable across input permutations.

    An ungrounded surface receives a local candidate identity until review
    supplies a definition or proves equivalence. A bare word is insufficient
    to unify two occurrences.
    """
    signature = proposal.signature.model_dump_json() if proposal.signature else ""
    definition = normalise(proposal.definition)
    fields = (
        proposal.kind.value,
        normalise(proposal.surface),
        normalise(proposal.scope or ""),
        signature,
        definition,
        proposal.item_id if not definition else "",
    )
    return "C-" + hashlib.sha256(repr(fields).encode("utf-8")).hexdigest()[:16]


@dataclass
class Decision:
    """One candidate decision, kept for the audit trail of the CLI."""

    mention_id: str
    item_id: str
    surface: str
    candidate_id: str
    channel: str
    score: float
    strong: bool
    relation: str
    status: str
    grounds: str = ""
    counter_examples: tuple[str, ...] = ()
    bound_concept_id: str = ""
    merged: bool = False

    def to_dict(self) -> dict:
        return {
            "mention_id": self.mention_id,
            "item_id": self.item_id,
            "surface": self.surface,
            "candidate_id": self.candidate_id,
            "channel": self.channel,
            "score": round(self.score, 6),
            "strong": self.strong,
            "relation": self.relation,
            "status": self.status,
            "grounds": self.grounds,
            "counter_examples": list(self.counter_examples),
            "bound_concept_id": self.bound_concept_id,
            "merged": self.merged,
        }


@dataclass
class BuildResult:
    """Everything one build or update produced."""

    snapshot: RegistrySnapshot
    delta: RegistryDelta
    decisions: list[Decision] = field(default_factory=list)
    extraction: Optional[ExtractReport] = None
    mentions: list[MentionProposal] = field(default_factory=list)
    pending: list[RelationProposal] = field(default_factory=list)
    timing: dict = field(default_factory=dict)
    #: the candidates that the hybrid recall returned for every mention
    #: proposal (proposal id -> the ranked candidate list).  This is the raw
    #: material of the candidate recall@K metric.
    candidates: dict[str, list[Candidate]] = field(default_factory=dict)
    premerge_bindings: dict[str, str] = field(default_factory=dict)


def review_relation(
    lhs: Concept, rhs: Concept, proposal: RelationProposal
) -> tuple[bool, str]:
    """The independent review that promotes a judged relation.

    The judge proposes, this review disposes.  A logical edge only becomes
    VALIDATED when it carries evidence and passes every structural check;
    otherwise it stays a candidate and never enters the background theory B.
    """
    if proposal.type is RelationType.RELATED:
        return False, "related 只用于扩展召回，不产生逻辑公理"
    if not any(ev.item_id and ev.span for ev in proposal.evidence):
        return False, "判定没有证据引用，不能晋升为已验证逻辑边"
    if proposal.type is RelationType.EQUIVALENT:
        if proposal.guard is not None:
            return False, "条件等价不得用于全局合并"
        if not lhs.definition or not rhs.definition:
            return False, "缺少显式定义，等价仍需独立业务复核"
        if lhs.kind is not rhs.kind:
            return False, "等价要求概念类型一致"
        reason = signature_conflict(lhs, rhs)
        if reason:
            return False, "签名冲突：" + reason
        reason = scope_conflict(lhs, rhs)
        if reason:
            return False, "作用域冲突：" + reason
        if normalise(lhs.definition) != normalise(rhs.definition):
            return False, "定义不一致，不能晋升为已验证等价"
    return True, "独立复核通过"


def _record(proposals: dict[str, RelationProposal], verdict: RelationProposal) -> None:
    """Keep validated findings when a later occurrence yields a candidate."""
    current = proposals.get(verdict.id)
    if current is None or current.status is not InterpretationStatus.VALIDATED:
        proposals[verdict.id] = verdict


def _review_log(
    concepts: dict[str, Concept], proposals: Sequence[RelationProposal]
) -> tuple[list[dict], list[str], list[str]]:
    """The independent review of every logical edge, counted separately.

    Doc/01: only business-expert annotation, an explicit definition or an
    independent review may promote an edge to 'validated'.  The review is
    therefore a second, separate stage and its outcome is reported on its
    own.
    """
    entries: list[dict] = []
    promoted: list[str] = []
    refused: list[str] = []
    for proposal in proposals:
        if not proposal.is_logical:
            continue
        lhs = concepts.get(proposal.lhs)
        rhs = concepts.get(proposal.rhs)
        if lhs is None or rhs is None:
            passed, reason = False, "概念已不在注册表中，无法复核"
        else:
            passed, reason = review_relation(lhs, rhs, proposal)
        entries.append(
            {
                "relation_id": proposal.id,
                "type": proposal.type.value,
                "lhs": proposal.lhs,
                "rhs": proposal.rhs,
                "decided_status": proposal.status.value,
                "decided_by": proposal.decided_by.value,
                "review_passed": passed,
                "review_reason": reason,
            }
        )
        if proposal.status is InterpretationStatus.VALIDATED and passed:
            promoted.append(proposal.id)
        elif not passed:
            refused.append(proposal.id)
    return entries, promoted, refused


class OntologyBuilder:
    """Builds and maintains the registry."""

    def __init__(
        self,
        *,
        judge: Optional[RelationJudge] = None,
        channels: Optional[Sequence] = None,
        k: int = 20,
        judge_k: Optional[int] = None,
        merge_mode: str = "checked",
        extractor: Optional[Extractor] = None,
        semantic_encoder: Optional[object] = None,
        judge_workers: int = 1,
    ) -> None:
        if merge_mode not in ("checked", "pairwise"):
            raise ValueError("merge_mode must be 'checked' or 'pairwise'")
        self.judge = judge or DeterministicJudge()
        self.channels = list(channels) if channels is not None else None
        self.k = int(k)
        self.judge_k = self.k if judge_k is None else int(judge_k)
        self.merge_mode = merge_mode
        self.extractor = extractor or RuleExtractor()
        #: 真实语义编码器 (服务器上的 Qwen3-Embedding-4B 服务)。
        #: 为 None 时语义通道不参与召回, 词法基线照常工作。
        self.semantic_encoder = semantic_encoder
        #: 关系判定的并发度。真实 LLM 判定单次约 20s, 串行跑完
        #: 一臂上千次判定会耗时数十小时; 并行只改吞吐不改结果
        #: (判定输入与顺序保持不变)。
        self.judge_workers = max(1, int(judge_workers))

    def _judge(
        self,
        lhs: Concept,
        rhs: Concept,
        mention: Optional[MentionProposal] = None,
        candidate: Optional[Candidate] = None,
    ) -> RelationProposal:
        ctx = JudgementContext(mention=mention, candidate=candidate)
        return self.judge.judge(lhs, rhs, ctx)

    def _judge_pairs(
        self,
        pairs: Sequence[tuple[Candidate, Concept, Concept, MentionProposal]],
    ) -> list[tuple[tuple[Candidate, Concept, Concept, MentionProposal], RelationProposal]]:
        """并发执行候选对的**关系判定**, 返回顺序与输入顺序完全一致.

        真实 LLM 判定单次约 20s, 一个臂的上千次判定串行需要数十小时。
        并行只改变吞吐, 不改变结果: 判定输入完全相同, 且结果按原顺序取回,
        因此等价边的选择与合并结果与串行一致。并发度默认 1 (串行),
        只有显式提高时才启用线程池。

        任何一个判定失败 (例如网关不可达) 都会让整臂失败, 不能把失败的
        判定当成 unknown 静默吞掉。
        """
        if not pairs:
            return []
        if self.judge_workers <= 1 or len(pairs) == 1:
            return [
                (
                    pair,
                    self._judge(
                        pair[1], pair[2], mention=pair[3], candidate=pair[0]
                    ),
                )
                for pair in pairs
            ]
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=self.judge_workers) as pool:
            futures = [
                pool.submit(
                    self._judge,
                    lhs,
                    rhs,
                    mention=mention,
                    candidate=candidate,
                )
                for candidate, lhs, rhs, mention in pairs
            ]
            verdicts = [future.result() for future in futures]
        return list(zip(pairs, verdicts))

    def _semantic_hits(
        self,
        proposals: Sequence[MentionProposal],
        concepts: Sequence[Concept],
    ) -> dict[str, list[tuple[str, float]]]:
        """批量查询真实语义服务, 得到每个提及的语义召回命中。

        远程服务一次请求可以带多个查询, 因此必须批量调用; 每个提及单独
        往返会把延迟与 GPU 占用放大一个数量级。
        """
        if self.semantic_encoder is None or not proposals:
            return {}
        from .semantic_service import semantic_recall_for_mentions

        if not concepts:
            return {}
        surfaces = [proposal.surface for proposal in proposals]
        recall = semantic_recall_for_mentions(
            self.semantic_encoder, concepts, surfaces
        )
        out: dict[str, list[tuple[str, float]]] = {}
        for proposal in proposals:
            out[proposal.id] = list(recall.get(proposal.surface, ()))
        return out

    # -- build -----------------------------------------------------------
    def build(
        self,
        items: Sequence,
        snapshot: Optional[RegistrySnapshot] = None,
        preserve_order: bool = False,
    ) -> BuildResult:
        """批量构建注册表。

        启用真实语义通道时需要**两阶段**: 批量构建中概念词表是边建边长的,
        第一轮结束时才成形, 而语义检索需要一个可匹配的候选词表。因此先跑
        一轮 bootstrap 建出词表, 再用它作语义召回的候选池重跑一遍。

        bootstrap 只用本地确定性逻辑, 不额外调用模型; 真实语义服务在第二轮
        真正参与召回。
        """
        if (
            self.channels
            and RecallChannel.SEMANTIC in self.channels
            and self.semantic_encoder is not None
        ):
            bootstrap = self._build_once(items, snapshot, preserve_order)
            return self._build_once(
                items,
                snapshot,
                preserve_order,
                semantic_pool=bootstrap.snapshot.concepts,
            )
        return self._build_once(items, snapshot, preserve_order)

    def _build_once(
        self,
        items: Sequence,
        snapshot: Optional[RegistrySnapshot] = None,
        preserve_order: bool = False,
        semantic_pool: Optional[Sequence[Concept]] = None,
    ) -> BuildResult:
        """Batch construction of the registry.

        *preserve_order* keeps the order of the items instead of sorting them
        by id.  The order only matters for the pairwise arm C (where the merge
        that is applied first wins); the checked arm D is order independent.
        """
        started = time.perf_counter()
        base = snapshot or RegistrySnapshot()
        item_list = list(items) if preserve_order else sorted(items, key=lambda i: i.id)
        proposals, extraction = extract_mentions(
            item_list, extractor=self.extractor, report=True
        )

        concepts: dict[str, Concept] = {c.id: c for c in base.concepts}
        mentions: list[Mention] = list(base.mentions)
        relations: list[Relation] = list(base.relations)
        decisions: list[Decision] = []
        relation_proposals: dict[str, RelationProposal] = {}
        pending: list[RelationProposal] = []
        merges: list[tuple[str, str]] = []

        index = RegistryIndex.build(base)
        retrieved_by_proposal: dict[str, list[Candidate]] = {}
        premerge_bindings: dict[str, str] = {}
        # 第二阶段: 用 bootstrap 出来的概念词表作语义召回的候选池。这些概念
        # 必须先进入 concepts/index, 否则召回命中的 id 会被后续查找丢弃。
        if semantic_pool:
            for concept in semantic_pool:
                concepts.setdefault(concept.id, concept)
                if concept.id not in index.concepts:
                    index.add(concept)
        semantic_hits = (
            self._semantic_hits(proposals, list(concepts.values()))
            if semantic_pool
            else {}
        )

        for proposal in proposals:
            candidates = retrieve_candidates(
                proposal,
                RegistrySnapshot(),
                index=index,
                k=self.k,
                channels=self.channels,
                semantic_hits=semantic_hits.get(proposal.id),
            )
            retrieved_by_proposal[proposal.id] = list(candidates)
            proposal_concept = self._materialise(proposal, concepts)
            indexed = index.concepts.get(proposal_concept.id)
            if indexed is None:
                index.add(proposal_concept)
            concepts[proposal_concept.id] = proposal_concept

            premerge_bindings[proposal.id] = proposal_concept.id
            best_equivalent: Optional[tuple[Candidate, RelationProposal]] = None
            pairs: list[tuple[Candidate, Concept, Concept, MentionProposal]] = []
            for candidate in candidates[: self.judge_k]:
                other = concepts.get(candidate.concept_id)
                if other is None:
                    continue
                if proposal_concept is not None and other.id == proposal_concept.id:
                    continue
                pairs.append((candidate, proposal_concept or other, other, proposal))
            for (candidate, lhs, rhs, mention), verdict in self._judge_pairs(pairs):
                _record(relation_proposals, verdict)
                decisions.append(
                    Decision(
                        mention_id=proposal.id,
                        item_id=proposal.item_id,
                        surface=proposal.surface,
                        candidate_id=other.id,
                        channel=candidate.channel.value,
                        score=candidate.score,
                        strong=candidate.strong,
                        relation=verdict.type.value,
                        status=verdict.status.value,
                        grounds=verdict.grounds,
                        counter_examples=verdict.counter_examples,
                        bound_concept_id=proposal_concept.id
                        if proposal_concept
                        else other.id,
                    )
                )
                if verdict.type is RelationType.EQUIVALENT:
                    ok, _reason = review_relation(
                        proposal_concept or other, other, verdict
                    )
                    if ok and (
                        best_equivalent is None
                        or candidate.score > best_equivalent[0].score
                    ):
                        best_equivalent = (candidate, verdict)

            bound = proposal_concept
            if best_equivalent is not None:
                candidate, verdict = best_equivalent
                other = concepts[candidate.concept_id]
                verdict = verdict.model_copy(
                    update={"status": InterpretationStatus.VALIDATED}
                )
                _record(relation_proposals, verdict)
                merges.append((proposal_concept.id, other.id))
                bound = other if self.merge_mode == "pairwise" else proposal_concept

            if bound is None:
                continue
            mentions.append(
                Mention(
                    item_id=proposal.item_id,
                    span=proposal.span,
                    surface=proposal.surface,
                    context=proposal.context,
                    concept_id=bound.id,
                    candidate_ids=tuple(c.concept_id for c in candidates[: self.k]),
                    status=InterpretationStatus.VALIDATED
                    if bound.id != (proposal_concept.id if proposal_concept else "")
                    else InterpretationStatus.CANDIDATE,
                )
            )

        # ---- apply the merges ------------------------------------------
        (
            concepts,
            mentions,
            relations,
            applied_relations,
            redirect,
            pairwise_merges,
        ) = self._apply_merges(
            concepts, mentions, relations, merges
        )
        review_log, promoted, refused = _review_log(concepts, tuple(relation_proposals.values()))
        base_ids = set(base.concept_map())
        added_item_ids = {item.id for item in item_list}

        delta = reconcile(
            tuple(relation_proposals.values()),
            build_snapshot(tuple(concepts.values()), tuple(mentions), relations),
            new_concepts=tuple(),
            new_mentions=(),
            revision=base.revision + 1,
            merge=self.merge_mode == "checked",
            pre_clusters=redirect or None,
        )
        delta = delta.model_copy(
            update={
                "review_log": tuple(review_log),
                "promoted_relations": tuple(sorted(promoted)),
                "refused_relations": tuple(sorted(refused)),
                "merged": tuple(pairwise_merges) + delta.merged,
                "new_concepts": tuple(c for c in concepts.values() if c.id not in base_ids),
                "new_mentions": tuple(m for m in mentions if m.item_id in added_item_ids),
            }
        )
        final_mentions = list(mentions)
        final_relations = {r.id: r for r in (*relations, *delta.new_relations)}
        final_concepts = (concepts | {c.id: c for c in delta.updated_concepts}).values()
        rebound_by_key = {
            (m.item_id, m.span.start, m.span.end): m for m in delta.rebound_mentions
        }
        final_mentions = [
            rebound_by_key.get((m.item_id, m.span.start, m.span.end), m)
            for m in final_mentions
        ]
        snapshot_out = build_snapshot(
            final_concepts, final_mentions, final_relations.values(), base.facts, revision=base.revision + 1
        )
        elapsed = time.perf_counter() - started
        return BuildResult(
            snapshot=snapshot_out,
            delta=delta,
            decisions=decisions,
            extraction=extraction,
            mentions=proposals,
            pending=list(delta.pending),
            candidates=retrieved_by_proposal,
            premerge_bindings=premerge_bindings,
            timing={
                "items": len(item_list),
                "mentions": len(proposals),
                "decisions": len(decisions),
                "seconds": round(elapsed, 3),
                "merge_mode": self.merge_mode,
            },
        )

    @staticmethod
    def _materialise(proposal: MentionProposal, concepts: dict[str, Concept]) -> Concept:
        """Materialise the candidate or reuse the same evidenced sense."""
        cid = _proposal_concept_id(proposal)
        current = concepts.get(cid)
        if current is None:
            return Concept(
                id=cid,
                kind=proposal.kind,
                canonical_name=proposal.surface,
                definition=proposal.definition,
                scope=proposal.scope,
                signature=proposal.signature,
                evidence=proposal.evidence,
                status=InterpretationStatus.CANDIDATE,
            )
        evidence = {
            ev.model_dump_json(): ev for ev in (*current.evidence, *proposal.evidence)
        }
        updates = {"evidence": tuple(evidence[key] for key in sorted(evidence))}
        if current.status is InterpretationStatus.DEPRECATED and current.replaced_by is None:
            updates.update(status=InterpretationStatus.CANDIDATE)
        return current.model_copy(update=updates)

    def _apply_merges(
        self,
        concepts: dict[str, Concept],
        mentions: list[Mention],
        relations: list[Relation],
        merges: Sequence[tuple[str, str]],
    ) -> tuple[
        dict[str, Concept],
        list[Mention],
        list[Relation],
        list[Relation],
        dict[str, str],
        list[MergeRecord],
    ]:
        """Apply the pairwise merges (arm C) or leave them to reconcile (arm D).

        The pairwise mode applies every validated equivalent edge as it is
        seen, without the cluster conflict checks, and the surviving concept
        is the one that was already in the registry: the result therefore
        depends on the order of the items.  The checked mode leaves the edges
        to the union-find of reconcile.py, which is order independent.
        """
        if self.merge_mode != "pairwise":
            return concepts, mentions, relations, [], {}, []
        # pairwise: the existing registry concept wins, no conflict check
        redirect: dict[str, str] = {}
        records: list[MergeRecord] = []
        for source, target in merges:
            if source == target:
                continue
            src, tgt = concepts.get(source), concepts.get(target)
            if src is None or tgt is None:
                continue
            if source in redirect:
                continue
            aliases = tuple(
                sorted(
                    (set(tgt.aliases) | {src.canonical_name} | set(src.aliases))
                    - {tgt.canonical_name}
                )
            )
            concepts[target] = tgt.model_copy(
                update={
                    "aliases": aliases,
                    "evidence": tgt.evidence + src.evidence,
                    "revision": tgt.revision + 1,
                }
            )
            concepts[source] = src.model_copy(
                update={
                    "status": InterpretationStatus.DEPRECATED,
                    "replaced_by": target,
                    "revision": src.revision + 1,
                }
            )
            redirect[source] = target
            records.append(
                MergeRecord(
                    kept_id=target,
                    merged_ids=(source,),
                    members=tuple(sorted({source, target})),
                    reason=(
                        "pairwise merge (arm C): the validated equivalent edge was "
                        "applied without the cluster conflict checks"
                    ),
                )
            )
        if redirect:
            mentions = [
                m.model_copy(
                    update={"concept_id": redirect.get(m.concept_id, m.concept_id)}
                )
                for m in mentions
            ]
        return concepts, mentions, relations, [], redirect, records

    # -- incremental -----------------------------------------------------
    def update(
        self,
        snapshot: RegistrySnapshot,
        changed_items: Sequence,
        deleted_item_ids: Sequence[str] = (),
    ) -> BuildResult:
        """Apply a batch of added / changed / deleted items to a snapshot."""
        started = time.perf_counter()
        concepts: dict[str, Concept] = {c.id: c for c in snapshot.concepts}
        mentions: list[Mention] = list(snapshot.mentions)
        relations: list[Relation] = list(snapshot.relations)
        deleted = set(deleted_item_ids)

        # 1. drop the mentions of the changed and the deleted items
        changed_ids = {i.id for i in changed_items}
        affected_ids = changed_ids | deleted
        kept_mentions = [m for m in mentions if m.item_id not in affected_ids]
        removed_mentions = [m for m in mentions if m.item_id in affected_ids]

        # Retire evidence from superseded editions before generating new assertions.
        invalidated: list[str] = []
        for index, relation in enumerate(relations):
            remaining = tuple(ev for ev in relation.evidence if ev.item_id not in affected_ids)
            if remaining != relation.evidence:
                invalidated.append(relation.id)
                relations[index] = relation.model_copy(
                    update={
                        "evidence": remaining,
                        "status": InterpretationStatus.UNRESOLVED,
                        "revision": relation.revision + 1,
                    }
                )
        for cid, concept in tuple(concepts.items()):
            remaining = tuple(ev for ev in concept.evidence if ev.item_id not in affected_ids)
            if remaining != concept.evidence:
                updates = {"evidence": remaining, "revision": concept.revision + 1}
                if not remaining:
                    updates.update(status=InterpretationStatus.DEPRECATED, replaced_by=None)
                concepts[cid] = concept.model_copy(update=updates)

        kept_mentions, alias_rebound, alias_unknown = self._retire_alias_links(
            snapshot, concepts, kept_mentions, set(invalidated)
        )

        # 2. re-extract the changed items and re-bind their mentions
        proposals, extraction = extract_mentions(
            sorted(changed_items, key=lambda i: i.id),
            extractor=self.extractor,
            report=True,
        )
        decisions: list[Decision] = []
        relation_proposals: dict[str, RelationProposal] = {}
        merges: list[tuple[str, str]] = []
        index = RegistryIndex.build(
            build_snapshot(tuple(concepts.values()), tuple(kept_mentions))
        )
        retrieved_by_proposal: dict[str, list[Candidate]] = {}
        premerge_bindings: dict[str, str] = {}
        new_mentions: list[Mention] = []
        for proposal in proposals:
            candidates = retrieve_candidates(
                proposal,
                RegistrySnapshot(),
                index=index,
                k=self.k,
                channels=self.channels,
            )
            retrieved_by_proposal[proposal.id] = list(candidates)
            proposal_concept = self._materialise(proposal, concepts)
            if proposal_concept.id not in index.concepts:
                index.add(proposal_concept)
            concepts[proposal_concept.id] = proposal_concept
            premerge_bindings[proposal.id] = proposal_concept.id
            best_equivalent: Optional[tuple[Candidate, RelationProposal]] = None
            pairs: list[tuple[Candidate, Concept, Concept, MentionProposal]] = []
            for candidate in candidates[: self.judge_k]:
                other = concepts.get(candidate.concept_id)
                if other is None:
                    continue
                if proposal_concept is not None and other.id == proposal_concept.id:
                    continue
                pairs.append((candidate, proposal_concept or other, other, proposal))
            for (candidate, lhs, rhs, mention), verdict in self._judge_pairs(pairs):
                _record(relation_proposals, verdict)
                decisions.append(
                    Decision(
                        mention_id=proposal.id,
                        item_id=proposal.item_id,
                        surface=proposal.surface,
                        candidate_id=other.id,
                        channel=candidate.channel.value,
                        score=candidate.score,
                        strong=candidate.strong,
                        relation=verdict.type.value,
                        status=verdict.status.value,
                        grounds=verdict.grounds,
                        counter_examples=verdict.counter_examples,
                        bound_concept_id=proposal_concept.id
                        if proposal_concept
                        else other.id,
                    )
                )
                if verdict.type is RelationType.EQUIVALENT:
                    ok, _ = review_relation(
                        proposal_concept or other, other, verdict
                    )
                    if ok and (
                        best_equivalent is None
                        or candidate.score > best_equivalent[0].score
                    ):
                        best_equivalent = (candidate, verdict)
            bound = proposal_concept
            if best_equivalent is not None:
                candidate, verdict = best_equivalent
                other = concepts[candidate.concept_id]
                verdict = verdict.model_copy(
                    update={"status": InterpretationStatus.VALIDATED}
                )
                _record(relation_proposals, verdict)
                merges.append((proposal_concept.id, other.id))
                bound = other if self.merge_mode == "pairwise" else proposal_concept
            if bound is None:
                continue
            new_mentions.append(
                Mention(
                    item_id=proposal.item_id,
                    span=proposal.span,
                    surface=proposal.surface,
                    context=proposal.context,
                    concept_id=bound.id,
                    candidate_ids=tuple(c.concept_id for c in candidates[: self.k]),
                    status=InterpretationStatus.VALIDATED
                    if bound.id != (proposal_concept.id if proposal_concept else "")
                    else InterpretationStatus.CANDIDATE,
                )
            )

        # 3. split detection: one old concept whose mentions now differ
        splits = self._detect_splits(removed_mentions, new_mentions)
        # a split is never a blind redirect: the remaining mentions of the old
        # concept are rebound one by one on their own evidence
        kept_mentions, rebound, split_unresolved = self._rebind_split_mentions(
            splits, kept_mentions, concepts
        )

        original_concepts = snapshot.concept_map()
        deprecated = [
            cid for cid, concept in concepts.items()
            if cid in original_concepts
            and concept.status is InterpretationStatus.DEPRECATED
            and original_concepts[cid].status is not InterpretationStatus.DEPRECATED
        ]

        # 6. commit the batch atomically
        all_mentions = kept_mentions + new_mentions
        (
            concepts,
            all_mentions,
            relations,
            _applied_relations,
            redirect,
            pairwise_merges,
        ) = self._apply_merges(
            concepts, all_mentions, relations, merges
        )
        review_log, promoted, refused = _review_log(concepts, tuple(relation_proposals.values()))
        delta = reconcile(
            tuple(relation_proposals.values()),
            build_snapshot(tuple(concepts.values()), tuple(all_mentions), relations),
            new_concepts=(),
            new_mentions=(),
            revision=snapshot.revision + 1,
            merge=self.merge_mode == "checked",
            pre_clusters=redirect or None,
        )
        delta = delta.model_copy(
            update={
                "review_log": tuple(review_log),
                "promoted_relations": tuple(sorted(promoted)),
                "refused_relations": tuple(sorted(refused)),
                "merged": tuple(pairwise_merges) + delta.merged,
            }
        )
        final_mentions = list(all_mentions)
        final_relations = {r.id: r for r in (*relations, *delta.new_relations)}
        final_concepts = (concepts | {c.id: c for c in delta.updated_concepts}).values()
        rebound_by_key = {
            (m.item_id, m.span.start, m.span.end): m for m in delta.rebound_mentions
        }
        final_mentions = [
            rebound_by_key.get((m.item_id, m.span.start, m.span.end), m)
            for m in final_mentions
        ]
        snapshot_out = build_snapshot(
            final_concepts,
            final_mentions,
            final_relations.values(),
            snapshot.facts,
            revision=snapshot.revision + 1,
        )
        elapsed = time.perf_counter() - started
        delta = delta.model_copy(
            update={
                "split": splits,
                "rebound_mentions": tuple(alias_rebound) + tuple(rebound) + delta.rebound_mentions,
                "new_mentions": tuple(new_mentions),
                "new_concepts": tuple(c for c in snapshot_out.concepts if c.id not in original_concepts),
                "impacted_ids": tuple(sorted(
                    {m.concept_id for m in (*removed_mentions, *new_mentions, *rebound, *alias_rebound) if m.concept_id}
                    | {cid for r in relations if r.id in invalidated for cid in (r.lhs, r.rhs)}
                    | {cid for merge in delta.merged for cid in merge.members}
                )),
                "unresolved": tuple(delta.unresolved) + tuple(alias_unknown) + tuple(split_unresolved),
                "invalidated_relations": tuple(
                    sorted(set(delta.invalidated_relations) | set(invalidated))
                ),
                "deprecated": tuple(sorted(set(delta.deprecated) | set(deprecated))),
            }
        )
        return BuildResult(
            snapshot=snapshot_out,
            delta=delta,
            decisions=decisions,
            extraction=extraction,
            mentions=proposals,
            pending=list(delta.pending),
            candidates=retrieved_by_proposal,
            premerge_bindings=premerge_bindings,
            timing={
                "changed_items": len(changed_items),
                "deleted_items": len(deleted),
                "new_mentions": len(new_mentions),
                "removed_mentions": len(removed_mentions),
                "splits": len(splits),
                "seconds": round(elapsed, 3),
                "merge_mode": self.merge_mode,
            },
        )

    @staticmethod
    def _retire_alias_links(
        snapshot: RegistrySnapshot,
        concepts: dict[str, Concept],
        mentions: Sequence[Mention],
        invalidated: set[str],
    ) -> tuple[list[Mention], list[Mention], list[Unresolved]]:
        """Withdraw redirects supported by an invalidated equivalence.

        Keep the previous snapshot immutable. Rebind a mention only when one
        surviving source anchor identifies the pre-merge sense.
        """
        previous = snapshot.concept_map()
        invalid_links = [
            relation for relation in snapshot.validated_relations()
            if relation.type is RelationType.EQUIVALENT and relation.id in invalidated
        ]
        groups: dict[str, list[str]] = {}
        for link in invalid_links:
            for cid in (link.lhs, link.rhs):
                original = previous.get(cid)
                if original and original.replaced_by in concepts:
                    groups.setdefault(original.replaced_by, []).append(cid)
        for rep, members in groups.items():
            affected_aliases = {previous[cid].canonical_name for cid in members}
            current = concepts[rep]
            concepts[rep] = current.model_copy(update={
                "aliases": tuple(alias for alias in current.aliases if alias not in affected_aliases),
                "revision": current.revision + 1,
            })
            for cid in set(members):
                old = concepts[cid]
                concepts[cid] = old.model_copy(update={
                    "replaced_by": None,
                    "status": (
                        InterpretationStatus.CANDIDATE if old.evidence
                        else InterpretationStatus.DEPRECATED
                    ),
                    "revision": old.revision + 1,
                })
        out = []
        rebound = []
        unresolved = []
        for mention in mentions:
            aliases = groups.get(mention.concept_id)
            if not aliases or normalise(concepts[mention.concept_id].canonical_name) == normalise(mention.surface):
                out.append(mention)
                continue
            matches = [
                cid for cid in sorted(set(aliases))
                if normalise(concepts[cid].canonical_name) == normalise(mention.surface)
                and any(ev.item_id == mention.item_id and ev.span == mention.span for ev in concepts[cid].evidence)
            ]
            rebound_mention = mention.model_copy(update={
                "concept_id": matches[0] if len(matches) == 1 else None,
                "status": InterpretationStatus.CANDIDATE if len(matches) == 1 else InterpretationStatus.UNRESOLVED,
                "candidate_ids": tuple(sorted(set((*aliases, *mention.candidate_ids)))),
            })
            if len(matches) != 1:
                unresolved.append(Unresolved(
                    id=f"alias-unresolved-{mention.item_id}-{mention.span.start}",
                    reason="the prior equivalence lost its source evidence and the surviving mention has no unique binding",
                    span=mention.span,
                    detail=mention.surface,
                ))
            rebound.append(rebound_mention)
            out.append(rebound_mention)
        return out, rebound, unresolved

    @staticmethod
    def _detect_splits(
        removed: Sequence[Mention],
        new: Sequence[Mention],
    ) -> tuple[SplitRecord, ...]:
        """A concept whose mentions now split into several successors."""
        old_by_concept: dict[str, list[Mention]] = {}
        for mention in removed:
            if mention.concept_id:
                old_by_concept.setdefault(mention.concept_id, []).append(mention)
        successors_by_occurrence: dict[tuple[str, str], set[str]] = {}
        for mention in new:
            if mention.concept_id:
                successors_by_occurrence.setdefault(
                    (mention.item_id, mention.surface), set()
                ).add(mention.concept_id)
        out: list[SplitRecord] = []
        for concept_id, old_mentions in sorted(old_by_concept.items()):
            successors = sorted({
                successor
                for mention in old_mentions
                for successor in successors_by_occurrence.get((mention.item_id, mention.surface), ())
            })
            if len(successors) >= 2:
                out.append(
                    SplitRecord(
                        old_id=concept_id,
                        new_ids=tuple(successors),
                        mention_ids=tuple(
                            sorted(m.item_id + "@" + str(m.span.start) for m in old_mentions)
                        ),
                        reason=(
                            "该概念的提及在新版本中被分到 "
                            + str(len(successors))
                            + " 个不同的概念上，按提及逐一重绑定"
                        ),
                    )
                )
        return tuple(out)

    @staticmethod
    def _rebind_split_mentions(
        splits: Sequence[SplitRecord],
        mentions: list[Mention],
        concepts: dict[str, Concept],
    ) -> tuple[list[Mention], list[Mention], list[Unresolved]]:
        """Rebind the mentions of a split concept onto its successors.

        Doc/01: "拆分不得盲目 redirect，必须重绑原 Mention".  Every mention is
        rebound on the evidence of its own surface; when the surface does not
        identify a single successor the mention keeps the old concept and an
        explicit unresolved reason is recorded instead of a silent redirect.
        """
        if not splits:
            return mentions, [], []
        out: list[Mention] = []
        rebound: list[Mention] = []
        unresolved: list[Unresolved] = []
        by_old = {s.old_id: s for s in splits}
        for mention in mentions:
            split = by_old.get(mention.concept_id or "")
            if split is None:
                out.append(mention)
                continue
            successors = [
                c for c in (concepts.get(cid) for cid in (*split.new_ids, split.old_id))
                if c is not None and c.evidence
            ]
            if not successors:
                out.append(mention)
                continue
            surface = normalise(mention.surface)
            context = normalise(mention.context)
            grounded = [
                c for c in successors
                if normalise(c.canonical_name) == surface
                and c.definition and normalise(c.definition) in context
            ]
            chosen = grounded[0] if len(grounded) == 1 else None
            if chosen is None:
                unresolved.append(
                    Unresolved(
                        id=(
                            "split-unresolved-"
                            + mention.item_id
                            + "-"
                            + str(mention.span.start)
                        ),
                        reason=(
                            "concept "
                            + split.old_id
                            + " was split into "
                            + str(len(split.new_ids))
                            + " concepts; this mention could not be attributed to "
                            "a single successor and was therefore not redirected"
                        ),
                        span=mention.span,
                        detail=mention.surface,
                    )
                )
                unresolved_mention = mention.model_copy(update={
                    "concept_id": None,
                    "status": InterpretationStatus.UNRESOLVED,
                    "candidate_ids": tuple(sorted(set((*split.new_ids, *mention.candidate_ids)))),
                })
                out.append(unresolved_mention)
                rebound.append(unresolved_mention)
                continue
            new_mention = mention.model_copy(
                update={
                    "concept_id": chosen.id,
                    "status": InterpretationStatus.VALIDATED,
                }
            )
            out.append(new_mention)
            rebound.append(new_mention)
        return out, rebound, unresolved
