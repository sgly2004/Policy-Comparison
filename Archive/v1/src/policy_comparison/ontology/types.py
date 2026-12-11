"""Proposal and delta types for the ontology module (Issue #2 / M1).

The *frozen* shared contract lives in policy_comparison.schemas
(Concept / Mention / Relation / RegistrySnapshot / ...).  Everything in this
module is a *working* type used between the stages of Doc/01:

    extract_mentions -> retrieve_candidates -> classify_relation -> reconcile

None of these types may enter the background theory B directly: only
Relation objects with status == VALIDATED and a logical type do
(see RegistrySnapshot.validated_relations).
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict

from ..schemas import (
    ArgumentMapping,
    Concept,
    ConceptKind,
    EvidenceRef,
    Expr,
    InterpretationStatus,
    Mention,
    Relation,
    RelationType,
    Signature,
    SourceSpan,
    Unresolved,
)


class ExtractionBackend(str, Enum):
    """Which extractor produced a mention."""

    RULE = "rule"
    LLM = "llm"
    GOLD = "gold"


class RecallChannel(str, Enum):
    """Which recall channel produced a candidate.

    Doc/01 requires a *merged* candidate set, not a single top-k channel, and
    a typed index per channel.  Six independent channels are implemented:

    * EXACT_NAME  -- the normalised canonical name is identical;
    * ALIAS       -- the normalised alias is identical (or an alias covers
                     the surface under the containment guard);
    * NGRAM       -- character n-gram overlap of the surface and the names;
    * LEXICAL     -- Okapi BM25 over the tokenised concept documents;
    * EMBEDDING   -- cosine over the hashed character n-gram TF-IDF space
    #               (lexical baseline only);
    * SEMANTIC    -- dense vectors from a real semantic embedding model
    #               (Qwen3-Embedding) plus a cross-encoder reranker;
    * CONTEXT     -- co-occurrence of the concepts in the context window of
                     the mention and in the same source item.

    DEFINITION is a seventh, optional channel over the definition vectors and
    LLM_EXPANDED is reserved for a gateway-driven expansion.
    """

    EXACT_NAME = "exact_name"
    ALIAS = "alias"
    NGRAM = "ngram"
    LEXICAL = "lexical"
    EMBEDDING = "embedding"
    #: 真实语义 Embedding 通道 (服务器上的 Qwen3-Embedding-4B 稠密向量
    #: + bge-reranker-v2-m3 交叉编码重排)。与 EMBEDDING 的字符 n-gram
    #: 哈希词法基线严格区分: 后者只作词法基线, 不能当作语义实验。
    SEMANTIC = "semantic"
    CONTEXT = "context"
    DEFINITION = "definition"
    LLM_EXPANDED = "llm_expanded"

    @classmethod
    def hybrid(cls) -> tuple["RecallChannel", ...]:
        """The six channels of the hybrid (arm C / arm D) recall."""
        return (
            cls.EXACT_NAME,
            cls.ALIAS,
            cls.NGRAM,
            cls.LEXICAL,
            cls.EMBEDDING,
            cls.CONTEXT,
        )

    @classmethod
    def exact_alias(cls) -> tuple["RecallChannel", ...]:
        """The channels of arm A (exact name + alias)."""
        return (cls.EXACT_NAME, cls.ALIAS)

    @classmethod
    def embedding_only(cls) -> tuple["RecallChannel", ...]:
        """The channels of arm B (hashed lexical baseline only)."""
        return (cls.EMBEDDING,)

    @classmethod
    def semantic_only(cls) -> tuple["RecallChannel", ...]:
        """The real semantic embedding channel only.

        与 `embedding_only` (字符 n-gram 哈希词法基线) 严格分组: R1-01 要求
        hash 与真实 embedding 的结果不得混报。
        """
        return (cls.SEMANTIC,)

    @classmethod
    def hybrid_semantic(cls) -> tuple["RecallChannel", ...]:
        """混合召回 + 真实语义通道 (hash 与真实 embedding 分组的对照臂)。"""
        return cls.hybrid() + (cls.SEMANTIC,)


class JudgeBackend(str, Enum):
    """Which relation judge produced a verdict."""

    DETERMINISTIC = "deterministic"
    LLM = "llm"


class MentionProposal(BaseModel):
    """A minimal semantic unit proposed for one Item.

    'unresolved' is explicit: a proposal may carry a concrete extraction
    *and* still have parts that could not be pinned down.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    item_id: str
    span: SourceSpan
    surface: str
    context: str = ""
    kind: ConceptKind
    definition: str = ""
    scope: Optional[str] = None
    signature: Optional[Signature] = None
    chapter_path: tuple[str, ...] = ()
    evidence: tuple[EvidenceRef, ...] = ()
    unresolved: tuple[Unresolved, ...] = ()
    # proposal | definition | reference -- what the surface does in the clause
    role: str = "proposal"
    backend: ExtractionBackend = ExtractionBackend.RULE
    # free-form parameter names mentioned next to the surface
    params: tuple[str, ...] = ()

    def with_unresolved(self, part: Unresolved) -> "MentionProposal":
        return self.model_copy(update={"unresolved": self.unresolved + (part,)})


class Candidate(BaseModel):
    """One retrieved candidate concept for a mention proposal."""

    model_config = ConfigDict(frozen=True)

    concept_id: str
    score: float
    channel: RecallChannel
    rank: int = 0
    matched: Optional[str] = None
    # True when the match is a strong one (not only a generic-word hit)
    strong: bool = False
    #: every channel that produced this candidate (the candidate set is the
    #: *merge* of the channels, not the output of a single top-k)
    channels: tuple[RecallChannel, ...] = ()


class RelationProposal(BaseModel):
    """A judged relation between two concepts, before it enters the registry."""

    model_config = ConfigDict(frozen=True)

    id: str
    type: RelationType
    lhs: str
    rhs: str
    status: InterpretationStatus = InterpretationStatus.CANDIDATE
    grounds: str = ""
    evidence: tuple[EvidenceRef, ...] = ()
    counter_examples: tuple[str, ...] = ()
    argument_mapping: Optional[ArgumentMapping] = None
    guard: Optional[Expr] = None
    decided_by: JudgeBackend = JudgeBackend.DETERMINISTIC
    # candidate-pair bookkeeping for the metrics
    score: float = 0.0

    @property
    def is_logical(self) -> bool:
        return self.type in (
            RelationType.EQUIVALENT,
            RelationType.SUBCLASS,
            RelationType.IMPLIES,
            RelationType.DISJOINT,
        )


class MergeRecord(BaseModel):
    """One union-find merge that was actually performed."""

    model_config = ConfigDict(frozen=True)

    kept_id: str
    merged_ids: tuple[str, ...]
    members: tuple[str, ...]
    reason: str = ""


class SplitRecord(BaseModel):
    """One concept that was replaced by several successors."""

    model_config = ConfigDict(frozen=True)

    old_id: str
    new_ids: tuple[str, ...]
    mention_ids: tuple[str, ...] = ()
    reason: str = ""


class GlobalIssue(BaseModel):
    """A structural problem found by the global repair step.

    Each kind is reported *separately* (Doc/01: subclass cycles, implication
    cycles, mutual-exclusion contradictions, orphans and duplicate aliases are
    distinct findings).
    """

    model_config = ConfigDict(frozen=True)

    kind: str
    detail: str
    ids: tuple[str, ...] = ()


class RegistryDelta(BaseModel):
    """The result of one batch of registry work."""

    model_config = ConfigDict(frozen=True)

    revision: int = 0
    new_concepts: tuple[Concept, ...] = ()
    updated_concepts: tuple[Concept, ...] = ()
    merged: tuple[MergeRecord, ...] = ()
    split: tuple[SplitRecord, ...] = ()
    deprecated: tuple[str, ...] = ()
    redirects: tuple[tuple[str, str], ...] = ()
    new_mentions: tuple[Mention, ...] = ()
    rebound_mentions: tuple[Mention, ...] = ()
    invalidated_relations: tuple[str, ...] = ()
    new_relations: tuple[Relation, ...] = ()
    pending: tuple[RelationProposal, ...] = ()
    impacted_ids: tuple[str, ...] = ()
    unresolved: tuple[Unresolved, ...] = ()
    issues: tuple[GlobalIssue, ...] = ()
    log: tuple[str, ...] = ()
    #: the independent review of every logical edge that was proposed.
    #: Each entry records the edge, the verdict and the reason, so that the
    #: promotion to 'validated' can be counted separately from the judgement.
    review_log: tuple[dict, ...] = ()
    #: relations that the independent review promoted to 'validated'
    promoted_relations: tuple[str, ...] = ()
    #: relations that the independent review refused to promote
    refused_relations: tuple[str, ...] = ()

    def summary(self) -> dict:
        return {
            "revision": self.revision,
            "new_concepts": len(self.new_concepts),
            "updated_concepts": len(self.updated_concepts),
            "merged_clusters": len(self.merged),
            "merged_concepts": sum(len(m.merged_ids) for m in self.merged),
            "splits": len(self.split),
            "deprecated": len(self.deprecated),
            "redirects": len(self.redirects),
            "new_mentions": len(self.new_mentions),
            "rebound_mentions": len(self.rebound_mentions),
            "invalidated_relations": len(self.invalidated_relations),
            "new_relations": len(self.new_relations),
            "pending": len(self.pending),
            "issues": len(self.issues),
            "promoted_relations": len(self.promoted_relations),
            "refused_relations": len(self.refused_relations),
        }


class ItemExtraction(BaseModel):
    """The extraction outcome for exactly one Item.

    M1-01: every Item ends with either concrete extractions or an evidenced
    unresolved reason -- never silently with nothing.
    """

    model_config = ConfigDict(frozen=True)

    item_id: str
    mentions: tuple[MentionProposal, ...] = ()
    unresolved: tuple[Unresolved, ...] = ()

    @property
    def resolved(self) -> bool:
        return bool(self.mentions)


class ExtractReport(BaseModel):
    """Aggregate extraction statistics."""

    model_config = ConfigDict(frozen=True)

    items_seen: int = 0
    items_with_mentions: int = 0
    items_unresolved: int = 0
    mentions: int = 0
    per_item: tuple[ItemExtraction, ...] = ()

    def unresolved_items(self) -> list[str]:
        return [i.item_id for i in self.per_item if not i.resolved]


class Unknown(BaseModel):
    """The answer of policy_comparison.ontology.registry.resolve when a
    symbol id cannot be resolved."""

    model_config = ConfigDict(frozen=True)

    symbol_id: str
    reason: str = "symbol id is not present in the registry snapshot"

    def __bool__(self) -> bool:  # pragma: no cover - trivial
        return False


__all__ = [
    "ArgumentMapping",
    "Candidate",
    "Concept",
    "ConceptKind",
    "EvidenceRef",
    "Expr",
    "ExtractReport",
    "ExtractionBackend",
    "GlobalIssue",
    "InterpretationStatus",
    "ItemExtraction",
    "JudgeBackend",
    "Mention",
    "MentionProposal",
    "MergeRecord",
    "RecallChannel",
    "RegistryDelta",
    "Relation",
    "RelationProposal",
    "RelationType",
    "Signature",
    "SourceSpan",
    "SplitRecord",
    "Unresolved",
    "Unknown",
]
