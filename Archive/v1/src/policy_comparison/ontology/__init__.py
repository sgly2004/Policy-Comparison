"""Business concept registry: construction, alignment and maintenance.

This package implements Issue #2 / M1 of the Policy-Comparison project.

Public interface (Doc/01):

    extract_mentions(items)          -> list[MentionProposal]
    retrieve_candidates(p, snapshot)  -> list[Candidate]
    classify_relation(a, b, context) -> RelationProposal
    reconcile(proposals, snapshot)   -> RegistryDelta
    apply_items(snapshot, items)     -> RegistryDelta
    resolve(symbol_id, snapshot)      -> Concept | Unknown

The frozen shared contract lives in policy_comparison.schemas; this package
only consumes it.
"""
from __future__ import annotations

from .classify import (
    DeterministicJudge,
    JudgementContext,
    LLMJudge,
    RelationJudge,
    classify_relation,
    judge_deterministic,
    relation_id,
    scope_conflict,
    signature_conflict,
)
from .embeddings import HashingEncoder, VectorIndex
from .extract import (
    DocumentContext,
    Extractor,
    LLMExtractor,
    RuleExtractor,
    build_document_contexts,
    extract_mentions,
)
from .llm import GatewayClient, GatewayUnavailable, LLMUsage
from .matcher import (
    RegistryIndex,
    kind_compatibility,
    retrieve_candidates,
    retrieve_candidates_batch,
)
from .metrics import (
    ArmMetrics,
    b_cubed,
    candidate_recall_metrics,
    equivalent_precision_metrics,
    extraction_metrics,
    map_clusters_to_gold,
    merge_metrics,
    pairwise_prf,
    unknown_rate,
)
from .pipeline import (
    BuildResult,
    Decision,
    OntologyBuilder,
    review_relation,
)
from .reconcile import UnionFind, reconcile
from .registry import RegistryStore, build_snapshot, resolve
from .types import (
    Candidate,
    ExtractReport,
    ExtractionBackend,
    GlobalIssue,
    ItemExtraction,
    JudgeBackend,
    MentionProposal,
    MergeRecord,
    RecallChannel,
    RegistryDelta,
    RelationProposal,
    SplitRecord,
    Unknown,
)

__all__ = [
    "ArmMetrics",
    "BuildResult",
    "Candidate",
    "Decision",
    "DeterministicJudge",
    "DocumentContext",
    "ExtractReport",
    "ExtractionBackend",
    "Extractor",
    "GatewayClient",
    "GatewayUnavailable",
    "GlobalIssue",
    "HashingEncoder",
    "ItemExtraction",
    "JudgeBackend",
    "JudgementContext",
    "LLMExtractor",
    "LLMJudge",
    "LLMUsage",
    "MentionProposal",
    "MergeRecord",
    "OntologyBuilder",
    "RecallChannel",
    "RegistryDelta",
    "RegistryIndex",
    "RegistryStore",
    "RelationJudge",
    "RelationProposal",
    "RuleExtractor",
    "SplitRecord",
    "UnionFind",
    "Unknown",
    "VectorIndex",
    "apply_items",
    "b_cubed",
    "build_document_contexts",
    "build_snapshot",
    "candidate_recall_metrics",
    "classify_relation",
    "equivalent_precision_metrics",
    "extract_mentions",
    "extraction_metrics",
    "judge_deterministic",
    "kind_compatibility",
    "map_clusters_to_gold",
    "merge_metrics",
    "pairwise_prf",
    "reconcile",
    "relation_id",
    "resolve",
    "retrieve_candidates",
    "retrieve_candidates_batch",
    "review_relation",
    "scope_conflict",
    "signature_conflict",
    "unknown_rate",
]


def apply_items(snapshot, changed_items, *, deleted_item_ids=(), **kwargs):
    """Apply a batch of changed items to a registry snapshot.

    Doc/01 interface: ``apply_items(snapshot, changed_items) -> RegistryDelta``.
    Thin wrapper around OntologyBuilder.update that keeps the Doc/01 name and
    the Doc/01 return type.
    """
    builder = OntologyBuilder(**kwargs)
    return builder.update(snapshot, changed_items, deleted_item_ids).delta
