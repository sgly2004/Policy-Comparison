"""retrieve_candidates: hybrid, typed candidate recall (Issue #2 / M1).

Doc/01 requires a *merged* candidate set (exact/alias + lexical/character +
embedding), not a single top-k channel, and it requires that a frequent
generic word never becomes a strong match on its own.

The index keeps one sub-index per ConceptKind ("typed indices"), so that a
kind-incompatible concept can never win a recall channel by accident, and it
tracks how often a surface occurs across the corpus so that generic words are
demoted.

Six independent channels are implemented and each of them may be switched
off separately (this is what the A/B/C/D ablation needs):

    EXACT_NAME   the normalised canonical name is identical
    ALIAS        the normalised alias is identical (or an alias covers the
                 surface under the containment guard)
    NGRAM        character n-gram overlap of the surface and the names
    LEXICAL      Okapi BM25 over the tokenised concept documents
    EMBEDDING    cosine over the hashed character n-gram TF-IDF space
    CONTEXT      co-occurrence of the concepts in the context window of the
                 mention and in the same source item

DEFINITION is a seventh, optional channel over the definition vectors.  The
final candidate set is the reciprocal-rank fusion of the enabled channels,
so a concept that only one channel found still reaches the candidate list.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from ..schemas import Concept, ConceptKind, RegistrySnapshot
from .bm25 import BM25Index
from .embeddings import HashingEncoder, VectorIndex
from .text import (
    char_ngrams,
    containment_ratio,
    jaccard,
    normalise,
    specificity,
)
from .types import Candidate, MentionProposal, RecallChannel

#: how compatible two concept kinds are for *recall*
KIND_COMPATIBILITY: dict[tuple[ConceptKind, ConceptKind], float] = {}


def _register(a: str, b: str, value: float) -> None:
    for x in (a, b):
        for y in (a, b):
            KIND_COMPATIBILITY[(ConceptKind(x), ConceptKind(y))] = value


_register("entity_type", "object_type", 0.9)
_register("entity_type", "individual", 0.9)
_register("object_type", "individual", 0.9)
_register("role", "entity_type", 0.8)
_register("role", "individual", 0.8)
_register("action", "predicate", 0.9)
_register("action", "event", 0.9)
_register("predicate", "event", 0.9)
_register("action", "role", 0.6)
_register("attribute", "entity_type", 0.5)
_register("attribute", "object_type", 0.5)
_register("relation", "entity_type", 0.5)
_register("relation", "object_type", 0.5)


def kind_compatibility(a: ConceptKind, b: ConceptKind) -> float:
    """Compatibility of two kinds (1.0 for the same kind)."""
    if a is b:
        return 1.0
    return KIND_COMPATIBILITY.get((a, b), 0.5)


#: minimum character overlap for an alias to be a strong match
#: (the same idea as OntoGPT's min_grounding_text_overlap = 0.66)
ALIAS_OVERLAP_THRESHOLD = 0.66

#: a surface shorter than this is never a strong match on its own
MIN_STRONG_LENGTH = 3

#: the order in which the channels are reported when several of them found
#: the same concept (the strongest channel is reported first)
CHANNEL_PRIORITY: tuple[RecallChannel, ...] = (
    RecallChannel.EXACT_NAME,
    RecallChannel.ALIAS,
    RecallChannel.NGRAM,
    RecallChannel.LEXICAL,
    RecallChannel.EMBEDDING,
    RecallChannel.CONTEXT,
    RecallChannel.DEFINITION,
)


@dataclass
class RegistryIndex:
    """Typed indices over a registry snapshot.

    The index is rebuilt whenever the snapshot changes; it is *not* persisted
    (the SQLite store owns the durable state).
    """

    encoder: HashingEncoder
    concepts: dict[str, Concept] = field(default_factory=dict)
    name_index: dict[ConceptKind, dict[str, list[str]]] = field(default_factory=dict)
    alias_index: dict[ConceptKind, dict[str, list[str]]] = field(default_factory=dict)
    ngram_postings: dict[str, set[str]] = field(default_factory=dict)
    #: BM25 over the tokenised concept documents (the lexical channel)
    bm25: BM25Index = field(default_factory=BM25Index)
    #: concept id -> the concept ids that are co-mentioned with it
    cooccurrence: dict[str, dict[str, int]] = field(default_factory=dict)
    #: item id -> the concept ids mentioned in that item
    item_concepts: dict[str, set[str]] = field(default_factory=dict)
    #: normalised surface -> the concepts that carry it (name or alias)
    surface_map: dict[str, list[str]] = field(default_factory=dict)
    #: n-gram of a surface -> the concepts that contain it
    surface_grams: dict[str, set[str]] = field(default_factory=dict)
    vector_index: VectorIndex = field(init=False)
    definition_index: VectorIndex = field(init=False)
    surface_df: dict[str, int] = field(default_factory=dict)
    item_total: int = 0

    def __post_init__(self) -> None:
        self.vector_index = VectorIndex(self.encoder)
        self.definition_index = VectorIndex(self.encoder)

    # -- construction ----------------------------------------------------
    @classmethod
    def build(
        cls,
        snapshot: RegistrySnapshot,
        *,
        item_total: Optional[int] = None,
        encoder: Optional[HashingEncoder] = None,
    ) -> "RegistryIndex":
        """Build the index of a snapshot."""
        texts: list[str] = []
        for concept in snapshot.concepts:
            texts.append(concept.canonical_name)
            if concept.definition:
                texts.append(concept.definition)
            texts.extend(concept.aliases)
        if encoder is None:
            encoder = HashingEncoder().fit(texts)
        index = cls(encoder=encoder)
        for concept in snapshot.concepts:
            index.add(concept)
        # document frequency of the surfaces seen in the snapshot
        df: dict[str, int] = defaultdict(int)
        for mention in snapshot.mentions:
            df[normalise(mention.surface)] += 1
        index.surface_df = dict(df)
        index.item_total = item_total or max(1, len({m.item_id for m in snapshot.mentions}))
        index._build_cooccurrence(snapshot)
        return index

    def _build_cooccurrence(self, snapshot: RegistrySnapshot) -> None:
        """The item level co-occurrence graph of the concepts."""
        by_item: dict[str, set[str]] = defaultdict(set)
        for mention in snapshot.mentions:
            if mention.concept_id:
                by_item[mention.item_id].add(mention.concept_id)
        self.item_concepts = {k: set(v) for k, v in by_item.items()}
        graph: dict[str, dict[str, int]] = defaultdict(dict)
        for concepts in by_item.values():
            members = sorted(concepts)
            for i, left in enumerate(members):
                for right in members[i + 1 :]:
                    graph[left][right] = graph[left].get(right, 0) + 1
                    graph[right][left] = graph[right].get(left, 0) + 1
        self.cooccurrence = {k: dict(v) for k, v in graph.items()}

    def add(self, concept: Concept) -> None:
        """Add one concept to every index."""
        self.concepts[concept.id] = concept
        name_map = self.name_index.setdefault(concept.kind, {})
        name_map.setdefault(normalise(concept.canonical_name), []).append(concept.id)
        alias_map = self.alias_index.setdefault(concept.kind, {})
        for alias in concept.aliases:
            alias_map.setdefault(normalise(alias), []).append(concept.id)
        self.vector_index.add(concept.id, self._concept_text(concept))
        self.bm25.add(concept.id, self._concept_text(concept))
        if concept.definition:
            self.definition_index.add(concept.id, concept.definition)
        for name in (concept.canonical_name, *concept.aliases):
            for gram in char_ngrams(name, 2):
                self.ngram_postings.setdefault(gram, set()).add(concept.id)
            key = normalise(name)
            if key:
                bucket = self.surface_map.setdefault(key, [])
                if concept.id not in bucket:
                    bucket.append(concept.id)
                for size in (2, 3, 4):
                    for gram in char_ngrams(name, size):
                        self.surface_grams.setdefault(gram, set()).add(concept.id)

    def remove(self, concept_id: str) -> None:
        concept = self.concepts.pop(concept_id, None)
        if concept is None:
            return
        name_map = self.name_index.get(concept.kind, {})
        bucket = name_map.get(normalise(concept.canonical_name), [])
        if concept_id in bucket:
            bucket.remove(concept_id)
            if not bucket:
                name_map.pop(normalise(concept.canonical_name), None)
        alias_map = self.alias_index.get(concept.kind, {})
        for alias in concept.aliases:
            bucket = alias_map.get(normalise(alias), [])
            if concept_id in bucket:
                bucket.remove(concept_id)
                if not bucket:
                    alias_map.pop(normalise(alias), None)
        self.vector_index.remove(concept_id)
        self.definition_index.remove(concept_id)
        self.bm25.remove(concept_id)
        for name in (concept.canonical_name, *concept.aliases):
            for gram in char_ngrams(name, 2):
                bucket = self.ngram_postings.get(gram)
                if bucket is not None:
                    bucket.discard(concept_id)
                    if not bucket:
                        self.ngram_postings.pop(gram, None)
            key = normalise(name)
            bucket = self.surface_map.get(key)
            if bucket is not None and concept_id in bucket:
                bucket.remove(concept_id)
                if not bucket:
                    self.surface_map.pop(key, None)
            for size in (2, 3, 4):
                for gram in char_ngrams(name, size):
                    bucket = self.surface_grams.get(gram)
                    if bucket is not None:
                        bucket.discard(concept_id)
                        if not bucket:
                            self.surface_grams.pop(gram, None)

    @staticmethod
    def _concept_text(concept: Concept) -> str:
        parts = [concept.canonical_name, *concept.aliases]
        if concept.definition:
            parts.append(concept.definition)
        if concept.scope:
            parts.append(concept.scope)
        return " ".join(parts)

    # -- helpers ---------------------------------------------------------
    def is_frequent(self, surface: str) -> bool:
        """True when the surface occurs in many different items.

        Such a word must never become a strong match on its own.
        """
        norm = normalise(surface)
        if not norm or self.item_total <= 0:
            return False
        df = self.surface_df.get(norm, 0)
        return df >= max(3, int(0.05 * self.item_total))

    def is_strong_surface(self, surface: str) -> bool:
        """A surface may back a strong match only when it is specific."""
        norm = normalise(surface)
        if len(norm) < MIN_STRONG_LENGTH:
            return False
        if specificity(surface) < 0.5:
            return False
        if self.is_frequent(surface):
            return False
        return True

    def concept(self, concept_id: str) -> Optional[Concept]:
        return self.concepts.get(concept_id)

    def context_candidates(self, proposal: MentionProposal) -> list[tuple[str, float]]:
        """The CONTEXT channel: co-occurrence in the window and the item.

        Two sources are combined: the concepts whose surface occurs in the
        context window of the mention, and the concepts that are mentioned
        together with them in the same source item.
        """
        scores: dict[str, float] = defaultdict(float)
        own = normalise(proposal.surface)
        window = normalise(proposal.context)
        if window:
            touched: set[str] = set()
            for size in (2, 3, 4):
                for start in range(0, max(0, len(window) - size + 1)):
                    touched.update(self.surface_grams.get(window[start : start + size], ()))
            for concept_id in touched:
                concept = self.concepts.get(concept_id)
                if concept is None:
                    continue
                names = (concept.canonical_name, *concept.aliases)
                if any(normalise(n) == own for n in names):
                    # the mention itself is not a context candidate
                    continue
                if any(normalise(n) and normalise(n) in window for n in names):
                    scores[concept_id] += 1.0
        # the concepts that the same item mentions
        for concept_id in self.item_concepts.get(proposal.item_id, ()):
            concept = self.concepts.get(concept_id)
            if concept is None:
                continue
            if normalise(concept.canonical_name) == own:
                continue
            scores[concept_id] += 0.5
        # the concepts that co-occur with the ones of the same item
        for context_id in tuple(scores):
            for neighbour, count in self.cooccurrence.get(context_id, {}).items():
                candidate = self.concepts.get(neighbour)
                if candidate and normalise(candidate.canonical_name) != own:
                    scores[neighbour] += 0.25 * count
        out = [(cid, score) for cid, score in scores.items() if score > 0]
        out.sort(key=lambda pair: (-pair[1], pair[0]))
        return out


# --------------------------------------------------------------------------
# recall
# --------------------------------------------------------------------------


def _rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal rank fusion of several rankings."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for position, concept_id in enumerate(ranking):
            scores[concept_id] += 1.0 / (k + position + 1)
    return scores


def _dedupe(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def retrieve_candidates(
    proposal: MentionProposal,
    snapshot: RegistrySnapshot,
    *,
    index: Optional[RegistryIndex] = None,
    k: int = 20,
    channels: Optional[Iterable[RecallChannel]] = None,
    pool: int = 50,
    semantic_hits: Optional[Sequence[tuple[str, float]]] = None,
) -> list[Candidate]:
    """Retrieve candidate concepts for one mention proposal.

    The candidate set is the *merge* of every enabled channel, not the output
    of a single top-k.  With no channel restriction the six hybrid channels
    plus the definition channel run.
    """
    enabled = set(channels) if channels is not None else set(RecallChannel.hybrid()) | {
        RecallChannel.DEFINITION
    }
    index = index or RegistryIndex.build(snapshot)
    surface = proposal.surface
    norm_surface = normalise(surface)
    grams = char_ngrams(surface, 2)

    exact_hits: list[str] = []
    alias_hits: list[str] = []
    ngram_hits: list[str] = []
    lexical_hits: list[str] = []
    embedding_hits: list[str] = []
    #: 真实语义通道的命中 (Qwen3-Embedding-4B + 交叉编码重排)。
    #: 由调用方批量查询后注入, 避免每个提及单独往返一次远程服务。
    #: 注意: 局部名不能与参数同名, 否则参数会被覆盖, 语义命中永远进不了融合。
    semantic_channel_hits: list[str] = []
    context_hits: list[str] = []
    definition_hits: list[str] = []

    allowed_set = {
        cid
        for cid, concept in index.concepts.items()
        if kind_compatibility(proposal.kind, concept.kind) >= 0.5
    }

    # -- channel 1: exact name ------------------------------------------
    if RecallChannel.EXACT_NAME in enabled:
        for kind, mapping in index.name_index.items():
            bucket = mapping.get(norm_surface)
            if not bucket:
                continue
            if kind_compatibility(proposal.kind, kind) < 0.5:
                continue
            exact_hits.extend(bucket)

    # -- channel 2: alias -----------------------------------------------
    if RecallChannel.ALIAS in enabled:
        for kind, mapping in index.alias_index.items():
            if kind_compatibility(proposal.kind, kind) < 0.5:
                continue
            bucket = mapping.get(norm_surface)
            if bucket:
                alias_hits.extend(bucket)
        # a longer alias that covers the surface (containment guard)
        if len(norm_surface) >= MIN_STRONG_LENGTH:
            for kind, mapping in index.alias_index.items():
                if kind_compatibility(proposal.kind, kind) < 0.5:
                    continue
                for alias, ids in mapping.items():
                    ratio = containment_ratio(alias, surface)
                    if ratio >= ALIAS_OVERLAP_THRESHOLD:
                        alias_hits.extend(ids)

    # -- channel 3: character n-gram ------------------------------------
    if RecallChannel.NGRAM in enabled:
        touched: set[str] = set()
        for gram in grams:
            bucket = index.ngram_postings.get(gram)
            if bucket:
                touched.update(bucket)
        scored: list[tuple[str, float]] = []
        for concept_id in touched:
            concept = index.concepts.get(concept_id)
            if concept is None:
                continue
            factor = kind_compatibility(proposal.kind, concept.kind)
            if factor < 0.5:
                continue
            best = 0.0
            for name in (concept.canonical_name, *concept.aliases):
                score = jaccard(grams, char_ngrams(name, 2))
                if score > best:
                    best = score
            if best > 0.0:
                scored.append((concept_id, best * factor))
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        ngram_hits = [cid for cid, _ in scored[:pool]]

    # -- channel 4: BM25 lexical -----------------------------------------
    if RecallChannel.LEXICAL in enabled:
        query = surface
        if proposal.definition:
            query = surface + " " + proposal.definition
        lexical_hits = [
            cid
            for cid, _ in index.bm25.search(query, limit=pool, allowed=allowed_set)
        ]

    # -- channel 5: embedding -------------------------------------------
    if RecallChannel.EMBEDDING in enabled:
        query = surface
        if proposal.definition:
            query = surface + " " + proposal.definition
        embedding_hits = [
            cid
            for cid, _ in index.vector_index.search(
                query,
                limit=pool,
                allowed=allowed_set,
            )
        ]

    # -- channel 5b: real semantic embedding ----------------------------
    # 命中由调用方批量查询远程真实语义服务后注入 (Qwen3-Embedding-4B 稠密
    # 向量 + bge-reranker-v2-m3 交叉编码重排)。这里只做通道归一与融合。
    if RecallChannel.SEMANTIC in enabled and semantic_hits:
        semantic_channel_hits = [
            cid
            for cid, _score in semantic_hits
            if cid in allowed_set
        ]

    # -- channel 6: context co-occurrence -------------------------------
    if RecallChannel.CONTEXT in enabled:
        context_hits = [
            cid
            for cid, _ in index.context_candidates(proposal)[:pool]
        ]

    # -- channel 7: definition -------------------------------------------
    if RecallChannel.DEFINITION in enabled and proposal.definition:
        definition_hits = [
            cid
            for cid, _ in index.definition_index.search(
                proposal.definition, limit=pool, allowed=allowed_set
            )
        ]

    # -- merge ------------------------------------------------------------
    channel_rankings = [
        (RecallChannel.EXACT_NAME, _dedupe(exact_hits)),
        (RecallChannel.ALIAS, _dedupe(alias_hits)),
        (RecallChannel.NGRAM, _dedupe(ngram_hits)),
        (RecallChannel.LEXICAL, _dedupe(lexical_hits)),
        (RecallChannel.EMBEDDING, _dedupe(embedding_hits)),
        (RecallChannel.SEMANTIC, _dedupe(semantic_channel_hits)),
        (RecallChannel.CONTEXT, _dedupe(context_hits)),
        (RecallChannel.DEFINITION, _dedupe(definition_hits)),
    ]
    active = [(channel, hits) for channel, hits in channel_rankings if hits]
    fused = _rrf([hits for _channel, hits in active])
    if not fused:
        return []

    found_by: dict[str, list[RecallChannel]] = defaultdict(list)
    for channel, hits in active:
        for concept_id in hits:
            found_by[concept_id].append(channel)

    exact_set = set(exact_hits)
    alias_set = set(alias_hits)
    strong_surface = index.is_strong_surface(surface)
    out: list[Candidate] = []
    for concept_id, score in fused.items():
        concept = index.concepts.get(concept_id)
        if concept is None:
            continue
        factor = kind_compatibility(proposal.kind, concept.kind)
        value = score * factor
        channels = tuple(found_by.get(concept_id, ()))
        channel = channels[0] if channels else RecallChannel.NGRAM
        strong = False
        matched: Optional[str] = None
        if concept_id in exact_set:
            matched = concept.canonical_name
            # a generic word may match, but it is never a strong match
            strong = strong_surface and normalise(concept.canonical_name) == norm_surface
            if not strong:
                value *= 0.6
        elif concept_id in alias_set:
            matched = concept.canonical_name
            strong = strong_surface
            if not strong:
                value *= 0.6
        out.append(
            Candidate(
                concept_id=concept_id,
                score=round(value, 6),
                channel=channel,
                matched=matched,
                strong=strong,
                channels=channels,
            )
        )
    out.sort(key=lambda c: (-c.score, c.concept_id))
    ranked = out[:k]
    return [
        Candidate(
            concept_id=c.concept_id,
            score=c.score,
            channel=c.channel,
            rank=index + 1,
            matched=c.matched,
            strong=c.strong,
            channels=c.channels,
        )
        for index, c in enumerate(ranked)
    ]


def retrieve_candidates_batch(
    proposals: Iterable[MentionProposal],
    snapshot: RegistrySnapshot,
    *,
    index: Optional[RegistryIndex] = None,
    k: int = 20,
    channels: Optional[Iterable[RecallChannel]] = None,
) -> tuple[dict[str, list[Candidate]], RegistryIndex]:
    """Retrieve candidates for many proposals, reusing one index."""
    index = index or RegistryIndex.build(snapshot)
    out: dict[str, list[Candidate]] = {}
    for proposal in proposals:
        out[proposal.id] = retrieve_candidates(
            proposal, snapshot, index=index, k=k, channels=channels
        )
    return out, index
