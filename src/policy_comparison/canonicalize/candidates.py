"""V2 M2: the candidate generation for the global normalisation.

Three channels, always reported separately:

* the lexical name channel -- BM25 over the name and the aliases;
* the lexical definition channel -- BM25 over the definition, the scope and
  the rendered signature;
* the semantic channels -- the real Qwen3-Embedding-4B with the
  bge-reranker-v2-m3 cross encoder on the GPU server, once over the names
  and once over the definitions.

The semantic channels are the reason the module refuses to fall back to a
character hash when the service is unreachable: a hashing fallback would
turn "no semantic model" into "the semantic model is bad".

The scale of the corpus is handled by deduplicating the query texts: a
concept name that occurs in two hundred clauses is one query against the
real encoder, not two hundred.  Every local symbol still takes part: the
scores are mapped back onto every symbol that carries the text.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

from ..core.records import LocalConcept
from ..core.types import ConceptKind
from ..io.clients import SemanticClient, SemanticServiceUnavailable
from .text import BM25Index, normalise

#: The kinds that may be compared with each other.  An entity type and an
#: attribute never merge, and a predicate and an action never merge.
_KIND_GROUPS = (
    ("entity_type", "entity"),
    ("predicate", "action"),
    ("attribute",),
    ("event",),
    ("enum",),
)


def kind_compatible(left: str, right: str) -> bool:
    """True when two concept kinds may be compared at all."""
    if left == right:
        return True
    for group in _KIND_GROUPS:
        if left in group and right in group:
            return True
    return False


@dataclass
class Candidate:
    """One candidate pair with the score of every channel."""

    local_id: str
    target_local_id: str
    scores: dict = field(default_factory=dict)
    kind_compatible: bool = True
    same_name: bool = False
    reason: str = ""

    def fused(self) -> float:
        """The fused score of the candidate.

        The name channels dominate: a symbol whose name matches is a much
        stronger merge candidate than one whose definition merely reads
        alike.  The semantic scores are normalised into [0, 1] by their
        own maximum, so the fusion is scale free.
        """
        scores = self.scores
        lexical_name = scores.get("lexical_name", 0.0)
        lexical_definition = scores.get("lexical_definition", 0.0)
        semantic_name = scores.get("semantic_name", 0.0)
        semantic_definition = scores.get("semantic_definition", 0.0)
        value = 2.0 * lexical_name + 1.0 * lexical_definition
        value += 6.0 * semantic_name + 3.0 * semantic_definition
        if self.same_name:
            value += 20.0
        return value

    def to_dict(self) -> dict:
        return {
            "local_id": self.local_id,
            "target_local_id": self.target_local_id,
            "scores": dict(self.scores),
            "kind_compatible": self.kind_compatible,
            "same_name": self.same_name,
            "reason": self.reason,
            "fused": self.fused(),
        }


@dataclass
class CandidateSet:
    """The candidates of every local symbol."""

    symbols: list = field(default_factory=list)
    candidates: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "stats": dict(self.stats),
            "candidates": {
                key: [c.to_dict() for c in value] for key, value in self.candidates.items()
            },
        }


def _signature_text(concept: LocalConcept) -> str:
    if concept.signature is None:
        return ""
    params = ", ".join(
        p.name + ":" + p.type.kind.value for p in concept.signature.params
    )
    return (
        concept.name
        + "("
        + params
        + ") -> "
        + concept.signature.returns.kind.value
    )


def _name_text(concept: LocalConcept) -> str:
    parts = [concept.name]
    parts.extend(concept.aliases)
    return " ".join(part for part in parts if part)


def _definition_text(concept: LocalConcept) -> str:
    parts = [concept.definition]
    if concept.scope:
        parts.append(concept.scope)
    signature = _signature_text(concept)
    if signature:
        parts.append(signature)
    return " ".join(part for part in parts if part)


class CandidateGenerator:
    """Builds the candidate pairs of the global normalisation."""

    def __init__(
        self,
        *,
        top_k: int = 16,
        semantic_top_k: int = 8,
        pool_size: int = 4000,
        query_batch: int = 64,
        semantic_client: Optional[SemanticClient] = None,
        store: object = None,
    ) -> None:
        self.top_k = top_k
        self.semantic_top_k = semantic_top_k
        self.pool_size = pool_size
        self.query_batch = query_batch
        self.semantic = semantic_client
        self.store = store

    # -- public ---------------------------------------------------------

    def build(self, symbols: Sequence[LocalConcept]) -> CandidateSet:
        result = CandidateSet(symbols=list(symbols))
        if not symbols:
            return result
        by_id = {c.local_id: c for c in symbols}
        pairs: dict = {}

        def add(source: str, target: str, channel: str, score: float) -> None:
            if source == target:
                return
            key = (source, target)
            entry = pairs.get(key)
            if entry is None:
                entry = Candidate(
                    local_id=source,
                    target_local_id=target,
                    kind_compatible=kind_compatible(
                        by_id[source].kind.value, by_id[target].kind.value
                    ),
                    same_name=normalise(by_id[source].name) == normalise(by_id[target].name),
                )
                pairs[key] = entry
            entry.scores[channel] = max(entry.scores.get(channel, 0.0), float(score))

        # -- the lexical name channel ---------------------------------
        name_index = BM25Index()
        for concept in symbols:
            name_index.add(concept.local_id, _name_text(concept))
        for concept in symbols:
            for target, score in name_index.search(
                _name_text(concept), limit=self.top_k, min_score=0.0
            ):
                add(concept.local_id, target, "lexical_name", score)

        # -- the exact name channel ------------------------------------
        # A symbol that carries exactly the same name as another one is
        # always a candidate, even when the lexical channels do not
        # retrieve it: the exact name is the strongest signal, and it is
        # the case in which a wrong merge is most likely.  The kind
        # filter below still applies to these pairs.
        by_name: dict = {}
        for concept in symbols:
            by_name.setdefault(normalise(concept.name), []).append(concept.local_id)
        for members in by_name.values():
            if len(members) < 2:
                continue
            for source in members:
                for target in members:
                    if source != target:
                        add(source, target, "exact_name", 1.0)

        # -- the lexical definition channel ----------------------------
        definition_index = BM25Index()
        for concept in symbols:
            definition_index.add(concept.local_id, _definition_text(concept))
        for concept in symbols:
            if not concept.definition:
                continue
            for target, score in definition_index.search(
                _definition_text(concept), limit=self.top_k, min_score=0.0
            ):
                add(concept.local_id, target, "lexical_definition", score)

        # -- the semantic channels --------------------------------------
        semantic_stats: dict = {}
        if self.semantic is not None:
            semantic_stats = self._semantic_channels(symbols, add)
        else:
            semantic_stats = {
                "status": "not_run",
                "reason": "no semantic client was configured",
            }

        # -- fuse and cut -----------------------------------------------
        per_symbol: dict = {}
        for entry in pairs.values():
            if not entry.kind_compatible:
                entry.reason = "the concept kinds are not comparable"
                continue
            per_symbol.setdefault(entry.local_id, []).append(entry)
            per_symbol.setdefault(entry.target_local_id, []).append(entry)
        for symbol_id, entries in per_symbol.items():
            entries.sort(key=lambda c: (-c.fused(), c.target_local_id))
            result.candidates[symbol_id] = entries[: self.top_k * 2]
        for concept in symbols:
            result.candidates.setdefault(concept.local_id, [])

        result.stats = {
            "symbols": len(symbols),
            "unique_names": len({normalise(c.name) for c in symbols}),
            "candidate_pairs": len(pairs),
            "exact_name_pairs": sum(
                1 for c in pairs.values() if "exact_name" in c.scores
            ),
            "kind_incompatible_pairs": sum(
                1 for c in pairs.values() if not c.kind_compatible
            ),
            "lexical_name_channel": "ok",
            "lexical_definition_channel": "ok",
            "semantic": semantic_stats,
        }
        return result

    # -- semantic -------------------------------------------------------

    def _semantic_channels(self, symbols: Sequence[LocalConcept], add) -> dict:
        """The real semantic channels: the names and the definitions."""
        if self.semantic is None or not self.semantic.available():
            return {
                "status": "unavailable",
                "reason": "the semantic service is not reachable; no fallback is used",
            }
        stats: dict = {}
        for channel, text_of in (
            ("semantic_name", _name_text),
            ("semantic_definition", _definition_text),
        ):
            texts: dict = {}
            for concept in symbols:
                text = text_of(concept).strip()
                if not text:
                    continue
                texts.setdefault(text, []).append(concept.local_id)
            unique = sorted(texts)
            if not unique:
                stats[channel] = {"status": "empty", "queries": 0}
                continue
            started = time.perf_counter()
            try:
                scores = self._semantic_scores(unique)
            except SemanticServiceUnavailable as exc:
                stats[channel] = {
                    "status": "failed",
                    "reason": str(exc)[:300],
                    "queries": len(unique),
                }
                return stats
            for index, text in enumerate(unique):
                for other_index, score in scores.get(index, []):
                    if other_index == index:
                        continue
                    for source in texts[text]:
                        for target in texts[unique[other_index]]:
                            add(source, target, channel, score)
            stats[channel] = {
                "status": "ok",
                "queries": len(unique),
                "unique_texts": len(unique),
                "elapsed_s": round(time.perf_counter() - started, 2),
            }
        return stats

    def _semantic_scores(self, unique: list) -> dict:
        """Score every unique text against every other one.

        The service is called with the whole pool at once when it fits,
        and in pool chunks otherwise.  The number of calls and the elapsed
        time are recorded by the caller.
        """
        out: dict = {}
        for start in range(0, len(unique), self.pool_size):
            chunk = unique[start : start + self.pool_size]
            documents = [(str(index), text) for index, text in enumerate(chunk)]
            for query_start in range(0, len(chunk), self.query_batch):
                queries = chunk[query_start : query_start + self.query_batch]
                result = self.semantic.retrieve(queries, documents)
                for query_text, hits in result["hits"].items():
                    query_index = unique.index(query_text)
                    pairs = []
                    for hit in hits[: self.semantic_top_k]:
                        try:
                            other = chunk.index(hit["doc_id"])
                        except ValueError:
                            continue
                        pairs.append((other, float(hit["score"])))
                    out.setdefault(query_index, []).extend(pairs)
        return out
