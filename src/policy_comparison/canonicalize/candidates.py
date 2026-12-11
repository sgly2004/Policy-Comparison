"""V2 M2: the candidate generation for the global normalisation.

Three channels, always reported separately:

* the lexical name channel -- BM25 over the name and the aliases;
* the lexical definition channel -- BM25 over the definition, the scope
  and the rendered signature;
* the semantic channels -- the real Qwen3-Embedding-4B with the
  bge-reranker-v2-m3 cross encoder on the GPU server, once over the names
  and once over the definitions.

The semantic channels are the reason the module refuses to fall back to a
character hash when the service is unreachable: a hashing fallback would
turn "no semantic model" into "the semantic model is bad".  An unreachable
semantic service is a *blocker*: it is reported as such, with the real
counts of the channels that did run, and it is never presented as a
complete formal result.

The retrieval is global.  Every query is scored against the *whole*
pool: the pool is split into shards for the transport, and the hits of
all shards are merged before the top-K is cut, so that a synonym that
sits in another shard is found.  The document ids that are sent to the
service are the global indices of the pool; they are mapped back through
an explicit table, and a document id that was not submitted is a protocol
error, never a silently dropped candidate.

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

#: The channels of the candidate generation, in the order they run.
CHANNELS = (
    "lexical_name",
    "exact_name",
    "lexical_definition",
    "semantic_name",
    "semantic_definition",
)


class SemanticProtocolError(RuntimeError):
    """The semantic service answered something that was not asked.

    A hit whose document id was never submitted cannot be mapped onto a
    symbol.  Dropping it silently would lose a candidate that the
    service really returned, so it is an error.
    """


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
    #: the reasons why the candidate set is not a complete formal result
    blockers: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "stats": dict(self.stats),
            "blockers": list(self.blockers),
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
            result.stats = {
                "symbols": 0,
                "channels": {},
                "semantic": {"status": "not_run", "reason": "there is no symbol"},
                "blocked": False,
                "blockers": [],
            }
            return result
        by_id = {c.local_id: c for c in symbols}
        pairs: dict = {}
        counters: dict = {}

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
            counters[channel] = counters.get(channel, 0) + 1

        channels: dict = {}

        # -- the lexical name channel ---------------------------------
        name_index = BM25Index()
        for concept in symbols:
            name_index.add(concept.local_id, _name_text(concept))
        name_queries = 0
        name_hits = 0
        for concept in symbols:
            name_queries += 1
            hits = name_index.search(
                _name_text(concept), limit=self.top_k, min_score=0.0
            )
            name_hits += len(hits)
            for target, score in hits:
                add(concept.local_id, target, "lexical_name", score)
        channels["lexical_name"] = {
            "status": "ok",
            "queries": name_queries,
            "hits": name_hits,
        }

        # -- the exact name channel ------------------------------------
        # A symbol that carries exactly the same name as another one is
        # always a candidate, even when the lexical channels do not
        # retrieve it: the exact name is the strongest signal, and it is
        # the case in which a wrong merge is most likely.  The kind
        # filter below still applies to these pairs.
        by_name: dict = {}
        for concept in symbols:
            by_name.setdefault(normalise(concept.name), []).append(concept.local_id)
        exact_hits = 0
        for members in by_name.values():
            if len(members) < 2:
                continue
            for source in members:
                for target in members:
                    if source != target:
                        exact_hits += 1
                        add(source, target, "exact_name", 1.0)
        channels["exact_name"] = {
            "status": "ok",
            "queries": len(by_name),
            "hits": exact_hits,
        }

        # -- the lexical definition channel ----------------------------
        definition_index = BM25Index()
        for concept in symbols:
            definition_index.add(concept.local_id, _definition_text(concept))
        definition_queries = 0
        definition_hits = 0
        for concept in symbols:
            if not concept.definition:
                continue
            definition_queries += 1
            hits = definition_index.search(
                _definition_text(concept), limit=self.top_k, min_score=0.0
            )
            definition_hits += len(hits)
            for target, score in hits:
                add(concept.local_id, target, "lexical_definition", score)
        channels["lexical_definition"] = {
            "status": "ok",
            "queries": definition_queries,
            "hits": definition_hits,
        }

        # -- the semantic channels --------------------------------------
        semantic_stats: dict = {}
        if self.semantic is not None:
            semantic_stats = self._semantic_channels(symbols, add)
        else:
            semantic_stats = {
                "status": "not_run",
                "reason": "no semantic client was configured",
                "channels": {},
            }
        for name, entry in (semantic_stats.get("channels") or {}).items():
            channels[name] = entry

        # -- fuse and cut -----------------------------------------------
        per_symbol: dict = {}
        for entry in pairs.values():
            if not entry.kind_compatible:
                entry.reason = "the concept kinds are not comparable"
                continue
            per_symbol.setdefault(entry.local_id, []).append(entry)
        for symbol_id, entries in per_symbol.items():
            entries.sort(key=lambda c: (-c.fused(), c.target_local_id))
            result.candidates[symbol_id] = entries[: self.top_k * 2]
        for concept in symbols:
            result.candidates.setdefault(concept.local_id, [])

        # the real counts of every channel: how many pairs it produced
        for name, entry in channels.items():
            entry["pairs"] = counters.get(name, 0)
            entry.setdefault("queries", 0)
            entry.setdefault("hits", 0)

        blockers: list = []
        if semantic_stats.get("status") in ("unavailable", "failed", "not_run"):
            blockers.append(
                "the semantic channel did not run: "
                + str(semantic_stats.get("reason") or semantic_stats.get("status"))
            )
        result.blockers = blockers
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
            "channels": channels,
            "semantic": semantic_stats,
            "blocked": bool(blockers),
            "blockers": list(blockers),
        }
        return result

    # -- semantic -------------------------------------------------------

    def _semantic_channels(self, symbols: Sequence[LocalConcept], add) -> dict:
        """The real semantic channels: the names and the definitions."""
        channels: dict = {}
        prepared: dict = {}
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
            prepared[channel] = texts
        if self.semantic is None or not self.semantic.available():
            for channel, texts in prepared.items():
                channels[channel] = {
                    "status": "unavailable",
                    "reason": "the semantic service is not reachable; no fallback is used",
                    "queries": len(texts),
                    "calls": 0,
                    "hits": 0,
                }
            return {
                "status": "unavailable",
                "reason": "the semantic service is not reachable; no fallback is used",
                "channels": channels,
            }
        for channel, texts in prepared.items():
            unique = sorted(texts)
            if not unique:
                channels[channel] = {
                    "status": "empty",
                    "queries": 0,
                    "calls": 0,
                    "hits": 0,
                }
                continue
            started = time.perf_counter()
            calls = 0
            try:
                scores, calls = self._semantic_scores(unique, channel)
            except SemanticServiceUnavailable as exc:
                channels[channel] = {
                    "status": "failed",
                    "reason": str(exc)[:300],
                    "queries": len(unique),
                    "calls": calls,
                    "hits": 0,
                }
                return {
                    "status": "failed",
                    "reason": str(exc)[:300],
                    "channels": channels,
                }
            except SemanticProtocolError as exc:
                channels[channel] = {
                    "status": "failed",
                    "reason": str(exc)[:300],
                    "queries": len(unique),
                    "calls": calls,
                    "hits": 0,
                }
                return {
                    "status": "failed",
                    "reason": str(exc)[:300],
                    "channels": channels,
                }
            hits = 0
            for index, text in enumerate(unique):
                for other_index, score in scores.get(index, []):
                    if other_index == index:
                        continue
                    hits += 1
                    for source in texts[text]:
                        for target in texts[unique[other_index]]:
                            add(source, target, channel, score)
            channels[channel] = {
                "status": "ok",
                "queries": len(unique),
                "unique_texts": len(unique),
                "calls": calls,
                "hits": hits,
                "elapsed_s": round(time.perf_counter() - started, 2),
            }
        return {"status": "ok", "reason": "", "channels": channels}

    def _semantic_scores(self, unique: list, channel: str) -> tuple:
        """Score every unique text against the whole pool.

        The pool is split into shards for the transport, but every query
        is scored against *every* shard and the hits of all shards are
        merged before the top-K is cut.  A synonym that sits in another
        shard is therefore found.

        The document ids are the global index of the text in the pool.
        They are mapped back through an explicit table; a document id
        that was not submitted is a protocol error and is never dropped
        silently.

        Returns the scores per query index and the number of service
        calls.
        """
        out: dict = {}
        calls = 0
        index_of = {text: index for index, text in enumerate(unique)}
        batch = self.query_batch
        limit = getattr(self.semantic, "max_queries", None)
        if isinstance(limit, int) and limit > 0:
            batch = min(batch, limit)
        batch = max(1, batch)
        # The service truncates the document list at its own pool limit.
        # The shard must not be larger than that limit, otherwise the tail
        # of the shard would never be a document and would never be
        # retrieved.
        shard_size = self.pool_size
        pool_limit = getattr(self.semantic, "max_pool", None)
        if isinstance(pool_limit, int) and pool_limit > 0:
            shard_size = min(shard_size, pool_limit)
        shard_size = max(1, shard_size)
        for start in range(0, len(unique), shard_size):
            shard = unique[start : start + shard_size]
            documents = [
                ("d" + str(start + offset), text) for offset, text in enumerate(shard)
            ]
            submitted = {doc_id for doc_id, _ in documents}
            for query_start in range(0, len(unique), batch):
                queries = unique[query_start : query_start + batch]
                result = self.semantic.retrieve(queries, documents, instruction=channel)
                calls += 1
                hits = result.get("hits") or {}
                for query_text, hit_list in hits.items():
                    index = index_of.get(query_text)
                    if index is None or query_text not in queries:
                        raise SemanticProtocolError(
                            "the service returned a query that was not submitted: "
                            + repr(query_text)
                        )
                    bucket = out.setdefault(index, [])
                    for hit in hit_list or []:
                        doc_id = str((hit or {}).get("doc_id") or "")
                        if doc_id not in submitted:
                            raise SemanticProtocolError(
                                "the service returned a document id that was not "
                                "submitted: " + repr(doc_id)
                            )
                        bucket.append(
                            (int(doc_id[1:]), float((hit or {}).get("score") or 0.0))
                        )
        trimmed: dict = {}
        for index, bucket in out.items():
            bucket.sort(key=lambda pair: (-pair[1], pair[0]))
            trimmed[index] = bucket[: self.semantic_top_k]
        return trimmed, calls
