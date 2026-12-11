"""Deterministic local text encoder and vector index for the ontology module.

Doc/01 asks for an *embedding* recall channel.  This module provides the
**lexical baseline** for that channel: a deterministic hashed character n-gram
TF-IDF encoder.  It produces a dense vector space in which cosine similarity
drives retrieval, is reproducible on any machine, and needs no key and no
network.

It is **not** a semantic embedding: the vectors are lexical hashes, so two
texts with the same characters but different meanings stay close, and two
paraphrases with different characters stay far apart.  The real semantic
channel (Qwen3-Embedding-4B + a cross-encoder reranker) lives in
`ontology/semantic_service.py` and is registered as `RecallChannel.SEMANTIC`;
R1-01 requires the two to be reported separately and never mixed.

The encoder is fitted on the corpus (for IDF), then vectors are stored in a
sparse inverted index so that candidate retrieval stays sub-linear in the
number of registry concepts.
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Iterable, Optional, Sequence

from .text import char_ngrams, normalise, tokens

DEFAULT_DIM = 512
DEFAULT_NGRAMS = (1, 2, 3)


class HashingEncoder:
    """Hashed character n-gram TF-IDF encoder (signed hashing)."""

    def __init__(self, dim: int = DEFAULT_DIM, ngrams: Sequence[int] = DEFAULT_NGRAMS) -> None:
        self.dim = int(dim)
        self.ngrams = tuple(ngrams)
        self._df: dict[int, int] = defaultdict(int)
        self._doc_count = 0
        self._fitted = False

    # -- hashing ---------------------------------------------------------
    @staticmethod
    def _hash(gram: str) -> tuple[int, int]:
        digest = hashlib.sha256(gram.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big")
        sign = 1.0 if digest[4] & 1 else -1.0
        return idx, sign

    def _grams(self, text: str) -> list[str]:
        out: list[str] = []
        for n in self.ngrams:
            out.extend(char_ngrams(text, n))
        out.extend(tokens(text))
        return [g for g in out if g]

    # -- fitting ---------------------------------------------------------
    def fit(self, texts: Iterable[str]) -> "HashingEncoder":
        """Compute the document frequency of every hashed feature."""
        self._df = defaultdict(int)
        self._doc_count = 0
        for text in texts:
            self._doc_count += 1
            seen = {self._hash(g)[0] for g in self._grams(text)}
            for idx in seen:
                self._df[idx] += 1
        self._fitted = True
        return self

    def _idf(self, idx: int) -> float:
        n = max(self._doc_count, 1)
        df = self._df.get(idx, 0)
        return math.log((n + 1.0) / (df + 1.0)) + 1.0

    # -- encoding --------------------------------------------------------
    def encode(self, text: str) -> dict[int, float]:
        """Encode one text into a sparse, L2-normalised vector."""
        grams = self._grams(text)
        if not grams:
            return {}
        tf: dict[int, float] = defaultdict(float)
        signs: dict[int, float] = {}
        for gram in grams:
            idx, sign = self._hash(gram)
            tf[idx] += 1.0
            signs[idx] = sign
        vec: dict[int, float] = {}
        for idx, count in tf.items():
            weight = (1.0 + math.log(count)) * self._idf(idx) * signs[idx]
            if weight:
                vec[idx] = vec.get(idx, 0.0) + weight
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm <= 0.0:
            return {}
        return {k: v / norm for k, v in vec.items()}

    @property
    def fitted(self) -> bool:
        return self._fitted


def cosine(a: dict[int, float], b: dict[int, float]) -> float:
    """Cosine similarity of two sparse vectors."""
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(weight * b.get(idx, 0.0) for idx, weight in a.items())


class VectorIndex:
    """Sparse inverted index over encoded concepts."""

    def __init__(self, encoder: HashingEncoder) -> None:
        self.encoder = encoder
        self._vectors: dict[str, dict[int, float]] = {}
        self._postings: dict[int, set[str]] = defaultdict(set)

    def __len__(self) -> int:
        return len(self._vectors)

    @property
    def ids(self) -> list[str]:
        return sorted(self._vectors)

    def add(self, concept_id: str, text: str) -> None:
        if concept_id in self._vectors:
            self.remove(concept_id)
        vector = self.encoder.encode(text)
        self._vectors[concept_id] = vector
        for idx in vector:
            self._postings[idx].add(concept_id)

    def remove(self, concept_id: str) -> None:
        vector = self._vectors.pop(concept_id, None)
        if vector is None:
            return
        for idx in vector:
            bucket = self._postings.get(idx)
            if bucket is not None:
                bucket.discard(concept_id)
                if not bucket:
                    self._postings.pop(idx, None)

    def get(self, concept_id: str) -> dict[int, float]:
        return self._vectors.get(concept_id, {})

    def search(
        self,
        query: str,
        limit: int = 20,
        min_score: float = 0.0,
        allowed: Optional[Iterable[str]] = None,
    ) -> list[tuple[str, float]]:
        """Top-k candidates by cosine similarity.

        Only concepts that share at least one hashed feature with the query are
        scored, which keeps the search sub-linear in the registry size.
        """
        vector = self.encoder.encode(query)
        if not vector:
            return []
        allow_set = set(allowed) if allowed is not None else None
        touched: set[str] = set()
        for idx in vector:
            bucket = self._postings.get(idx)
            if not bucket:
                continue
            if allow_set is None:
                touched.update(bucket)
            else:
                touched.update(c for c in bucket if c in allow_set)
        scored: list[tuple[str, float]] = []
        for concept_id in touched:
            score = cosine(vector, self._vectors[concept_id])
            if score > min_score:
                scored.append((concept_id, score))
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:limit]


def build_encoder(texts: Iterable[str], dim: int = DEFAULT_DIM) -> HashingEncoder:
    """Convenience helper: fit an encoder on a corpus."""
    return HashingEncoder(dim=dim).fit(texts)


def normalised_key(text: str) -> str:
    """Normalised key used to detect exact surface collisions."""
    return normalise(text)
