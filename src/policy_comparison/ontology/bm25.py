"""Okapi BM25 over the tokenised concept documents (Issue #2 / M1).

Doc/01 requires a *lexical* recall channel that is not a string equality
test.  This module implements textbook Okapi BM25 with the usual
parameters (k1 = 1.5, b = 0.75):

    score(q, d) = sum over t in q of IDF(t) * f(t, d) * (k1 + 1)
                  / (f(t, d) + k1 * (1 - b + b * len(d) / avgdl))

    IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

The index is inverted, so only the documents that share at least one query
term are scored.  Tokenisation is the deterministic CJK-bigram + ASCII-word
tokeniser of ``text.tokens``; the same token space is used for the documents
and for the queries, so the IDF weights are consistent.

The index is *typed*: the caller may restrict the scoring to the concepts
whose kind is compatible with the mention proposal (Doc/01: 分类型索引).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Optional, Sequence

from .text import tokens

K1 = 1.5
B = 0.75


class BM25Index:
    """An inverted BM25 index over the concept documents."""

    def __init__(self, *, k1: float = K1, b: float = B) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self._postings: dict[str, dict[str, int]] = defaultdict(dict)
        self._lengths: dict[str, int] = {}
        self._total_length = 0

    # -- construction ----------------------------------------------------
    def add(self, doc_id: str, text: str) -> None:
        """Index one document (the text is tokenised once)."""
        self.remove(doc_id)
        terms = tokens(text)
        counts: dict[str, int] = defaultdict(int)
        for term in terms:
            counts[term] += 1
        for term, freq in counts.items():
            self._postings[term][doc_id] = freq
        self._lengths[doc_id] = len(terms)
        self._total_length += len(terms)

    def remove(self, doc_id: str) -> None:
        if doc_id not in self._lengths:
            return
        for term in list(self._postings):
            bucket = self._postings[term]
            if doc_id in bucket:
                del bucket[doc_id]
                if not bucket:
                    del self._postings[term]
        self._total_length -= self._lengths.pop(doc_id)

    # -- properties ------------------------------------------------------
    def __len__(self) -> int:
        return len(self._lengths)

    @property
    def document_frequency(self) -> dict[str, int]:
        return {term: len(bucket) for term, bucket in self._postings.items()}

    @property
    def average_length(self) -> float:
        if not self._lengths:
            return 0.0
        return self._total_length / len(self._lengths)

    # -- scoring ---------------------------------------------------------
    def _idf(self, term: str) -> float:
        n = len(self._lengths)
        df = len(self._postings.get(term, {}))
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def score_document(self, query_terms: Sequence[str], doc_id: str) -> float:
        """The BM25 score of one document for a tokenised query."""
        length = self._lengths.get(doc_id)
        if length is None:
            return 0.0
        avgdl = self.average_length or 1.0
        total = 0.0
        for term in set(query_terms):
            freq = self._postings.get(term, {}).get(doc_id)
            if not freq:
                continue
            idf = self._idf(term)
            denominator = freq + self.k1 * (1.0 - self.b + self.b * length / avgdl)
            total += idf * (freq * (self.k1 + 1.0)) / denominator
        return total

    def search(
        self,
        query: str,
        limit: int = 20,
        min_score: float = 0.0,
        allowed: Optional[Iterable[str]] = None,
    ) -> list[tuple[str, float]]:
        """Top-k documents for a free-form query."""
        query_terms = tokens(query)
        if not query_terms:
            return []
        allow_set = set(allowed) if allowed is not None else None
        touched: set[str] = set()
        for term in set(query_terms):
            bucket = self._postings.get(term)
            if not bucket:
                continue
            if allow_set is None:
                touched.update(bucket)
            else:
                touched.update(doc for doc in bucket if doc in allow_set)
        scored: list[tuple[str, float]] = []
        for doc_id in touched:
            score = self.score_document(query_terms, doc_id)
            if score > min_score:
                scored.append((doc_id, score))
        # deterministic order: score desc, then id asc
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:limit]


__all__ = ["BM25Index", "B", "K1"]
