"""V2 text utilities and the lexical retrieval channel.

The tokeniser and the BM25 index are migrated from the V1 ontology module
(Archive/v1/src/policy_comparison/ontology/text.py and bm25.py, baseline
commit 2030a922b20db3970686a6a176162a719386a08e).  They are deterministic
and dependency free: CJK character bigrams plus ASCII words, with no
third party segmenter, because the project has none available offline.

This is the *lexical* channel of M2.  It is not the semantic channel: a
character n-gram is not an embedding, and the two are always reported
separately.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from typing import Iterable, Optional, Sequence

CJK = "\u4e00-\u9fff\u3400-\u4dbf"

_PUNCT_RE = re.compile(
    "[\s\u3000!-/:-@\\[-\x60{-~\u2000-\u206f\u3001-\u303f\uff00-\uffef]+"
)
_CJK_RE = re.compile("[" + CJK + "]")
_ASCII_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*|\d+(?:\.\d+)?")

K1 = 1.5
B = 0.75


def to_halfwidth(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if code == 0x3000:
            out.append(" ")
        elif 0xFF01 <= code <= 0xFF5E:
            out.append(chr(code - 0xFEE0))
        else:
            out.append(ch)
    return "".join(out)


def normalise(text: str) -> str:
    """Whitespace- and punctuation-insensitive form used for matching."""
    if not text:
        return ""
    text = to_halfwidth(text)
    text = unicodedata.normalize("NFKC", text)
    text = _PUNCT_RE.sub("", text)
    return text.strip().lower()


def tokens(text: str) -> list:
    """The token space of the lexical channel.

    CJK runs become character bigrams, ASCII runs become words.  The same
    space is used for documents and queries, so the IDF weights stay
    consistent.
    """
    if not text:
        return []
    norm = normalise(text)
    out: list = []
    for match in _ASCII_WORD_RE.finditer(norm):
        out.append(match.group(0))
    run: list = []
    for ch in norm:
        if _CJK_RE.match(ch):
            run.append(ch)
            continue
        if run:
            out.extend(_bigrams(run))
            run = []
    if run:
        out.extend(_bigrams(run))
    return out


def _bigrams(run: list) -> list:
    if len(run) == 1:
        return [run[0]]
    return [run[i] + run[i + 1] for i in range(len(run) - 1)]


def char_ngrams(text: str, n: int = 2) -> set:
    norm = normalise(text)
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    if not inter:
        return 0.0
    return inter / len(sa | sb)


class BM25Index:
    """An inverted Okapi BM25 index over the symbol documents."""

    def __init__(self, *, k1: float = K1, b: float = B) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self._postings: dict = defaultdict(dict)
        self._lengths: dict = {}
        self._total_length = 0

    def add(self, doc_id: str, text: str) -> None:
        terms = tokens(text)
        counts: dict = defaultdict(int)
        for term in terms:
            counts[term] += 1
        for term, freq in counts.items():
            self._postings[term][doc_id] = freq
        self._lengths[doc_id] = len(terms)
        self._total_length += len(terms)

    def to_dict(self) -> dict:
        return {"postings": dict(self._postings), "lengths": self._lengths,
                "total_length": self._total_length}

    @classmethod
    def from_dict(cls, data: dict) -> "BM25Index":
        index = cls()
        index._postings.update(data["postings"])
        index._lengths.update(data["lengths"])
        index._total_length = data["total_length"]
        return index

    def __len__(self) -> int:
        return len(self._lengths)

    @property
    def average_length(self) -> float:
        if not self._lengths:
            return 0.0
        return self._total_length / len(self._lengths)

    def _idf(self, term: str) -> float:
        n = len(self._lengths)
        df = len(self._postings.get(term, {}))
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def score_document(self, query_terms: Sequence[str], doc_id: str) -> float:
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
    ) -> list:
        """Top-k documents for a free-form query."""
        query_terms = tokens(query)
        if not query_terms:
            return []
        allow_set = allowed if isinstance(allowed, (set, frozenset)) else (
            set(allowed) if allowed is not None else None
        )
        avgdl = self.average_length or 1.0
        scores: dict = defaultdict(float)
        for term in set(query_terms):
            bucket = self._postings.get(term)
            if not bucket:
                continue
            idf = self._idf(term)
            for doc_id, freq in bucket.items():
                if allow_set is not None and doc_id not in allow_set:
                    continue
                denominator = freq + self.k1 * (
                    1.0 - self.b + self.b * self._lengths[doc_id] / avgdl
                )
                scores[doc_id] += idf * (freq * (self.k1 + 1.0)) / denominator
        scored = [(doc_id, score) for doc_id, score in scores.items() if score > min_score]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:limit]

    def search_many(
        self,
        queries: dict,
        limit: int = 16,
        min_score: float = 0.0,
    ) -> dict:
        """Top-k documents for every query of a batch."""
        out: dict = {}
        for key, query in queries.items():
            out[key] = self.search(query, limit=limit, min_score=min_score)
        return out
