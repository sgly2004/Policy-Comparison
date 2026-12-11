"""Chinese-aware text utilities for the ontology module.

No third-party segmenter is available offline (jieba / transformers are not
installed and the package index is not part of the project dependencies), so
the module works on *characters* plus a small, explicit function-word list.
Everything here is deterministic and dependency-free.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Optional

from .lexicon import STOP_CHARS, STOP_SEQUENCES

CJK = "\u4e00-\u9fff\u3400-\u4dbf"

_PUNCT_RE = re.compile(
    "[\s\u3000!-/:-@\[-\x60{-~\u2000-\u206f\u3001-\u303f\uff00-\uffef]+"
)
_CLAUSE_SPLIT_RE = re.compile(r"[。；;！!？?\n]")

#: characters that are stripped from the edges of a surface
TRIM_CHARS = frozenset(
    " \t\r\n\u3000，。；：、（）()《》〈〉【】[]{}"
    "\"'\u201c\u201d\u2018\u2019"
    "！？!?…—·「」『』,.;:/\\\\|-~"
)

#: the stop sequences sorted by decreasing length (maximal munch)
_STOP_SEQUENCES_SORTED = tuple(sorted(STOP_SEQUENCES, key=len, reverse=True))

# Function words that must never be the head of a minimal semantic unit.
FUNCTION_WORDS = frozenset(
    """
    的 了 和 与 及 或 等 中 上 下 内 对 为 是 在 由 从 到 把 被 就 都 也 还 而 并 若 如 则 其 此 该
    一个 一种 一些 本 各 该 上述 下列 本条 前述 后述 有关 相关 按照 根据 依据 通过 进行 实施 应当
    必须 不得 禁止 允许 可以 能够 需要 应 须 凡 各项 情况 时 后 前 之间 以上 以下 及其
    a an the of and or to in for on at by is are be shall may
    """.split()
)

# Words that are too generic to ever stand alone as a concept.
GENERIC_TERMS = frozenset(
    """
    管理 工作 规定 制度 办法 细则 条款 内容 要求 责任 义务 情况 措施 流程 环节 人员 单位 部门
    机构 组织 事项 业务 范围 原则 方式 方法 条件 程序 过程 结果 记录
    """.split()
)

_CJK_RE = re.compile("[" + CJK + "]")
_ASCII_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*|\d+(?:\.\d+)?")


def is_cjk(text: str) -> bool:
    """True when the text contains at least one CJK ideograph."""
    return bool(_CJK_RE.search(text))


def to_halfwidth(text: str) -> str:
    """Fold full-width ASCII to half-width."""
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


def is_generic(term: str) -> bool:
    """True for terms that are too generic to carry a meaning on their own."""
    norm = normalise(term)
    if not norm:
        return True
    if norm in GENERIC_TERMS or norm in FUNCTION_WORDS:
        return True
    if len(norm) <= 1:
        return True
    # a term made only of function words carries no content
    chars = [c for c in norm if c not in FUNCTION_WORDS]
    return not chars


def split_clauses(text: str) -> list[tuple[int, str]]:
    """Split into clauses, keeping the character offset of every clause."""
    out: list[tuple[int, str]] = []
    pos = 0
    for match in _CLAUSE_SPLIT_RE.finditer(text):
        chunk = text[pos : match.start()]
        if chunk.strip():
            out.append((pos, chunk))
        pos = match.end()
    if text[pos:].strip():
        out.append((pos, text[pos:]))
    return out


def char_ngrams(text: str, n: int = 2) -> set[str]:
    """Character n-grams of the normalised text."""
    norm = normalise(text)
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    """Jaccard similarity of two sets."""
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    if not inter:
        return 0.0
    return inter / len(sa | sb)


def overlap_ratio(needle: Iterable[str], haystack: Iterable[str]) -> float:
    """Fraction of *needle* that also occurs in *haystack*.

    Used for the alias-match guard: a short generic word inside a long name
    must not become a strong match (OntoGPT uses the same idea with a 0.66
    character-overlap threshold).
    """
    n, h = set(needle), set(haystack)
    if not n:
        return 0.0
    return len(n & h) / len(n)


def longest_common_substring(a: str, b: str) -> str:
    """Longest common substring of two normalised strings."""
    a, b = normalise(a), normalise(b)
    if not a or not b:
        return ""
    prev = [0] * (len(b) + 1)
    best = 0
    best_end = 0
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
                    best_end = i
        prev = cur
    return a[best_end - best : best_end]


def containment_ratio(a: str, b: str) -> float:
    """How much of *b* is covered by *a* (0..1), on characters.

    'a' is the candidate alias, 'b' the proposed surface.  A value of 1.0
    means the alias covers the whole surface.
    """
    na, nb = normalise(a), normalise(b)
    if not nb:
        return 0.0
    if na == nb:
        return 1.0
    if na and na in nb:
        return len(na) / len(nb)
    lcs = longest_common_substring(na, nb)
    return len(lcs) / len(nb) if lcs else 0.0


def tokens(text: str) -> list[str]:
    """Tokenisation: CJK character bigrams plus ASCII words and numbers."""
    norm = normalise(text)
    if not norm:
        return []
    out: list[str] = []
    for m in _ASCII_WORD_RE.finditer(norm):
        out.append(m.group(0))
    cjk_runs = re.findall("[" + CJK + "]+", norm)
    for run in cjk_runs:
        if len(run) == 1:
            out.append(run)
        else:
            out.extend(run[i : i + 2] for i in range(len(run) - 1))
    return out


def find_occurrences(text: str, surface: str) -> list[tuple[int, int]]:
    """All half-open codepoint spans of *surface* inside *text*."""
    if not surface:
        return []
    out: list[tuple[int, int]] = []
    start = 0
    while True:
        idx = text.find(surface, start)
        if idx < 0:
            break
        out.append((idx, idx + len(surface)))
        start = idx + 1
    return out


def trim_surface(text: str) -> str:
    """Strip leading/trailing punctuation and whitespace from a surface."""
    return text.strip("".join(sorted(TRIM_CHARS)))


def trim_span(text: str, start: int, end: int) -> tuple[int, int, str]:
    """Trim a raw span so that text[start:end] equals the surface exactly.

    This is the M1-01 contract: a span must locate its surface verbatim
    in the original text, so the span is always derived from the *trimmed*
    surface and never from the raw regex group.
    """
    if start < 0:
        start = 0
    if end > len(text):
        end = len(text)
    if end <= start:
        return start, end, ""
    while start < end and text[start] in TRIM_CHARS:
        start += 1
    while end > start and text[end - 1] in TRIM_CHARS:
        end -= 1
    return start, end, text[start:end]


def ends_with_stop_sequence(text: str, end: int) -> bool:
    """True when a stop sequence ends exactly at *end*."""
    for seq in _STOP_SEQUENCES_SORTED:
        n = len(seq)
        if n <= end and text[end - n : end] == seq:
            return True
    return False


def modifier_start(text: str, head_start: int, floor: int = 0) -> int:
    """Left boundary of the noun phrase that ends at *head_start*.

    The walk stops at a stop character or at the end of a stop sequence, so
    that the modifier of a head noun is the maximal contiguous noun phrase
    that precedes it.
    """
    i = head_start
    while i > floor:
        if text[i - 1] in STOP_CHARS:
            break
        if ends_with_stop_sequence(text, i):
            break
        i -= 1
    return i


def specificity(term: str) -> float:
    """Heuristic 0..1 score: how contentful a term is.

    Long CJK terms that are not made of function words are specific; short or
    function-word terms are not.  Used to demote generic words so that they
    can never become a strong match on their own (Doc/01).
    """
    norm = normalise(term)
    if not norm:
        return 0.0
    length = len(norm)
    if length >= 6:
        base = 1.0
    elif length >= 4:
        base = 0.75
    elif length >= 3:
        base = 0.5
    elif length == 2:
        base = 0.25
    else:
        base = 0.0
    if norm in FUNCTION_WORDS or norm in GENERIC_TERMS:
        base *= 0.2
    return round(base, 4)


def numeric_threshold(text: str) -> Optional[tuple[str, str]]:
    """Extract a numeric threshold cue (name, value) from a clause."""
    m = re.search(
        r"(金额|价格|数量|期限|年限|比例)(?:不超过|不高于|不得超过|超过|大于|高于|达到|不低于|不少于|不足|低于)?"
        r"(\d+(?:\.\d+)?)",
        text,
    )
    if not m:
        return None
    return (m.group(1), m.group(2))
