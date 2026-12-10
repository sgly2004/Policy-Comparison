"""候选概念检索 (Issue #3).

registry-constrained 编译必须先检索候选概念，再约束模型输出。检索是纯
确定性的词面匹配 + 别名匹配，不调用模型：M1 已经负责 embedding 召回，
这里只做"给本次条款的候选词表"这一步，保证可复现与可审计。
"""
from __future__ import annotations

import re
from typing import Iterable

from ..schemas import Concept, RegistrySnapshot

_CJK = re.compile(r"[\u4e00-\u9fff]")
_STOP = {
    "的", "了", "和", "与", "及", "或者", "以及", "等", "该", "其", "本",
    "应当", "应", "必须", "不得", "可以", "禁止", "进行", "有关", "相关",
    "对", "按照", "根据", "除", "外", "情况", "予以", "要求", "规定",
}


def _tokens(text: str) -> set[str]:
    """中文按字 + 2-gram 切分，英文数字按词切分。"""
    out: set[str] = set()
    cleaned = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff%]+", " ", text)
    for word in cleaned.split():
        if _CJK.search(word):
            for ch in word:
                if ch not in _STOP:
                    out.add(ch)
            for i in range(len(word) - 1):
                gram = word[i : i + 2]
                if gram not in _STOP:
                    out.add(gram)
        else:
            out.add(word.lower())
    return out


def _surface(concept: Concept) -> Iterable[str]:
    yield concept.canonical_name
    for alias in concept.aliases:
        yield alias


def score_concept(concept: Concept, text_tokens: set[str]) -> float:
    """概念与文本的词面重合分 (0..1)。"""
    names = [s for s in _surface(concept) if s]
    if not names:
        return 0.0
    best = 0.0
    for name in names:
        name_tokens = _tokens(name)
        if not name_tokens:
            continue
        inter = len(name_tokens & text_tokens)
        if inter == 0:
            continue
        if name in text_tokens:
            score = 1.0
        else:
            score = inter / len(name_tokens)
        best = max(best, score)
    return best


def retrieve_candidates(
    snapshot: RegistrySnapshot,
    text: str,
    limit: int = 12,
    min_score: float = 0.34,
) -> tuple[Concept, ...]:
    """检索与条款文本相关的概念，作为受约束编译的候选词表。"""
    tokens = _tokens(text)
    scored: list[tuple[float, str, Concept]] = []
    for concept in snapshot.concepts:
        if concept.replaced_by:
            continue
        score = score_concept(concept, tokens)
        if score >= min_score:
            scored.append((score, concept.id, concept))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return tuple(c for _, _, c in scored[:limit])
