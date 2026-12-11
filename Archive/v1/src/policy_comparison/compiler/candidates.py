"""候选概念检索 (Issue #3).

registry-constrained 编译必须先检索候选概念，再约束模型输出。检索是纯
确定性的词面匹配 + 别名匹配，不调用模型：M1 已经负责 embedding 召回，
这里只做"给本次条款的候选词表"这一步，保证可复现与可审计。
"""
from __future__ import annotations

import re
from typing import Iterable, Mapping, Optional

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


def tokenize(text: str) -> set[str]:
    """公开的词面切分入口 (与候选检索同源)。"""
    return _tokens(text)


#: 草稿侧的 kind 词表 -> 共享词表里允许对齐的 kind。
#: 草稿用 9 种 kind, 概念库只用其中一部分, 映射必须显式写出来,
#: 否则对齐会把"行为"对齐成"角色"这种语义错配。
KIND_COMPAT: Mapping[str, tuple[str, ...]] = {
    "entity_type": ("entity_type",),
    "object_type": ("entity_type", "individual"),
    "role": ("role",),
    "action": ("action",),
    "event": ("event", "action"),
    "predicate": ("predicate", "action"),
    "attribute": ("attribute",),
    "relation": ("relation",),
    "individual": ("individual",),
}


def similarity(left: set[str], right: set[str]) -> float:
    """对称词面相似度: 交集 / 较长一方。

    候选检索用的是单向覆盖率 (概念名被条款文本覆盖多少), 那是给模型选候选用的;
    词表对齐要判断"这两个词面说的是不是同一件事", 必须对称, 否则短别名
    ("项目") 会和长名称 ("采购项目") 打平并靠 id 字典序决胜 -> 对齐到错的
    概念上。
    """
    if not left or not right:
        return 0.0
    return len(left & right) / max(len(left), len(right))


def align_concepts(
    surfaces: Mapping[str, str],
    snapshot: RegistrySnapshot,
    min_score: float = 0.5,
    kinds: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    """把模型自造的概念符号按词面对齐到共享概念库。

    自由抽取组不使用共享词表, 它的概念名与共享词表的 id 不同但语义可能相同。
    若不先对齐, 槽指标与行为案例就退化成比命名, 无法比较语义。这里只用
    词面/别名重合 (与候选检索同一套打分), 完全确定性, 不调用模型。

    返回 {模型符号 id: 共享概念 id}; 对不上的不返回 (保持不接地 -> 未知)。
    """
    concepts = snapshot.concept_map()
    out: dict[str, str] = {}
    for symbol, surface in surfaces.items():
        if symbol in concepts:
            out[symbol] = symbol
            continue
        tokens = _tokens(surface)
        if not tokens:
            continue
        want_kind = (kinds or {}).get(symbol)
        allowed = KIND_COMPAT.get(want_kind or "", ())
        best_id = ""
        best_score = 0.0
        for cid, concept in sorted(concepts.items()):
            if concept.replaced_by:
                continue
            if allowed and concept.kind.value not in allowed:
                continue
            score = max(
                (similarity(tokens, _tokens(name)) for name in _surface(concept)),
                default=0.0,
            )
            if score > best_score or (score == best_score and best_id and cid < best_id):
                best_id, best_score = cid, score
        if best_id and best_score >= min_score:
            out[symbol] = best_id
    return out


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
