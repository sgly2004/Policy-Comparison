"""条款上下文解析: 原文 / 章节作用域 / 定义 / 跨制度引用 (Issue #1, R0-01).

Doc/01 要求概念抽取与规范编译都必须消费条款的真实上下文:

* **章节作用域**: 同一条款所在章节的其它条款给出的适用范围与前提;
* **定义**: 同文档、同章或被引用文档里对术语的界定;
* **跨制度引用**: 本条引用到的其它制度条款的原文。

本模块把���些上下文从 Item 集合里解析出来, 并提供统一出口, 使 M1 的概念抽取
与 M2 的规范编译消费**同一份**上下文, 而不是各自拼一段字符串。
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from .schemas import Item

#: 上下文中每段文本的最大长度
TEXT_LIMIT = 240

#: 同章最多取多少条邻近条款
SIBLING_LIMIT = 4

#: 最多取多少条定义
DEFINITION_LIMIT = 12


def _definition_pairs(text: str) -> list[tuple[str, str]]:
    """条款里给出的 (术语, 定义) 对。

    与 M1 的抽取器共用同一套定义模式, 避免上下文与抽取各认一套术语。
    """
    from .ontology.extract import _definition_pairs as pairs

    return pairs(text)


def _normalise(text: str) -> str:
    from .ontology.text import normalise

    return normalise(text)


def _chapter_of(item: Item) -> tuple[str, ...]:
    """条款所属章节: 章节路径去掉最末一层。

    "第二编 / 采购管理 / 第三章" 与 "第二编 / 采购管理 / 第二节" 属于同一章
    下的不同节, 它们的适用范围是共享的, 所以章节键取路径的前缀。
    """
    path = tuple(item.article_path)
    if len(path) <= 1:
        return path
    return path[:-1]


@dataclass(frozen=True)
class DefinitionHit:
    """一条被解析到的定义。"""

    term: str
    definition: str
    source_item_id: str
    #: same_item | same_chapter | referenced
    origin: str

    def to_dict(self) -> dict:
        return {
            "term": self.term,
            "definition": self.definition,
            "source_item_id": self.source_item_id,
            "origin": self.origin,
        }


@dataclass(frozen=True)
class ReferenceHit:
    """一条被引用的条款。"""

    item_id: str
    doc_id: str
    article_path: tuple[str, ...]
    text: str

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "doc_id": self.doc_id,
            "article_path": list(self.article_path),
            "text": self.text,
        }


@dataclass(frozen=True)
class ContextBundle:
    """一条条款的全部上下文。"""

    item_id: str
    doc_id: str
    article_path: tuple[str, ...] = ()
    scope_text: str = ""
    definitions: tuple[DefinitionHit, ...] = ()
    references: tuple[ReferenceHit, ...] = ()
    siblings: tuple[str, ...] = ()
    authority: str = ""
    effective_text: str = ""
    context_text: str = ""

    @property
    def hash(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.item_id.encode("utf-8"))
        digest.update(self.context_text.encode("utf-8"))
        return digest.hexdigest()

    def as_lines(self) -> list[str]:
        """上下文的结构化出口: 每行一段, 可直接进提示词。"""
        lines: list[str] = []
        if self.article_path:
            lines.append("章节路径: " + " / ".join(self.article_path))
        if self.scope_text:
            lines.append("适用范围: " + self.scope_text)
        if self.authority:
            lines.append(" Enforcement authority: " + self.authority)
        if self.effective_text:
            lines.append("生效期间: " + self.effective_text)
        for ref in self.references:
            path = " / ".join(ref.article_path)
            head = f"引用条款 {ref.item_id} (制度 {ref.doc_id}"
            if path:
                head += ", " + path
            lines.append(head + "): " + ref.text[:TEXT_LIMIT])
        for definition in self.definitions:
            lines.append(
                f"定义 [{definition.origin}@{definition.source_item_id}] "
                f"{definition.term}: {definition.definition[:TEXT_LIMIT]}"
            )
        for sibling in self.siblings:
            lines.append("同章条款: " + sibling[:TEXT_LIMIT])
        return lines

    def as_text(self) -> str:
        """上下文的单块文本出口。"""
        if self.context_text:
            return self.context_text
        return "\n".join(self.as_lines())

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "doc_id": self.doc_id,
            "article_path": list(self.article_path),
            "scope_text": self.scope_text,
            "definitions": [d.to_dict() for d in self.definitions],
            "references": [r.to_dict() for r in self.references],
            "siblings": list(self.siblings),
            "authority": self.authority,
            "effective_text": self.effective_text,
            "hash": self.hash,
        }


class ContextResolver:
    """把 Item 集合解析成每条条款的上下文。

    解析是确定性的: 同样的 Item 集合总是得到同样的上下文, 上下文 hash 随
    上下文内容变化, 因此可以被记录进实验产物。
    """

    def __init__(
        self,
        items: Iterable[Item],
        *,
        sibling_limit: int = SIBLING_LIMIT,
        definition_limit: int = DEFINITION_LIMIT,
    ) -> None:
        self.items: dict[str, Item] = {}
        for item in items:
            self.items[item.id] = item
        self.by_doc: dict[str, list[Item]] = defaultdict(list)
        self.by_chapter: dict[tuple[str, tuple[str, ...]], list[Item]] = defaultdict(list)
        for item in self.items.values():
            self.by_doc[item.doc_id].append(item)
            self.by_chapter[(item.doc_id, _chapter_of(item))].append(item)
        self.sibling_limit = sibling_limit
        self.definition_limit = definition_limit

    # -- public ----------------------------------------------------------

    def resolve(self, item: Item) -> ContextBundle:
        """解析一条条款的上下文。"""
        item_text = item.text
        norm_text = _normalise(item.text)

        references = self._references(item)
        siblings = self._siblings(item)
        definitions = self._definitions(item, references, siblings, norm_text)

        scope_text = item.scope_hint or ""
        if item.scope_facets:
            scope_text = (scope_text + " | " if scope_text else "") + "; ".join(item.scope_facets)
        if not scope_text and item.article_path:
            scope_text = " / ".join(item.article_path)

        authority = item.authority or "; ".join(item.authorities)
        effective = ""
        if item.effective_from or item.effective_to:
            effective = f"{item.effective_from or '-'} ~ {item.effective_to or '-'}"

        bundle = ContextBundle(
            item_id=item.id,
            doc_id=item.doc_id,
            article_path=tuple(item.article_path),
            scope_text=scope_text,
            definitions=definitions,
            references=references,
            siblings=siblings,
            authority=authority,
            effective_text=effective,
        )
        # context_text 由 as_lines 生成, 但要写回 bundle, 所以重建一次
        return ContextBundle(
            item_id=bundle.item_id,
            doc_id=bundle.doc_id,
            article_path=bundle.article_path,
            scope_text=bundle.scope_text,
            definitions=bundle.definitions,
            references=bundle.references,
            siblings=bundle.siblings,
            authority=bundle.authority,
            effective_text=bundle.effective_text,
            context_text="\n".join(bundle.as_lines()),
        )

    def resolve_text(self, item: Item) -> str:
        """上下文的单块文本 (供提示词直接使用)。"""
        return self.resolve(item).as_text()

    def contexts_for(self, item: Item) -> list[str]:
        """上下文的分段出口 (供提示词逐段展示)。"""
        bundle = self.resolve(item)
        lines = bundle.as_lines()
        if not lines:
            return []
        return ["\n".join(lines)]

    def resolve_all(self) -> dict[str, ContextBundle]:
        return {item_id: self.resolve(item) for item_id, item in self.items.items()}

    # -- internal --------------------------------------------------------

    def _references(self, item: Item) -> tuple[ReferenceHit, ...]:
        out: list[ReferenceHit] = []
        for ref_id in item.references:
            ref = self.items.get(ref_id)
            if ref is None:
                continue
            out.append(
                ReferenceHit(
                    item_id=ref.id,
                    doc_id=ref.doc_id,
                    article_path=tuple(ref.article_path),
                    text=ref.text,
                )
            )
        return tuple(out)

    def _siblings(self, item: Item) -> tuple[str, ...]:
        chapter = _chapter_of(item)
        if not chapter:
            return ()
        pool = [
            other
            for other in self.by_chapter.get((item.doc_id, chapter), [])
            if other.id != item.id
        ]
        pool.sort(key=lambda other: other.id)
        return tuple(other.text for other in pool[: self.sibling_limit])

    def _definitions(
        self,
        item: Item,
        references: Sequence[ReferenceHit],
        siblings: Sequence[str],
        norm_text: str,
    ) -> tuple[DefinitionHit, ...]:
        found: list[DefinitionHit] = []
        seen: set[str] = set()

        def collect(text: str, source_item_id: str, origin: str) -> None:
            for term, definition in _definition_pairs(text):
                key = _normalise(term)
                if not key or key in seen:
                    continue
                if key not in norm_text:
                    # 只有本条真正用到的术语才算上下文
                    continue
                seen.add(key)
                found.append(
                    DefinitionHit(
                        term=term,
                        definition=definition,
                        source_item_id=source_item_id,
                        origin=origin,
                    )
                )

        collect(item.text, item.id, "same_item")
        for ref in references:
            collect(ref.text, ref.item_id, "referenced")
        for sibling in siblings:
            collect(sibling, item.id, "same_chapter")

        return tuple(found[: self.definition_limit])
