"""extract_mentions: minimal semantic units of every Item (Issue #2 / M1-01).

Two backends are provided:

* RuleExtractor -- deterministic, no key, no network.  It uses the
  definitional, role, nominalised-action, object-type and threshold patterns of
  Chinese regulation prose.
* LLMExtractor -- structured JSON extraction through the sanctioned
  gateway (see policy_comparison.ontology.llm).

Both honour the M1-01 contract: every Item ends with either concrete
extractions or an *evidenced* unresolved reason, and there is no cap on the
number of concepts.

The extractor is context aware: the chapter path, the scope hints, the
references of the Item and the *definitions found in sibling Items of the same
document* are all consulted, so a term used in one clause can be bound to the
definition given in another clause.
"""
from __future__ import annotations

import copy
import hashlib
import re
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Optional, Protocol

from pydantic import BaseModel, ConfigDict, Field

from ..context import ContextBundle, ContextResolver
from ..schemas import (
    ConceptKind,
    EvidenceRef,
    Item,
    ParamSpec,
    Signature,
    SourceSpan,
    Unresolved,
    ValueType,
)
from .text import (
    CJK,
    FUNCTION_WORDS,
    is_generic,
    normalise,
    specificity,
    trim_span,
    trim_surface,
)
from .types import (
    ExtractReport,
    ExtractionBackend,
    ItemExtraction,
    MentionProposal,
)

# --------------------------------------------------------------------------
# pattern tables
# --------------------------------------------------------------------------

#: verbs that make a following nominalised phrase an action concept
ACTION_VERBS = (
    "审批",
    "审核",
    "审查",
    "批准",
    "核准",
    "会签",
    "签发",
    "验收",
    "申报",
    "备案",
    "上报",
    "公示",
    "归档",
    "签署",
    "授权",
    "委托",
    "考核",
    "评审",
    "检查",
    "监督",
    "巡查",
    "抽查",
    "监测",
    "评价",
    "评估",
    "登记",
    "统计",
    "汇总",
    "更正",
    "撤销",
    "追回",
    "赔付",
    "赔偿",
    "处理",
    "处置",
    "整改",
    "复查",
    "复核",
    "调查",
    "追责",
    "问责",
    "审计",
    "稽核",
    "培训",
    "演练",
    "预警",
    "响应",
    "报告",
)

#: head nouns that make a following phrase an object type
OBJECT_HEADS = (
    "申请",
    "报告",
    "计划",
    "方案",
    "合同",
    "协议",
    "台账",
    "记录",
    "凭证",
    "发票",
    "单据",
    "证明",
    "清单",
    "标准",
    "流程",
    "制度",
    "办法",
    "细则",
    "规定",
    "通知",
    "意见",
    "总结",
    "附件",
    "表单",
    "报表",
)

#: head nouns that mark an organisational role
ROLE_HEADS = (
    "部门",
    "中心",
    "单位",
    "公司",
    "负责人",
    "经理",
    "总监",
    "总经理",
    "董事长",
    "岗位",
    "人员",
    "专员",
    "机构",
    "班组",
    "处室",
    "科室",
    "主体",
    "个人",
    "供应商",
    "承包商",
)

#: verbs used in a "由 X 负责" role clause
DUTY_VERBS = (
    "负责",
    "承担",
    "组织",
    "实施",
    "管理",
    "办理",
    "提出",
    "执行",
    "牵头",
    "配合",
)

#: prefixes that introduce a defined term and are not part of it
TERM_PREFIXES = (
    "本办法所称的",
    "本办法所称",
    "本文件所称的",
    "本文件所称",
    "本制度所称的",
    "本制度所称",
    "本办法中的",
    "下列",
    "这里的",
    "上述",
)

#: characters that may not appear inside an organisational role
ROLE_BREAK = "由经和与及等的了是在对为把被并则如若其此该个、"

#: verbs that end a noun phrase in the generic fallback
FALLBACK_BREAK = (
    "负责",
    "承担",
    "组织",
    "实施",
    "进行",
    "形成",
    "提出",
    "包括",
    "包含",
    "应当",
    "必须",
    "不得",
    "可以",
    "需要",
    "超过",
    "低于",
    "不低于",
    "不少于",
    "不得",
    "以",
    "并",
    "且",
    "或",
    "而",
    "但",
    "然后",
    "后",
    "前",
    "时",
    "后",
)

_CJK_RUN = re.compile("[" + CJK + "]{2,}")


@dataclass
class DocumentContext:
    """Sibling context of one document.

    Holds the definitions that other Items of the same document give, so a
    mention can be bound to a definition given in another clause, and keeps
    the *reference* links between Items.
    """

    doc_id: str
    definitions: dict[str, tuple[str, str]] = field(default_factory=dict)
    references: dict[str, tuple[str, ...]] = field(default_factory=dict)
    scopes: dict[str, str] = field(default_factory=dict)
    ref_items: dict[str, Item] = field(default_factory=dict)

    def lookup_definition(self, surface: str) -> Optional[tuple[str, str]]:
        return self.definitions.get(normalise(surface))


def build_document_contexts(items: Iterable[Item]) -> dict[str, DocumentContext]:
    """Build the per-document sibling contexts of an Item list."""
    by_doc: dict[str, list[Item]] = defaultdict(list)
    by_id = {item.id: item for item in items}
    for item in by_id.values():
        by_doc[item.doc_id].append(item)
    contexts: dict[str, DocumentContext] = {}
    for doc_id, doc_items in by_doc.items():
        ctx = DocumentContext(doc_id=doc_id)
        for item in sorted(doc_items, key=lambda item: item.id):
            for term, definition in _definition_pairs(item.text):
                key = normalise(term)
                if key and key not in ctx.definitions:
                    ctx.definitions[key] = (definition, item.id)
            scope = item.scope_hint or (item.article_path[0] if item.article_path else "")
            if scope:
                ctx.scopes[item.id] = scope
            if item.references:
                ctx.references[item.id] = item.references
                ctx.ref_items.update({ref: by_id[ref] for ref in item.references if ref in by_id})
        contexts[doc_id] = ctx
    return contexts


def _definition_pairs(text: str) -> list[tuple[str, str]]:
    """All (term, definition) pairs defined by a definitional pattern."""
    out: list[tuple[str, str]] = []
    for match in re.finditer(
        r"(?P<term>[^，。；：、\n]{2,30}?)\s*(?:，|,)?\s*(?:是指|指的是|指|系指|称为|即)\s*(?P<def>[^。；\n]{2,200})",
        text,
    ):
        term = trim_surface(match.group("term"))
        definition = match.group("def").strip()
        if _valid_term(term) and definition:
            out.append((term, definition))
    # "术语：定义" style, used in 术语和定义 chapters
    for match in re.finditer(
        r"(?P<term>[^，。；：、\n]{2,24})\s*[：:]\s*(?P<def>[^。；\n]{4,200})", text
    ):
        term = trim_surface(match.group("term"))
        definition = match.group("def").strip()
        if _valid_term(term) and definition:
            out.append((term, definition))
    return out


def _valid_term(term: str) -> bool:
    """Reject terms that are punctuation, function words or too generic."""
    if not term:
        return False
    if len(term) < 2 or len(term) > 30:
        return False
    if any(ch in term for ch in "（）()《》“”\"'[]{}"):
        return False
    norm = normalise(term)
    if not norm:
        return False
    if norm in FUNCTION_WORDS:
        return False
    if is_generic(term):
        return False
    return True


def _sha(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def mention_id(item_id: str, start: int, end: int, surface: str, kind: str) -> str:
    """Stable id of a mention proposal."""
    return "M-" + _sha(item_id, str(start), str(end), surface, kind)[:12]


class Extractor(Protocol):
    """Protocol of an extraction backend."""

    backend: ExtractionBackend

    def extract(
        self,
        item: Item,
        context: Optional[DocumentContext] = None,
        resolved: Optional[ContextBundle] = None,
    ) -> list[MentionProposal]:  # pragma: no cover - protocol
        ...


class RuleExtractor:
    """Deterministic pattern based extractor.

    The patterns are deliberately narrow: a regulation text contains a lot of
    prose that is not a minimal semantic unit, and a concept registry must not
    store whole clauses (Doc/01).
    """

    backend = ExtractionBackend.RULE

    # -- public ----------------------------------------------------------
    def extract(
        self,
        item: Item,
        context: Optional[DocumentContext] = None,
        resolved: Optional[ContextBundle] = None,
    ) -> list[MentionProposal]:
        text = item.text
        proposals: dict[tuple[int, int, str], MentionProposal] = {}

        def add(
            surface: str,
            start: int,
            end: int,
            kind: ConceptKind,
            *,
            definition: str = "",
            role: str = "proposal",
            params: tuple[str, ...] = (),
            unresolved: tuple[Unresolved, ...] = (),
            signature: Optional[Signature] = None,
        ) -> None:
            # The span must locate the surface verbatim: the span is derived
            # from the trimmed surface, never from the raw regex group.
            start, end, surface = trim_span(text, start, end)
            surface = surface.strip()
            if not surface or not _valid_term(surface):
                return
            key = (start, end, normalise(surface))
            if key in proposals:
                return
            evidence = EvidenceRef(
                item_id=item.id,
                span=SourceSpan(start=start, end=end),
                context=text[max(0, start - 12) : min(len(text), end + 12)],
                note=role + " surface extracted by the rule extractor",
            )
            proposals[key] = MentionProposal(
                id=mention_id(item.id, start, end, surface, kind.value),
                item_id=item.id,
                span=SourceSpan(start=start, end=end),
                surface=surface,
                context=evidence.context or "",
                kind=kind,
                definition=definition,
                scope=self._scope(item),
                signature=signature,
                chapter_path=item.article_path,
                evidence=(evidence,),
                unresolved=unresolved,
                role=role,
                backend=self.backend,
                params=params,
            )

        self._definitions(text, add)
        self._roles(text, add)
        self._nominalised(text, add)
        self._thresholds(text, add)
        if context:
            for ref in context.references.get(item.id, ()):
                target = context.ref_items.get(ref)
                if target is not None:
                    for term, _ in _definition_pairs(target.text):
                        for match in re.finditer(re.escape(term), text):
                            add(term, match.start(), match.end(), ConceptKind.ENTITY_TYPE, role="reference")
        if not proposals:
            # the generic fallback is a last resort: it only runs for the
            # clauses in which no pattern matched, so that it cannot flood
            # the registry with prose fragments
            self._fallback(text, add)

        # cross-clause definition binding
        #
        # The resolved context carries the definitions of the same chapter and
        # of the referenced documents, so a term can be bound to a definition
        # that lives outside the current document.  The same-document context
        # stays as a fallback for callers that do not resolve contexts.
        resolved_definitions: dict[str, tuple[str, str, str]] = {}
        if resolved is not None:
            for hit in resolved.definitions:
                key = normalise(hit.term)
                if key and key not in resolved_definitions:
                    resolved_definitions[key] = (hit.definition, hit.source_item_id, hit.origin)
        if context is not None:
            for key in list(proposals):
                proposal = proposals[key]
                explicit = [
                    (definition, target.id)
                    for ref in context.references.get(item.id, ())
                    if (target := context.ref_items.get(ref)) is not None
                    for term, definition in _definition_pairs(target.text)
                    if normalise(term) == normalise(proposal.surface)
                ]
                found = explicit[0] if len(set(explicit)) == 1 else None
                if not explicit:
                    found = context.lookup_definition(proposal.surface)
                if found and not proposal.definition:
                    definition, source_item = found
                    extra = EvidenceRef(
                        item_id=source_item,
                        context=definition[:120],
                        note="definition given in another clause of the same document",
                    )
                    proposals[key] = proposal.model_copy(
                        update={
                            "definition": definition,
                            "evidence": proposal.evidence + (extra,),
                            "role": (
                                "reference" if proposal.role == "proposal" else proposal.role
                            ),
                        }
                    )

        # 定义绑定: 优先用解析出的上下文 (同章 / 被引用的其它制度), 它比
        # 同文档的定义更完整, 因为跨制度引用里的定义不在本文档中。
        #
        # 抽取器自造的释义 (模式匹配出来的说明) 只是启发式复述, 不能挡住
        # 其它条款给出的权威定义; 权威定义替换它, 原来的释义保留在证据链里。
        if resolved_definitions:
            for key in list(proposals):
                proposal = proposals[key]
                hit = resolved_definitions.get(normalise(proposal.surface))
                if hit is None:
                    continue
                definition, source_item, origin = hit
                if origin == "same_item":
                    # 本条自己给出的定义已经是抽取器的主要来源, 不重复绑定
                    continue
                extra = EvidenceRef(
                    item_id=source_item,
                    context=definition[:120],
                    note=f"definition resolved from the {origin} context",
                )
                evidence = proposal.evidence + (extra,)
                gloss = proposal.definition
                if gloss and gloss != definition:
                    evidence = evidence + (
                        EvidenceRef(
                            item_id=proposal.evidence[0].item_id if proposal.evidence else item.id,
                            context=gloss[:120],
                            note="pattern gloss superseded by the resolved definition",
                        ),
                    )
                proposals[key] = proposal.model_copy(
                    update={
                        "definition": definition,
                        "evidence": evidence,
                        "role": (
                            "reference" if proposal.role == "proposal" else proposal.role
                        ),
                    }
                )

        return sorted(proposals.values(), key=lambda p: (p.span.start, p.span.end))

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _scope(item: Item) -> Optional[str]:
        if item.scope_hint:
            return item.scope_hint
        if item.scope_facets:
            return " / ".join(item.scope_facets)
        if item.article_path:
            return item.article_path[0]
        return None

    def _definitions(self, text: str, add) -> None:
        """Definitional clauses: 'X，是指 ...'."""
        pattern = re.compile(
            r"(?P<term>[^，。；：、\n]{2,30}?)\s*(?:，|,)?\s*(?P<cue>是指|指的是|系指|称为|即)\s*(?P<def>[^。；\n]{2,200})"
        )
        for match in pattern.finditer(text):
            term = trim_surface(match.group("term"))
            start = match.start("term")
            for prefix in TERM_PREFIXES:
                if term.startswith(prefix):
                    term = term[len(prefix) :]
                    start += len(prefix)
                    break
            if not _valid_term(term):
                continue
            end = start + len(term)
            definition = match.group("def").strip()
            kind = ConceptKind.ENTITY_TYPE
            if re.search(r"应当|必须|不得|禁止|允许", definition):
                kind = ConceptKind.PREDICATE
            add(
                term,
                start,
                end,
                kind,
                definition=definition,
                role="definition",
                unresolved=self._definition_unresolved(definition),
            )

    def _roles(self, text: str, add) -> None:
        """Role clauses: '由 X 负责 ...'."""
        for match in re.finditer(
            r"(?:由|经)?(?P<role>[^，。；：、\n" + ROLE_BREAK + r"]{2,14}?(?:" + "|".join(ROLE_HEADS) + r"))"
            r"(?P<duty>" + "|".join(DUTY_VERBS) + r")",
            text,
        ):
            role = trim_surface(match.group("role"))
            if not _valid_term(role):
                continue
            add(
                role,
                match.start("role"),
                match.end("role"),
                ConceptKind.ROLE,
                # the definition names the role, so that two *different*
                # organisations can never be judged equivalent just because
                # they share the same duty verb
                definition=(
                    match.group("duty") + "「" + role + "」的职责主体"
                ),
            )
        # explicit action verbs attached to a role
        for match in re.finditer(
            r"(?P<role>[^，。；：、\n" + ROLE_BREAK + r"]{2,14}?(?:" + "|".join(ROLE_HEADS) + r"))"
            r"(?P<act>" + "|".join(ACTION_VERBS) + r")",
            text,
        ):
            role = trim_surface(match.group("role"))
            if not _valid_term(role):
                continue
            add(
                role,
                match.start("role"),
                match.end("role"),
                ConceptKind.ROLE,
                definition="实施" + match.group("act") + "的「" + role + "」岗位或组织",
            )

    def _nominalised(self, text: str, add) -> None:
        """'X 的审批' -> X (object) and 审批 (action)."""
        for match in re.finditer(
            r"(?P<obj>[^，。；：、\n的]{2,20})的(?P<act>" + "|".join(ACTION_VERBS) + r")",
            text,
        ):
            obj = trim_surface(match.group("obj"))
            if not _valid_term(obj):
                continue
            add(
                obj,
                match.start("obj"),
                match.end("obj"),
                ConceptKind.OBJECT_TYPE,
                definition="需要" + match.group("act") + "的对象",
            )
            add(
                match.group("act"),
                match.start("act"),
                match.end("act"),
                ConceptKind.ACTION,
                definition="针对" + obj + "的" + match.group("act") + "行为",
            )
        for match in re.finditer(
            r"(?P<obj>[^，。；：、\n的]{2,20})的(?P<head>" + "|".join(OBJECT_HEADS) + r")",
            text,
        ):
            obj = trim_surface(match.group("obj"))
            if not _valid_term(obj):
                continue
            add(
                obj,
                match.start("obj"),
                match.end("obj"),
                ConceptKind.OBJECT_TYPE,
                definition="制度中规定的" + match.group("head"),
            )
            add(
                match.group("head"),
                match.start("head"),
                match.end("head"),
                ConceptKind.OBJECT_TYPE,
                definition="与" + obj + "相关的" + match.group("head"),
            )

    def _thresholds(self, text: str, add) -> None:
        """Numeric thresholds become attributes with a unit."""
        for match in re.finditer(
            r"(?P<name>金额|价格|数量|期限|年限|比例|天数|工作量)(?P<cmp>不超过|不高于|不得超过|超过|大于|高于|达到|不低于|不少于|不足|低于)?"
            r"(?P<value>\d+(?:\.\d+)?)(?P<unit>万元|元|天|日|个工作日|%|％)?",
            text,
        ):
            name = match.group("name")
            start, end = match.start("name"), match.end("name")
            unit = match.group("unit") or ""
            signature = None
            if unit:
                signature = Signature(
                    params=(ParamSpec(name="value", type=ValueType(kind="int")),),
                    returns=ValueType(kind="bool"),
                    unit=unit,
                )
            add(
                name,
                start,
                end,
                ConceptKind.ATTRIBUTE,
                definition="条款中出现的" + name + (match.group("cmp") or "") + match.group("value") + unit + "阈值",
                params=("value",),
                signature=signature,
            )

    def _fallback(self, text: str, add) -> None:
        """Generic noun phrases, kept conservative.

        A fallback mention is only accepted when the phrase is long enough and
        not generic; generic words must never become a strong match on their
        own (Doc/01).
        """
        for match in _CJK_RUN.finditer(text):
            run = match.group(0)
            start, end = match.start(), match.end()
            if len(run) > 16:
                run = run[:16]
                end = start + 16
            cut = min(
                (
                    run.find(ch)
                    for ch in "的了和与及或等由对为是把被" + "".join(FALLBACK_BREAK)
                    if run.find(ch) > 0
                ),
                default=-1,
            )
            if cut > 0:
                run = run[:cut]
                end = start + cut
            if len(run) < 2:
                continue
            if specificity(run) < 0.75:
                continue
            add(
                run,
                start,
                end,
                ConceptKind.ENTITY_TYPE,
                definition="",
                unresolved=(
                    Unresolved(
                        id=mention_id("item", start, end, run, "fallback"),
                        reason=(
                            "surface extracted by the generic noun-phrase fallback; "
                            "its kind and definition could not be pinned down from the "
                            "clause alone"
                        ),
                        span=SourceSpan(start=start, end=end),
                    ),
                ),
            )

    @staticmethod
    def _definition_unresolved(definition: str) -> tuple[Unresolved, ...]:
        """Flag the parts of a definition that stay unknown."""
        if re.search(r"原则上|一般|通常|等情形|特殊情况", definition):
            return (
                Unresolved(
                    id="unresolved-scope-qualifier",
                    reason=(
                        "the definition contains an open qualifier; the exact boundary "
                        "of the concept is not determined by the source"
                    ),
                    detail=definition[:120],
                ),
            )
        return ()


class ModelMention(BaseModel):
    model_config = ConfigDict(extra="forbid")
    surface: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(ge=1)
    kind: ConceptKind
    definition: str = ""
    scope: Optional[str] = None
    signature: Optional[Signature] = None
    unresolved: tuple[Unresolved, ...] = ()
    role: str = "proposal"
    params: tuple[str, ...] = ()


class ModelExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mentions: tuple[ModelMention, ...]
    unresolved: tuple[Unresolved, ...] = ()


_EXTRACTION_SCHEMA: dict | None = None
_EXTRACTION_SCHEMA_LOCK = threading.Lock()


def extraction_json_schema() -> dict:
    """给模型的抽取输出 Schema。

    与编译/审查 Schema 同理: pydantic 2.10 的 ``model_json_schema()`` 并发
    调用会在 native 层段错误, 因此只生成一次并缓存, 返回深拷贝。
    """
    global _EXTRACTION_SCHEMA
    if _EXTRACTION_SCHEMA is None:
        with _EXTRACTION_SCHEMA_LOCK:
            if _EXTRACTION_SCHEMA is None:
                _EXTRACTION_SCHEMA = ModelExtraction.model_json_schema()
    return copy.deepcopy(_EXTRACTION_SCHEMA)


class LLMExtractor:
    """Schema guided extraction through the sanctioned gateway.

    The gateway is not reachable from every network; the extractor then raises
    GatewayUnavailable and the caller records an evidenced unresolved reason
    instead of silently degrading.
    """

    backend = ExtractionBackend.LLM

    def __init__(self, client) -> None:
        self.client = client

    def extract(
        self,
        item: Item,
        context: Optional[DocumentContext] = None,
        resolved: Optional[ContextBundle] = None,
    ) -> list[MentionProposal]:
        definitions = {}
        reference_items = {}
        if context:
            definitions = {
                name: {"definition": definition, "item_id": source_id}
                for name, (definition, source_id) in context.definitions.items()
                if name in normalise(item.text)
            }
            reference_items = {
                ref: context.ref_items[ref].text
                for ref in item.references if ref in context.ref_items
            }
        if resolved is not None:
            # 解析出的上下文覆盖同文档的定义: 它包含同章与被引用条款的定义。
            for hit in resolved.definitions:
                definitions[normalise(hit.term)] = {
                    "definition": hit.definition,
                    "item_id": hit.source_item_id,
                }
            for ref in resolved.references:
                reference_items[ref.item_id] = ref.text
        payload = self.client.extract_mentions(
            item=item,
            chapter_path=list(item.article_path),
            scope_hint=item.scope_hint,
            references=list(item.references),
            definitions=definitions,
            reference_items=reference_items,
            schema=extraction_json_schema(),
        )
        extracted = ModelExtraction.model_validate(payload)
        if not extracted.mentions and extracted.unresolved:
            raise ValueError("; ".join(part.reason for part in extracted.unresolved))
        out: list[MentionProposal] = []
        seen: set[tuple[int, int]] = set()
        for raw in extracted.mentions:
            start, end = raw.start, raw.end
            if end <= start or end > len(item.text) or item.text[start:end] != raw.surface:
                raise ValueError(f"model mention span does not match item text at [{start}, {end})")
            if (start, end) in seen:
                raise ValueError(f"model returned duplicate mention span [{start}, {end})")
            seen.add((start, end))
            span = SourceSpan(start=start, end=end)
            evidence = EvidenceRef(
                item_id=item.id,
                span=span,
                context=item.text[max(0, start - 12) : min(len(item.text), end + 12)],
                note="verbatim model extraction",
            )
            unresolved = raw.unresolved + extracted.unresolved
            if raw.signature is None and raw.kind in {ConceptKind.ACTION, ConceptKind.PREDICATE, ConceptKind.ATTRIBUTE}:
                unresolved += (Unresolved(
                    id=f"missing-signature-{start}",
                    reason="model did not determine the typed signature",
                    span=span,
                ),)
            out.append(MentionProposal(
                id=mention_id(item.id, start, end, raw.surface, raw.kind.value),
                item_id=item.id,
                span=span,
                surface=raw.surface,
                context=evidence.context or "",
                kind=raw.kind,
                definition=raw.definition,
                scope=raw.scope or item.scope_hint or (item.article_path[0] if item.article_path else None),
                signature=raw.signature,
                chapter_path=item.article_path,
                evidence=(evidence,),
                unresolved=unresolved,
                role=raw.role,
                backend=self.backend,
                params=raw.params,
            ))
        return out


def extract_mentions(
    items: Iterable[Item],
    *,
    extractor: Optional[Extractor] = None,
    report: bool = False,
):
    """Extract the minimal semantic units of every Item.

    Returns the list of MentionProposal.  When *report* is true the aggregate
    ExtractReport is returned as well.
    """
    extractor = extractor or RuleExtractor()
    item_list = list(items)
    contexts = build_document_contexts(item_list)
    # 条款上下文 (章节作用域 / 定义 / 跨制度引用) 由 ContextResolver 统一解析,
    # M1 与 M2 消费的是同一份上下文。
    resolver = ContextResolver(item_list)
    proposals: list[MentionProposal] = []
    per_item: list[ItemExtraction] = []
    for item in item_list:
        try:
            found = extractor.extract(
                item, contexts.get(item.doc_id), resolver.resolve(item)
            )
        except Exception as exc:  # noqa: BLE001 - a backend failure must be visible
            per_item.append(
                ItemExtraction(
                    item_id=item.id,
                    unresolved=(
                        Unresolved(
                            id="unresolved-" + item.id,
                            reason=(
                                "extraction backend failed: "
                                + type(exc).__name__
                                + ": "
                                + str(exc)
                            ),
                            span=item.source_span,
                        ),
                    ),
                )
            )
            continue
        if found:
            proposals.extend(found)
            per_item.append(ItemExtraction(
                item_id=item.id,
                mentions=tuple(found),
                unresolved=tuple(part for proposal in found for part in proposal.unresolved),
            ))
        else:
            per_item.append(
                ItemExtraction(
                    item_id=item.id,
                    unresolved=(
                        Unresolved(
                            id="unresolved-" + item.id,
                            reason=(
                                "no definitional, role, nominalised-action, object-type "
                                "or threshold pattern matched this clause, and no sibling "
                                "item of the same document defines a term used in it"
                            ),
                            span=item.source_span,
                            detail=item.text[:120],
                        ),
                    ),
                )
            )
    if not report:
        return proposals
    return proposals, ExtractReport(
        items_seen=len(item_list),
        items_with_mentions=sum(1 for i in per_item if i.resolved),
        items_unresolved=sum(1 for i in per_item if not i.resolved),
        mentions=len(proposals),
        per_item=tuple(per_item),
    )
