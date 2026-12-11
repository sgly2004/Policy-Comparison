"""受约束的编译草稿 (Issue #3).

模型不写 AST。模型写"条款图"草稿：概念原子 + 数值 + 比较 + 布尔连接，
每个原子带原文引文。确定性编译器把草稿翻译成 M0 的 typed AST，并负责
单位归一化、类型推断、来源锚点与 unresolved 记账。

这样分工的理由：AST 的正确性由代码保证，模型的自由度被限制在"读懂条款"
这一步，忠实性由双向审查 (review.py) 单独检验。
"""
from __future__ import annotations

import copy
import json
import re
import threading
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

from ..schemas import ConceptKind, Modality


class AtomBase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    #: 原文引文，必须能在 Item.text 中逐字找到
    evidence: str = ""


class ConceptAtom(AtomBase):
    """应用一个概念：apply(symbol, args)。"""

    kind: Literal["concept"] = "concept"
    symbol: str
    args: tuple["Atom", ...] = ()


class NumberAtom(AtomBase):
    kind: Literal["number"] = "number"
    value: Union[int, float]
    unit: str


class StringAtom(AtomBase):
    kind: Literal["string"] = "string"
    value: str


class BoolAtom(AtomBase):
    kind: Literal["bool"] = "bool"
    value: bool


class BinderAtom(AtomBase):
    """引用一个 binder (条款中的变量，如"采购项目")。"""

    kind: Literal["binder"] = "binder"
    name: str


class CompareAtom(AtomBase):
    kind: Literal["compare"] = "compare"
    op: Literal["eq", "lt", "le", "gt", "ge"]
    left: "Atom"
    right: "Atom"


class AndAtom(AtomBase):
    kind: Literal["and"] = "and"
    args: tuple["Atom", ...]


class OrAtom(AtomBase):
    kind: Literal["or"] = "or"
    args: tuple["Atom", ...]


class NotAtom(AtomBase):
    kind: Literal["not"] = "not"
    arg: "Atom"


class ImpliesAtom(AtomBase):
    """蕴含：左 -> 右。用于"只有 A 才 B" (B -> A) 与"如果 A 则 B"。"""

    kind: Literal["implies"] = "implies"
    left: "Atom"
    right: "Atom"


class TrueAtom(AtomBase):
    """恒真条件：条款没有给出可计算的触发条件。"""

    kind: Literal["true"] = "true"


Atom = Annotated[
    Union[
        ConceptAtom,
        NumberAtom,
        StringAtom,
        BoolAtom,
        BinderAtom,
        CompareAtom,
        AndAtom,
        OrAtom,
        NotAtom,
        ImpliesAtom,
        TrueAtom,
    ],
    Field(discriminator="kind"),
]

for _m in (
    ConceptAtom,
    NumberAtom,
    StringAtom,
    BoolAtom,
    BinderAtom,
    CompareAtom,
    AndAtom,
    OrAtom,
    NotAtom,
    ImpliesAtom,
    TrueAtom,
):
    _m.model_rebuild()


class DraftBinder(BaseModel):
    """条款中的变量声明：名字 + 概念类型。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    #: 提供类型的概念 id (实体类型)
    concept: str
    evidence: str = ""


class DraftException(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    condition: Atom
    authorization: Optional[Atom] = None
    #: 本例外覆盖的草稿规则 id
    covers: tuple[str, ...] = ()
    evidence: str = ""


class DraftNorm(BaseModel):
    """一条规范草稿。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    draft_id: str
    modality: Modality
    binders: tuple[DraftBinder, ...] = ()
    scope: Optional[Atom] = None
    condition: Optional[Atom] = None
    consequent: Atom
    exceptions: tuple[DraftException, ...] = ()
    priority_refs: tuple[str, ...] = ()
    #: 指定承接载体 (内规条款 / 制度文件)
    carrier_concept: Optional[str] = None
    carrier_evidence: str = ""
    #: 整条条款的原文引文
    evidence: str = ""
    #: 模型自述无法精确表达的部分
    unresolved: tuple[str, ...] = ()


class ProposedParam(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    #: "entity" | "rational" | "int" | "enum" | "duration"
    type_kind: Literal["entity", "rational", "int", "enum", "duration"]
    unit: Optional[str] = None
    domain: tuple[str, ...] = ()


class NewConcept(BaseModel):
    """模型提出的新概念 (必须走 M1 的提议流程，不得直接入册)。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    kind: ConceptKind
    definition: str = ""
    params: tuple[ProposedParam, ...] = ()
    evidence: str = ""


class CompileDraft(BaseModel):
    """一次编译的完整草稿。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    norms: tuple[DraftNorm, ...] = ()
    new_concepts: tuple[NewConcept, ...] = ()


_DRAFT_SCHEMA: dict[str, Any] | None = None
_DRAFT_SCHEMA_LOCK = threading.Lock()


def draft_json_schema() -> dict[str, Any]:
    """给模型的受约束输出 Schema。

    **只生成一次**: pydantic 2.10 的 ``model_json_schema()`` 并发调用会在
    native 层段错误 (E3 臂多线程编译时复现: faulthandler 显示崩在
    ``pydantic/json_schema.py`` 的 ``generate_inner``)。Schema 本身是常量,
    生成一次后缓存即可, 既避开这个崩溃也省掉每次调用的开销。

    返回的是**深拷贝**: 调用方可能改写 schema (例如裁剪 $defs), 共享同一个
    dict 会造成跨线程污染。
    """
    global _DRAFT_SCHEMA
    if _DRAFT_SCHEMA is None:
        with _DRAFT_SCHEMA_LOCK:
            if _DRAFT_SCHEMA is None:
                _DRAFT_SCHEMA = CompileDraft.model_json_schema()
    return copy.deepcopy(_DRAFT_SCHEMA)


_TICKS = chr(96) * 3
_JSON_FENCE = re.compile(re.escape(_TICKS) + r"(?:json)?\s*(.*?)" + re.escape(_TICKS), re.DOTALL)


def extract_json_object(text: str) -> dict[str, Any]:
    """从模型输出中取出 JSON 对象。

    先尝试直接解析；失败则去掉代码围栏；再失败则截取最外层花括号。
    解析失败抛 ValueError，由调用方记为 unknown，不得静默吞掉。
    """
    if not text or not text.strip():
        raise ValueError("empty model output")
    candidates: list[str] = []
    stripped = text.strip()
    candidates.append(stripped)
    m = _JSON_FENCE.search(text)
    if m:
        candidates.append(m.group(1).strip())
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        candidates.append(stripped[start : end + 1])
    last_err: Optional[Exception] = None
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception as exc:  # noqa: BLE001 - 记录后继续尝试下一种切法
            last_err = exc
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"model output is not a JSON object: {last_err}")
