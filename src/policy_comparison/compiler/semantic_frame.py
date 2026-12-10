"""Stage 1: 语义框架 (Issue #3, R2-03 / E6).

语义框架不是最终结果, 它是"从原文到 typed AST"之间的中间结构:

* 一条条款拆成若干条**义务** (多义务必须拆开, "或"必须保留在同一条里);
* 每条义务保留 模态 / 适用范围 / 条件树 / 结论 / 例外 / 优先级;
* 条件树保留逻辑结构 (且 / 或 / 非 / 若…则…), 不是一句自然语言;
* 每个语义成分都带**逐字可查**的原文引文与 mention 表层形式与 span;
* 无法精确表达的部分进 unresolved, 不允许静默弱化。

Stage 1 不要求全局符号: 概念绑定是 Stage 2 的事。
"""
from __future__ import annotations

import json
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, ConfigDict, field_validator

from ..schemas import Item, Modality

#: 框架里语义成分的角色
MENTION_ROLES = (
    "scope",
    "condition",
    "consequent",
    "exception",
    "subject",
    "object",
    "event",
    "threshold",
)


class FrameAtom(BaseModel):
    """语义树的一个节点。

    text 节点是语言层面的语义成分 ("采购金额超过200万元"), 其余节点保留
    逻辑结构。Stage 3 把它们变成 typed AST。
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["text", "and", "or", "not", "implies"]
    text: str = ""
    args: tuple["FrameAtom", ...] = ()
    left: Optional["FrameAtom"] = None
    right: Optional["FrameAtom"] = None
    arg: Optional["FrameAtom"] = None
    evidence: str = ""

    def leaves(self) -> list["FrameAtom"]:
        out: list[FrameAtom] = []
        if self.kind == "text":
            out.append(self)
            return out
        if self.arg is not None:
            out.extend(self.arg.leaves())
        if self.left is not None:
            out.extend(self.left.leaves())
        if self.right is not None:
            out.extend(self.right.leaves())
        for child in self.args:
            out.extend(child.leaves())
        return out

    def render(self) -> str:
        if self.kind == "text":
            return self.text
        if self.kind == "and":
            return " 且 ".join(a.render() for a in self.args)
        if self.kind == "or":
            return " 或 ".join(a.render() for a in self.args)
        if self.kind == "not":
            return "非(" + (self.arg.render() if self.arg else "") + ")"
        if self.kind == "implies":
            left = self.left.render() if self.left else ""
            right = self.right.render() if self.right else ""
            return "若" + left + "则" + right
        return ""

    def to_dict(self) -> dict:
        out: dict[str, Any] = {"kind": self.kind}
        if self.text:
            out["text"] = self.text
        if self.args:
            out["args"] = [a.to_dict() for a in self.args]
        if self.left is not None:
            out["left"] = self.left.to_dict()
        if self.right is not None:
            out["right"] = self.right.to_dict()
        if self.arg is not None:
            out["arg"] = self.arg.to_dict()
        if self.evidence:
            out["evidence"] = self.evidence
        return out


FrameAtom.model_rebuild()


class FrameMention(BaseModel):
    """框架里的一个最小语义单元。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    surface: str
    start: int
    end: int
    role: str = "condition"
    evidence: str = ""

    @field_validator("role")
    @classmethod
    def _check_role(cls, value: str) -> str:
        if value not in MENTION_ROLES:
            raise ValueError("unknown mention role " + repr(value))
        return value


class FrameNorm(BaseModel):
    """框架里的一条义务。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    modality: Modality
    evidence: str
    scope: Optional[FrameAtom] = None
    condition: Optional[FrameAtom] = None
    consequent: FrameAtom
    exceptions: tuple[FrameAtom, ...] = ()
    priority_refs: tuple[str, ...] = ()
    mention_ids: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()

    def leaves(self) -> list[FrameAtom]:
        out: list[FrameAtom] = []
        if self.scope is not None:
            out.extend(self.scope.leaves())
        if self.condition is not None:
            out.extend(self.condition.leaves())
        out.extend(self.consequent.leaves())
        for exc in self.exceptions:
            out.extend(exc.leaves())
        return out


class SemanticFrame(BaseModel):
    """一条条款的语义框架。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    item_id: str
    norms: tuple[FrameNorm, ...] = ()
    mentions: tuple[FrameMention, ...] = ()
    unresolved: tuple[str, ...] = ()

    def mention(self, mention_id: str) -> Optional[FrameMention]:
        for mention in self.mentions:
            if mention.id == mention_id:
                return mention
        return None

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "norms": [n.model_dump(mode="json") for n in self.norms],
            "mentions": [m.model_dump(mode="json") for m in self.mentions],
            "unresolved": list(self.unresolved),
        }


def frame_json_schema() -> dict[str, Any]:
    """给模型的语义框架 JSON Schema。"""
    atom = {
        "type": "object",
        "required": ["kind"],
        "properties": {
            "kind": {"type": "string", "enum": ["text", "and", "or", "not", "implies"]},
            "text": {"type": "string"},
            "args": {"type": "array", "items": {"$ref": "#/$defs/atom"}},
            "left": {"$ref": "#/$defs/atom"},
            "right": {"$ref": "#/$defs/atom"},
            "arg": {"$ref": "#/$defs/atom"},
            "evidence": {"type": "string"},
        },
    }
    schema = {
        "$defs": {
            "atom": atom,
            "mention": {
                "type": "object",
                "required": ["id", "surface", "start", "end"],
                "properties": {
                    "id": {"type": "string"},
                    "surface": {"type": "string"},
                    "start": {"type": "integer"},
                    "end": {"type": "integer"},
                    "role": {"type": "string", "enum": list(MENTION_ROLES)},
                    "evidence": {"type": "string"},
                },
            },
            "norm": {
                "type": "object",
                "required": ["id", "modality", "evidence", "consequent"],
                "properties": {
                    "id": {"type": "string"},
                    "modality": {
                        "type": "string",
                        "enum": ["obligation", "prohibition", "permission", "constitutive"],
                    },
                    "evidence": {"type": "string"},
                    "scope": {"$ref": "#/$defs/atom"},
                    "condition": {"$ref": "#/$defs/atom"},
                    "consequent": {"$ref": "#/$defs/atom"},
                    "exceptions": {"type": "array", "items": {"$ref": "#/$defs/atom"}},
                    "priority_refs": {"type": "array", "items": {"type": "string"}},
                    "mention_ids": {"type": "array", "items": {"type": "string"}},
                    "unresolved": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "type": "object",
        "required": ["norms", "mentions"],
        "properties": {
            "norms": {"type": "array", "items": {"$ref": "#/$defs/norm"}},
            "mentions": {"type": "array", "items": {"$ref": "#/$defs/mention"}},
            "unresolved": {"type": "array", "items": {"type": "string"}},
        },
    }
    return schema


_FRAME_SYSTEM = """你是制度条文的语义分解器。把一条中文制度条款拆成**语义框架**。

要求:
1. 一条条款可能包含多个义务, 必须拆成多条 norm; 但"或"连接的结论必须保留在同一条 norm 内 (用 kind="or"), 不得拆成多条义务。
2. 每条 norm 必须给出: 模态、逐字可查的原文引文 (evidence)、适用范围 (scope)、条件树 (condition)、结论 (consequent)、例外 (exceptions)。
3. 条件树必须保留逻辑结构: 且 -> kind="and", 或 -> kind="or", 非 -> kind="not", 若…则… -> kind="implies"; 叶子节点用 kind="text" 写明语义成分原文。
4. 每个语义成分都要拆成 mention: 给出 id、表层形式 (surface)、在原文中的字符区间 (start/end, 左闭右开) 与角色 (role)。
5. 不得创造原文没有的语义; 无法精确表达的部分写进 norm 的 unresolved。
6. 不要给出概念 id, 不要给出 JSON AST: 这一步只做语义分解。
"""


def build_frame_prompt(
    item: Item,
    *,
    contexts: Optional[Sequence[str]] = None,
) -> tuple[str, str]:
    """构造语义框架的提示词。"""
    parts: list[str] = []
    parts.append("【条款】id=" + item.id)
    if item.article_path:
        parts.append("【章节路径】" + " / ".join(item.article_path))
    if contexts:
        parts.append("【上下文（章节/定义/被引用条款）】")
        for index, context in enumerate(contexts):
            parts.append("-- 上下文" + str(index + 1) + " --\n" + context)
    parts.append("【原文】\n" + item.text)
    parts.append("【输出 Schema】")
    parts.append(json.dumps(frame_json_schema(), ensure_ascii=False))
    parts.append("【输出】严格按 Schema 输出 JSON。")
    return _FRAME_SYSTEM, "\n".join(parts)


def parse_frame(item: Item, payload: dict[str, Any]) -> SemanticFrame:
    """解析并校验模型给出的语义框架。

    校验点: mention 的 span 必须逐字对应原文; 义务必须带引文; 引文必须落在
    原文里。校验不通过就抛出, 由调用方记为 unresolved。
    """
    frame = SemanticFrame.model_validate(
        {
            "item_id": item.id,
            "norms": payload.get("norms", []),
            "mentions": payload.get("mentions", []),
            "unresolved": payload.get("unresolved", []),
        }
    )
    problems: list[str] = []
    for mention in frame.mentions:
        if mention.start < 0 or mention.end > len(item.text) or mention.end <= mention.start:
            problems.append(
                "mention " + mention.id + " 的区间越界"
            )
            continue
        if item.text[mention.start : mention.end] != mention.surface:
            problems.append(
                "mention " + mention.id + " 的区间与表层形式不一致: "
                + repr(item.text[mention.start:mention.end]) + " != " + repr(mention.surface)
            )
    for norm in frame.norms:
        if not norm.evidence:
            problems.append("义务 " + norm.id + " 缺少原文引文")
        elif norm.evidence not in item.text:
            problems.append("义务 " + norm.id + " 的引文不在原文里")
    if problems:
        raise ValueError("; ".join(problems))
    return frame
