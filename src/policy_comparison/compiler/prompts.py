"""固定版本的编译 / 审查提示词 (Issue #3).

提示词版本进入 IR 版本号与实验记录，任何改动都必须换版本号，否则实验
不可复现。提示词要求模型输出受约束 JSON，并且：

* 每个语义成分都必须带原文引文 (逐字可查)；
* 受约束模式下只能使用候选概念表中的 id；
* 不确定的部分必须进 unresolved，不得静默丢弃。
"""
from __future__ import annotations

import json
from typing import Optional, Sequence

from ..schemas import Concept, Item

COMPILER_PROMPT_VERSION = "m2-compile-v1"
REVIEWER_PROMPT_VERSION = "m2-review-v1"

#: 第二轮提示词版本: 上下文 (章节作用域 / 定义 / 跨制度引用) 与逐概念候选
#: 绑定进入提示词, 候选表由 Mention-Level Retrieval 给出。
COMPILER_PROMPT_VERSION_V2 = "m2-compile-v2"

_COMMON_RULES = """【通用规则】
1. 只输出一个 JSON 对象，不要输出任何解释文字。
2. 每一条规范是一个 draft；一条中文条款可能有多条规范（多个义务、例外、许可），必须拆开；但"或"连接的结论必须保留在同一条规范内，不得拆成多条义务。
3. 每个 atom 的 evidence 必须是给定原文中**逐字连续**的片段（不得改写、不得省略、不得跨段落拼接）。找不到合适引文时，把该部分放进 unresolved。
4. 数值必须写清单位（"元"/"万元"/"天"/"个月"/"%"）；金额若条款未写单位，按上下文最保守的单位填并放入 unresolved。
5. 无法精确表达的内容（开放式裁量、未定义概念、未定义日历、"原则上"等）必须写入该规范的 unresolved 数组，不得自行弱化或删除。
6. 不得创造原文没有的概念；概念 id 只能来自候选概念表（受约束模式）。
"""

_MODALITY_RULES = """【模态映射】
- 应当/必须/须/应 -> obligation
- 不得/禁止/严禁/不准 -> prohibition（consequent 直接写被禁止的行为，不要再加一层否定）
- 可以/允许/有权 -> permission
- 是/属于/构成/即为/定义 -> constitutive
"""

_SEMANTIC_RULES = """【语义要点】
- "只有 A 才 B" -> B 蕴含 A（用 implies）
- "除 X 外" / "除非 X" -> 写成 exception，condition 写 X
- "A 且 B" -> and；"A 或 B" -> or
- 时间条件写成 duration 单位比较（天/月/年），不要自行换算
- 阈值写成 compare（gt/ge/lt/le/eq）加上单位
- 引用其他条款时把引用写进 priority_refs，并在 evidence 中引用被引用条款的原话
- 指定承接载体（由某内规/制度承接）时填 carrier_concept 与 carrier_evidence
"""

_COMPILE_SYSTEM = (
    "你是制度条文编译器。把中文制度条款转成受约束的结构化草稿。"
    + _COMMON_RULES
    + _MODALITY_RULES
    + _SEMANTIC_RULES
)

_REVIEW_SYSTEM = """你是独立审查员，与编译器相互独立。你要做**双向**审查，并给出行为案例。

【方向一 原文 -> AST】找出 AST 遗漏的原文语义：
- 漏掉的触发条件、阈值、时间限制、例外、限定词；
- 漏掉的并列义务；
- 模态判断错误（应/不得/可以混淆）；
- 作用域漂移：把只适用于某类主体的规则套用到全部主体。

【方向二 AST -> 原文】找出 AST 中原文没有的内容：
- 幻觉符号：AST 使用了原文没有的概念；
- 数值幻觉：阈值/时间与原文不符；
- 结论漂移：结论比原文更强或更弱。

【行为案例】对每个关键条件给出正例与反例：
- positive：应当满足规则的情形，expected="satisfaction"
- negative：违反规则的情形，expected="violation"
- inactive：不适用该规则的情形，expected="inactive"
案例必须可以由事实直接判定：给出 binder 到实体的映射，以及每个概念符号在实体上的取值。

【修订】只允许用下列 patch 操作修改草稿，不得整段重写：
{"op":"add_condition","draft_id":"...","condition":{...}}
{"op":"set_condition","draft_id":"...","condition":{...}}
{"op":"set_scope","draft_id":"...","scope":{...}}
{"op":"add_exception","draft_id":"...","exception":{"id":"...","condition":{...},"covers":[...]}}
{"op":"remove_exception","draft_id":"...","exception_id":"..."}
{"op":"set_modality","draft_id":"...","modality":"obligation"}
{"op":"set_consequent","draft_id":"...","consequent":{...}}
{"op":"reject","draft_id":"...","reason":"..."}
"""


def _candidates_block(candidates: Sequence[Concept]) -> str:
    if not candidates:
        return ""
    lines = ["【候选概念表（只能用这里的 id）】"]
    for c in candidates:
        sig = ""
        if c.signature is not None:
            params = ", ".join(
                f"{p.name}:{p.type.kind.value}{'/' + p.type.unit if p.type.unit else ''}"
                for p in c.signature.params
            )
            sig = f"  参数({params}) -> {c.signature.returns.kind.value}"
        alias = ("  别名:" + "/".join(c.aliases)) if c.aliases else ""
        lines.append(f"- id={c.id}  名称={c.canonical_name}  类型={c.kind.value}{alias}{sig}")
        if c.definition:
            lines.append(f"  定义：{c.definition}")
    return "\n".join(lines) + "\n"


def build_compiler_prompt(
    item: Item,
    contexts: Optional[Sequence[str]] = None,
    candidates: Sequence[Concept] = (),
    schema: Optional[dict] = None,
) -> tuple[str, str]:
    """构造编译提示词，返回 (system, user)。"""
    system = _COMPILE_SYSTEM
    parts: list[str] = []
    parts.append(f"【条款】id={item.id}")
    if item.article_path:
        parts.append("【章节路径】" + " / ".join(item.article_path))
    if item.scope_hint or item.scope_facets:
        scope = item.scope_hint or ""
        if item.scope_facets:
            scope = (scope + " | " if scope else "") + "; ".join(item.scope_facets)
        parts.append(f"【适用范围线索】{scope}")
    if item.references:
        parts.append("【引用】" + "; ".join(item.references))
    if contexts:
        parts.append("【上下文（章节/定义/被引用条款）】")
        for i, c in enumerate(contexts):
            parts.append(f"-- 上下文{i + 1} --\n{c}")
    parts.append("【原文】\n" + item.text)
    if candidates:
        parts.append(_candidates_block(candidates))
    else:
        parts.append(
            "【候选概念表】(空) 自由抽取模式：概念名由你给出，"
            "但凡是新概念必须放进 new_concepts 并给出参数签名，不得直接臆造 id。"
        )
    parts.append("【输出 Schema】")
    parts.append(json.dumps(schema or {}, ensure_ascii=False))
    parts.append("【输出】严格按 Schema 输出 JSON。")
    return system, "\n".join(parts)


def _bindings_block(bindings: Sequence[str]) -> str:
    """逐概念候选绑定块。"""
    if not bindings:
        return ""
    lines = ["【逐概念候选绑定（检索器给出的逐词召回结果，可参考但以原文为准）】"]
    lines.extend(bindings)
    return "\n".join(lines) + "\n"


def build_compiler_prompt_v2(
    item: Item,
    contexts: Optional[Sequence[str]] = None,
    candidates: Sequence[Concept] = (),
    bindings: Sequence[str] = (),
    hints: Optional[Sequence[str]] = None,
    schema: Optional[dict] = None,
) -> tuple[str, str]:
    """第二版编译提示词: 上下文与逐概念候选绑定都进入提示词。

    与 v1 的差别只有两处, 其余完全一致, 以便对比:
    1. 上下文块 (章节作用域 / 定义 / 被引用条款) 明确要求被使用;
    2. 逐概念候选绑定块给出每个提及的候选概念与绑定结论。
    """
    system = _COMPILE_SYSTEM
    parts: list[str] = []
    parts.append(f"【条款】id={item.id}")
    if item.article_path:
        parts.append("【章节路径】" + " / ".join(item.article_path))
    if item.scope_hint or item.scope_facets:
        scope = item.scope_hint or ""
        if item.scope_facets:
            scope = (scope + " | " if scope else "") + "; ".join(item.scope_facets)
        parts.append("【适用范围线索】" + scope)
    if item.references:
        parts.append("【引用】" + "; ".join(item.references))
    if contexts:
        parts.append(
            "【上下文（章节/定义/被引用条款）】"
            "上下文用于确定适用范围、术语含义与被引条款的要求，"
            "不得忽略上下文中的定义与适用范围。"
        )
        for i, c in enumerate(contexts):
            parts.append(f"-- 上下文{i + 1} --\n{c}")
    parts.append("【原文】\n" + item.text)
    if candidates:
        parts.append(_candidates_block(candidates))
    else:
        parts.append(
            "【候选概念表】(空) 自由抽取模式：概念名由你给出，"
            "但凡是新概念必须放进 new_concepts 并给出参数签名，不得直接臆造 id。"
        )
    binding_block = _bindings_block(bindings)
    if binding_block:
        parts.append(binding_block.rstrip("\n"))
    for hint in hints or ():
        parts.append(hint)
    parts.append("【输出 Schema】")
    parts.append(json.dumps(schema or {}, ensure_ascii=False))
    parts.append("【输出】严格按 Schema 输出 JSON。")
    return system, "\n".join(parts)


def build_reviewer_prompt(
    item: Item,
    rendered_rules: str,
    candidates: Sequence[Concept] = (),
    schema: Optional[dict] = None,
) -> tuple[str, str]:
    """构造独立审查提示词，返回 (system, user)。"""
    parts: list[str] = []
    parts.append(f"【待审条款】id={item.id}")
    if item.article_path:
        parts.append("【章节路径】" + " / ".join(item.article_path))
    parts.append("【原文】\n" + item.text)
    parts.append("【编译器产出的 AST（已通过类型与来源校验）】\n" + rendered_rules)
    if candidates:
        parts.append(_candidates_block(candidates))
    parts.append("【输出 Schema】")
    parts.append(json.dumps(schema or {}, ensure_ascii=False))
    parts.append("【输出】严格按 Schema 输出 JSON，verdict 只能取 accept/revise/reject。")
    return _REVIEW_SYSTEM, "\n".join(parts)
