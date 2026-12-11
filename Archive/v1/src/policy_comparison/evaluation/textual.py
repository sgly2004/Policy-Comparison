"""R5-02: 混合 oracle 配置的上游文本渲染 (Issue #6 / R5-02).

Issue #6 要求"全部输入来自同一冻结文本/事实/标注集"。冻结矩阵
(tests/fixtures/m5_matrix.py) 给出了 gold IR、背景事实与人工冻结的期望结果,
但没有条款原文 —— 自动 IR 一臂需要原文作为输入, 否则无法在"gold ontology +
auto IR"与"auto ontology + gold IR"之间做对照。

本模块把冻结矩阵的 typed AST **确定性地**渲染成中文条款原文:

* 渲染只依赖矩阵里的 AST 与概念名, 不含随机性, 同一次提交里逐字可复现;
* 原文由 gold IR 反向生成, 因此"gold IR"与"原文"在语义上严格同源,
  两个混合 oracle 配置拿到的输入完全一致, 对照才成立;
* 渲染结果本身不构成 gold: 自动组拿到的是**文本**, 必须自己把它编译回 IR,
  编译错误就在 IR 一臂记为失败, 不会被"文本是 gold IR 生成的"这件事掩盖。

**口径限制 (必须随结果一起披露)**: 文本由 gold IR 反向渲染, 因此
"auto IR"一臂测的是**编译管线是否能把语义正确地走通** (概念绑定、单位、
阈值方向、AND/OR、模态), 而不是自然语言的抗噪能力; 自然语言难度由 M2 的
真实条款与 R5-01 的真实数据承担。把本实验的 auto IR 分数当作"制度理解能力"
是错误的。

数值单位: 矩阵里的金额是 fen (1 万元 = 1000000 fen), 天数是 day。
"""
from __future__ import annotations

from typing import Optional, Sequence

from policy_comparison.schemas import Expr, Modality, Norm


#: fen -> 万元 的除数 (矩阵金额一律是整数万元)。
FEN_PER_WAN = 1_000_000

#: 模态 -> 中文情态动词。
MODALITY_TEXT = {
    Modality.OBLIGATION: "应当",
    Modality.PROHIBITION: "禁止",
    Modality.PERMISSION: "可以",
    Modality.CONSTITUTIVE: "视为",
}

#: 比较算子 -> 中文。
COMPARE_TEXT = {
    "eq": "等于",
    "lt": "低于",
    "le": "不超过",
    "gt": "高于",
    "ge": "不低于",
}


def _number(value, unit: Optional[str]) -> str:
    """把 AST 字面量渲染成中文数量词。"""
    if unit == "fen":
        if value % FEN_PER_WAN == 0:
            return f"{value // FEN_PER_WAN}万元"
        return f"{value}分"
    if unit == "day":
        return f"{value}日"
    if unit is None:
        return str(value)
    return f"{value}{unit}"


def concept_names(concepts) -> dict[str, str]:
    """概念表 -> {概念 id: 中文名}。"""
    return {cid: c.canonical_name for cid, c in concepts.items()}


def _is_bare_apply(expr: Expr) -> bool:
    """判断表达式是否只是"概念作用在项目变量上"。"""
    return expr.op == "apply" and all(a.op == "var" for a in expr.args)


def render_expr(expr: Optional[Expr], names: dict[str, str]) -> str:
    """把布尔/算术表达式渲染成中文片段。"""
    if expr is None:
        return ""
    op = expr.op
    if op == "literal":
        return _number(expr.value, expr.type.unit)
    if op == "var":
        return "该采购项目"
    if op == "apply":
        name = names.get(expr.symbol_id, expr.symbol_id)
        if not expr.args:
            return name
        if _is_bare_apply(expr):
            return name
        return name + "(" + "、".join(render_expr(a, names) for a in expr.args) + ")"
    if op == "not":
        return "并非" + render_expr(expr.args[0], names)
    if op == "and":
        return "且".join(render_expr(a, names) for a in expr.args)
    if op == "or":
        return "或".join(render_expr(a, names) for a in expr.args)
    if op == "implies":
        left = render_expr(expr.args[0], names)
        right = render_expr(expr.args[1], names)
        return f"只有在{left}的前提下才能{right}"
    if op in COMPARE_TEXT:
        left = render_expr(expr.args[0], names)
        right = render_expr(expr.args[1], names)
        return f"{left}{COMPARE_TEXT[op]}{right}"
    if op == "add":
        return "+".join(render_expr(a, names) for a in expr.args)
    if op == "sub":
        return "-".join(render_expr(a, names) for a in expr.args)
    return f"<{op}>"


def render_scope(expr: Optional[Expr], names: dict[str, str]) -> str:
    """作用域短语。"""
    if expr is None:
        return ""
    if _is_bare_apply(expr):
        name = names.get(expr.symbol_id, expr.symbol_id)
        if name.startswith("属于"):
            return "对于" + name + "的采购项目"
        return "在" + name + "的情形下"
    return "对于" + render_expr(expr, names) + "的采购项目"


def render_condition(expr: Optional[Expr], names: dict[str, str]) -> str:
    """条件短语。"""
    if expr is None:
        return ""
    if _is_bare_apply(expr):
        return "当" + names.get(expr.symbol_id, expr.symbol_id) + "时"
    return "当" + render_expr(expr, names) + "时"


def render_consequent(expr: Expr, names: dict[str, str]) -> str:
    """后果短语 (模态词在此处之前由调用方决定)。"""
    if expr.op == "implies":
        left = render_expr(expr.args[0], names)
        right = render_expr(expr.args[1], names)
        return f"只有在{left}的前提下才能{right}"
    return render_expr(expr, names)


def render_norm(norm: Norm, names: dict[str, str]) -> str:
    """把一条 typed Norm 渲染成一条中文条款原文。"""
    scope = render_scope(norm.scope, names)
    condition = render_condition(norm.condition, names)
    modal = MODALITY_TEXT.get(norm.modality, "应当")
    consequent = render_consequent(norm.consequent, names)

    parts = [p for p in (scope, condition) if p]
    head = ("，".join(parts) + "，") if parts else ""
    body = head + modal + consequent
    for exc in norm.exceptions:
        body += "，但" + render_expr(exc.condition, names) + "的情形除外"
    if norm.carrier is not None and norm.carrier.concept_id:
        carrier = names.get(norm.carrier.concept_id, norm.carrier.concept_id)
        body += "，该要求" + carrier
    if norm.unresolved:
        body += "（" + "、".join(u.reason for u in norm.unresolved) + "）"
    return body + "。"


def render_norms(norms: Sequence[Norm], names: dict[str, str]) -> tuple[str, ...]:
    """渲染一组条款原文。"""
    return tuple(render_norm(n, names) for n in norms)

