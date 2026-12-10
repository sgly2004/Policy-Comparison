"""typed AST 的可读渲染 (Issue #3).

审查器、CLI 与实验报告都需要把 AST 还原成可核对的文本。渲染是确定性的
结构展开，不做任何语义猜测。
"""
from __future__ import annotations

from ..schemas import Expr, Norm


def render_expr(expr: Expr) -> str:
    op = expr.op
    if op == "literal":
        unit = expr.type.unit or ""
        if isinstance(expr.value, bool):
            return "true" if expr.value else "false"
        return f"{expr.value}{unit}"
    if op == "var":
        return expr.name
    if op == "apply":
        args = ", ".join(render_expr(a) for a in expr.args)
        return f"{expr.symbol_id}({args})"
    if op == "not":
        return f"not({render_expr(expr.args[0])})"
    if op == "and":
        return " AND ".join(f"({render_expr(a)})" for a in expr.args)
    if op == "or":
        return " OR ".join(f"({render_expr(a)})" for a in expr.args)
    if op == "implies":
        return f"({render_expr(expr.args[0])} -> {render_expr(expr.args[1])})"
    if op in ("eq", "lt", "le", "gt", "ge"):
        return f"{render_expr(expr.args[0])} {op} {render_expr(expr.args[1])}"
    if op in ("add", "sub"):
        joiner = " + " if op == "add" else " - "
        return joiner.join(render_expr(a) for a in expr.args)
    if op == "mul_const":
        return f"{render_expr(expr.args[0])} * {render_expr(expr.args[1])}"
    return f"<{op}>"


def render_norm(norm: Norm) -> str:
    lines = [f"rule {norm.rule_id} [{norm.modality.value}]"]
    if norm.binders:
        binders = ", ".join(f"{b.name}:{b.type.kind.value}" for b in norm.binders)
        lines.append(f"  binders: {binders}")
    if norm.scope is not None:
        lines.append(f"  scope: {render_expr(norm.scope)}")
    if norm.condition is not None:
        lines.append(f"  condition: {render_expr(norm.condition)}")
    lines.append(f"  consequent: {render_expr(norm.consequent)}")
    for exc in norm.exceptions:
        lines.append(f"  exception {exc.id}: {render_expr(exc.condition)}")
    if norm.carrier is not None and norm.carrier.concept_id:
        lines.append(f"  carrier: {norm.carrier.concept_id}")
    if norm.unresolved:
        for u in norm.unresolved:
            lines.append(f"  unresolved: {u.reason} {u.detail or ''}".rstrip())
    return "\n".join(lines)
