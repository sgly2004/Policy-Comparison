"""typed AST 的接地求值器 (Issue #3).

行为案例必须能被实际执行，而不是靠文本比对。该模块对 M0 的 typed AST
做三值求值 (真/假/未知)：

* 事实缺失 -> 未知。absence of evidence 不是 evidence of absence；
* 事实 -> 具体取值，按概念符号 + 实体键索引；
* 规范状态 -> active / satisfied / violated 三态。

Doc/02 的 active = scope AND condition AND NOT exception，这里直接实现。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from ..schemas import Expr, Modality, Norm

TRUE = True
FALSE = False
UNKNOWN = None


@dataclass(frozen=True)
class FactBase:
    """接地事实集合。

    values: 概念符号 -> 实体键 -> 取值
    binders: binder 名 -> 实体键
    """

    values: dict[str, dict[str, Any]]
    binders: dict[str, str]

    @staticmethod
    def build(values: dict[str, dict[str, Any]], binders: dict[str, str]) -> "FactBase":
        return FactBase(values=values, binders=binders)

    def key_for(self, symbol: str, args: tuple[Any, ...]) -> Optional[str]:
        row = self.values.get(symbol)
        if row is None:
            return None
        if not args:
            return ""
        return "|".join(str(a) for a in args)


@dataclass(frozen=True)
class NormStatus:
    """一条规范在给定事实下的状态。"""

    active: Optional[bool]
    satisfied: Optional[bool]
    violated: Optional[bool]
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "satisfied": self.satisfied,
            "violated": self.violated,
            "reason": self.reason,
        }


def _and(values: list[Optional[bool]]) -> Optional[bool]:
    if any(v is False for v in values):
        return False
    if any(v is None for v in values):
        return None
    return True


def _or(values: list[Optional[bool]]) -> Optional[bool]:
    if any(v is True for v in values):
        return True
    if any(v is None for v in values):
        return None
    return False


def _not(value: Optional[bool]) -> Optional[bool]:
    if value is None:
        return None
    return not value


def evaluate(expr: Expr, facts: FactBase) -> Any:
    """求值一棵表达式。布尔节点返回 True/False/None；算术节点返回数值。"""
    op = expr.op
    if op == "literal":
        return expr.value
    if op == "var":
        return facts.binders.get(expr.name)
    if op == "apply":
        args = tuple(evaluate(a, facts) for a in expr.args)
        if any(a is None for a in args):
            return None
        key = facts.key_for(expr.symbol_id, args)
        if key is None:
            return None
        row = facts.values.get(expr.symbol_id, {})
        if key not in row:
            return None
        return row[key]
    if op == "not":
        return _not(evaluate(expr.args[0], facts))
    if op == "and":
        return _and([evaluate(a, facts) for a in expr.args])
    if op == "or":
        return _or([evaluate(a, facts) for a in expr.args])
    if op == "implies":
        left = evaluate(expr.args[0], facts)
        right = evaluate(expr.args[1], facts)
        if left is False:
            return True
        if left is None or right is None:
            return None
        return right
    if op in ("eq", "lt", "le", "gt", "ge"):
        left = evaluate(expr.args[0], facts)
        right = evaluate(expr.args[1], facts)
        if left is None or right is None:
            return None
        if op == "eq":
            return left == right
        if op == "lt":
            return left < right
        if op == "le":
            return left <= right
        if op == "gt":
            return left > right
        if op == "ge":
            return left >= right
        return None
    if op in ("add", "sub"):
        vals = [evaluate(a, facts) for a in expr.args]
        if any(v is None for v in vals):
            return None
        if op == "add":
            return sum(vals)
        result = vals[0]
        for v in vals[1:]:
            result = result - v
        return result
    if op == "mul_const":
        left = evaluate(expr.args[0], facts)
        right = evaluate(expr.args[1], facts)
        if left is None or right is None:
            return None
        return left * right
    return None


def eval_bool(expr: Optional[Expr], facts: FactBase) -> Optional[bool]:
    if expr is None:
        return True
    value = evaluate(expr, facts)
    if value is None:
        return None
    return bool(value)


def norm_status(norm: Norm, facts: FactBase) -> NormStatus:
    """按 Doc/02 的 active 定义计算规范状态。"""
    scope = eval_bool(norm.scope, facts)
    condition = eval_bool(norm.condition, facts)
    active = _and([scope, condition])
    if active is not None and active:
        for exc in norm.exceptions:
            exc_active = eval_bool(exc.condition, facts)
            if exc_active is True:
                active = False
                break
            if exc_active is None:
                active = None
                break
    if active is not True:
        return NormStatus(active=active, satisfied=None, violated=None, reason="规范未激活或激活状态未知")
    consequent = eval_bool(norm.consequent, facts)
    if norm.modality is Modality.OBLIGATION:
        satisfied = consequent
        violated = None if consequent is None else (not consequent)
    elif norm.modality is Modality.PROHIBITION:
        violated = consequent
        satisfied = None if consequent is None else (not consequent)
    elif norm.modality is Modality.PERMISSION:
        satisfied = consequent
        violated = None
    else:  # constitutive
        satisfied = consequent
        violated = None if consequent is None else (not consequent)
    return NormStatus(active=active, satisfied=satisfied, violated=violated)


def matches_kind(status: NormStatus, kind: str) -> bool:
    """行为案例的期望类型与实际状态是否一致。"""
    if kind == "violation":
        return status.violated is True
    if kind == "satisfaction":
        return status.satisfied is True
    if kind == "inactive":
        return status.active is False
    if kind == "unknown":
        return status.active is None or status.satisfied is None or status.violated is None
    return False
