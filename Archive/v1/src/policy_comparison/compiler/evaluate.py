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

from ..schemas import Expr, ExprTypeKind, Modality, Norm
from ..timepoints import parse_time_point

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


def align_binders(norm: Norm, bindings: dict[str, str]) -> dict[str, str]:
    """把行为案例的 binder->实体映射对齐到一条编译结果的 binder 变量名上。

    行为案例里的 binder 名 ("p") 是人工标注时的内部标识，编译结果的 binder 名
    ("x") 由编译器自定；二者指向同一个实体实例 ("P1")。评测必须按实体实例
    接地，不能要求模型复现标注里的变量名，否则命名差异会被误判成语义错误
    (事实取不到 -> 未知 -> 行为案例全部判不中)。

    对齐规则 (确定性，按优先级):

    1. 同名命中：编译结果的 binder 名与案例 binder 名相同，直接沿用；
    2. 顺序配对：第 i 个编译 binder 对应第 i 个未命中案例 binder 的实体键；
    3. 数量不等时只配对前 min(len) 个，其余 binder 保持未绑定 -> 求值为未知，
       不会被伪造成命中。
    """
    if not bindings:
        return {}
    aligned: dict[str, str] = {}
    used: set[str] = set()
    for binder in norm.binders:
        if binder.name in bindings:
            aligned[binder.name] = bindings[binder.name]
            used.add(binder.name)
    spare = [(name, entity) for name, entity in bindings.items() if name not in used]
    spare_iter = iter(spare)
    for binder in norm.binders:
        if binder.name in aligned:
            continue
        nxt = next(spare_iter, None)
        if nxt is None:
            break
        aligned[binder.name] = nxt[1]
    return aligned


def ground_case(
    norm: Norm,
    values: dict[str, dict[str, Any]],
    bindings: dict[str, str],
    symbol_alias: Optional[dict[str, str]] = None,
) -> FactBase:
    """为一个行为案例构建与该规范对齐的接地事实集合。

    * binder 变量名按 align_binders 对齐到案例的实体实例；
    * symbol_alias 把编译结果里的概念符号映射到事实集合使用的符号
      (自由抽取组的概念名不在共享词表里，需要先做词表对齐才能接地)。
    """
    facts = dict(values)
    if symbol_alias:
        # symbol_alias: 编译结果的符号 -> 事实集合使用的符号。
        # 自由抽取组的 AST 用提议 id (prop_xxx), 事实集合用共享词表 id,
        # 所以要把事实按别名再挂一份到提议 id 上, AST 才能取到值。
        for symbol, target in symbol_alias.items():
            rows = values.get(target)
            if rows is not None:
                facts[symbol] = rows
    return FactBase.build(facts, align_binders(norm, bindings))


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
        if expr.type.kind is ExprTypeKind.TIME_POINT:
            # 时间点按共享编码取整日序号, 与两端求解器一致
            return parse_time_point(expr.value)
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
