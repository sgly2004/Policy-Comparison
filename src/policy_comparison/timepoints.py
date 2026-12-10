"""时间点语义 (Doc/02): 有界时间点与时长。

Doc/02 的受限片段包含"有界时间点/时长", 但明确不假设未经定义的工作日历,
所以这里只支持:

* 整日时间点: ISO 日期 (YYYY-MM-DD), 没有时刻、时区与工作日历;
* 规范编码: 自 1970-01-01 起的整数天 —— Z3 与 Lean 两端必须用同一编码,
  否则同一个查询在两端会得到不同的反例;
* 时间点减时间点 = 整日时长;
* 时间点加减整日时长 = 时间点。

月/年时长与时间点相减相加是日历依赖的, 必须报 unsupported, 不得自行折算。
"""
from __future__ import annotations

from datetime import date
from typing import Optional

from .schemas import ExprTypeKind, ValueType

#: 时间点编码的基准日 (day 0)
EPOCH = date(1970, 1, 1)

#: 时间点的单位: 整日
TIME_POINT_UNIT = "day"

#: 只有整日时长能与时间点做加减 (月/年是日历依赖的)
SUPPORTED_TIME_UNITS = ("day",)


class TimePointError(ValueError):
    """时间点字面量不合法 (不是 ISO 日期)。"""


def parse_time_point(text: str) -> int:
    """把 ISO 日期解析成自 EPOCH 起的整数天。"""
    if not isinstance(text, str):
        raise TimePointError(f"time point must be an ISO date string, got {text!r}")
    try:
        parsed = date.fromisoformat(text)
    except ValueError as exc:
        raise TimePointError(f"{text!r} is not an ISO date (YYYY-MM-DD)") from exc
    return (parsed - EPOCH).days


def format_time_point(day: int) -> str:
    """整数天还原成 ISO 日期。"""
    return date.fromordinal(EPOCH.toordinal() + int(day)).isoformat()


def time_point_type() -> ValueType:
    """时间点的值类型。"""
    return ValueType(kind=ExprTypeKind.TIME_POINT, unit=TIME_POINT_UNIT)


def duration_type(unit: str = "day") -> ValueType:
    """时长的值类型。"""
    return ValueType(kind=ExprTypeKind.DURATION, unit=unit)


def arithmetic_result_type(
    op: str,
    left: ValueType,
    right: ValueType,
) -> Optional[ValueType]:
    """加减运算的结果类型; 不在支持片段内时返回 None。

    规则 (三处共用: M0 校验、编译器、求值器):

    * 数值 +/- 数值 -> 同类型同单位;
    * 时间点 - 时间点 -> 整日时长;
    * 时间点 +/- 整日时长 -> 时间点;
    * 其余 (含月/年时长与时间点混算) -> 不支持, 不得自行折算。
    """
    numeric = (ExprTypeKind.INT, ExprTypeKind.RATIONAL)
    if left.kind in numeric and right.kind in numeric:
        if left.unit != right.unit:
            return None
        return ValueType(kind=left.kind, unit=left.unit)
    if left.kind is ExprTypeKind.TIME_POINT:
        if op == "sub" and right.kind is ExprTypeKind.TIME_POINT:
            return duration_type(TIME_POINT_UNIT)
        if right.kind is ExprTypeKind.DURATION and right.unit in SUPPORTED_TIME_UNITS:
            return time_point_type()
    return None
