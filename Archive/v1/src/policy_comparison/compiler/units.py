"""单位归一化 (Issue #3 / Doc/02).

金额统一到最小货币单位 (分)；时间保持日历单位 (天/月/年)，因为 Doc/02 明确
不假设未经定义的工作日历；百分比单独成单位。跨单位比较不做隐式换算，
一律交给上层标记 unresolved。
"""
from __future__ import annotations

from decimal import Decimal
from typing import Optional

from ..schemas import ExprTypeKind, ValueType

#: 货币单位 -> 分
_MONEY_SCALE: dict[str, Decimal] = {
    "fen": Decimal(1),
    "分": Decimal(1),
    "yuan": Decimal(100),
    "元": Decimal(100),
    "万元": Decimal(100) * 10000,
    "亿元": Decimal(100) * 100000000,
    "rmb": Decimal(100),
    "cny": Decimal(100),
}

#: 时间单位 -> 规范单位
_DURATION_UNITS = {"day": "day", "天": "day", "日": "day", "month": "month", "月": "month", "year": "year", "年": "year"}

#: 比例单位
_RATIO_UNITS = {"percent": "percent", "%": "percent", "百分比": "percent"}


def normalize_unit(raw: Optional[str]) -> tuple[Optional[str], ExprTypeKind]:
    """把原始单位串归一化，返回 (规范单位, 类型族)。

    未知单位返回 (None, UNKNOWN)，由调用方标记 unresolved。
    """
    if raw is None:
        return None, ExprTypeKind.UNKNOWN
    unit = raw.strip()
    if not unit:
        return None, ExprTypeKind.UNKNOWN
    if unit in _MONEY_SCALE:
        return "fen", ExprTypeKind.RATIONAL
    if unit in _DURATION_UNITS:
        return _DURATION_UNITS[unit], ExprTypeKind.DURATION
    if unit in _RATIO_UNITS:
        return "percent", ExprTypeKind.RATIONAL
    if unit in ("个", "次", "件", "项", "份", "count", "items"):
        return "count", ExprTypeKind.INT
    # 已规范单位
    if unit in ("fen",):
        return "fen", ExprTypeKind.RATIONAL
    if unit in ("day", "month", "year"):
        return unit, ExprTypeKind.DURATION
    if unit in ("percent",):
        return "percent", ExprTypeKind.RATIONAL
    if unit in ("count",):
        return "count", ExprTypeKind.INT
    return None, ExprTypeKind.UNKNOWN


def money_in_fen(value, raw_unit: str) -> Optional[int]:
    """把金额换算成分；raw_unit 未知时返回 None。"""
    scale = _MONEY_SCALE.get(raw_unit.strip())
    if scale is None:
        return None
    return int(Decimal(str(value)) * scale)


def value_type_for(unit: Optional[str], kind: ExprTypeKind) -> Optional[ValueType]:
    """构造 ValueType；无单位要求时返回 None。"""
    if kind is ExprTypeKind.UNKNOWN:
        return None
    if kind in (ExprTypeKind.RATIONAL, ExprTypeKind.DURATION):
        if not unit:
            return None
        return ValueType(kind=kind, unit=unit)
    return ValueType(kind=kind)
