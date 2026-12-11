"""M2 gold Item 汇总 (Issue #3 / M2-04).

两组合成条款合并为冻结的 gold 集合：按文档/概念族分组，覆盖多义务、OR、
only-if、否定、例外、许可、时间、引用、开放纹理等现象。
"""
from __future__ import annotations

from tests.fixtures.m2_gold import GoldCase, GoldItem
from tests.fixtures.m2_gold_items_a import ITEMS_A
from tests.fixtures.m2_gold_items_b import ITEMS_B

GOLD_ITEMS: tuple[GoldItem, ...] = ITEMS_A + ITEMS_B

GOLD_CASES: tuple[GoldCase, ...] = tuple(
    case for item in GOLD_ITEMS for case in item.cases
)

__all__ = ["GOLD_ITEMS", "GOLD_CASES"]
