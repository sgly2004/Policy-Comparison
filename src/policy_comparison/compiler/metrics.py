"""M2 评估指标 (Issue #3 / M2-04).

四类指标，全部报告分子/分母：

* 关键槽 P/R/F1  -- 把 typed AST 确定性地投影成关键槽集合，与人工 gold
  标注比较，微平均。投影规则只依赖 AST 结构，不做原文子串匹配。
* 行为一致率    -- 用 evaluate.py 实际执行 gold 行为案例。
* 关键遗漏/幻觉 -- 漏掉的 gold 槽值 / 编造的符号与承接载体。
* unknown       -- 保留 unresolved 的规则数。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from ..schemas import Expr, ExprTypeKind, Norm
from .evaluate import FactBase, matches_kind, norm_status

#: 关键槽词表 (gold 标注与 AST 投影共用)
SLOT_NAMES = (
    "modality",
    "action",
    "scope_concept",
    "condition_concept",
    "proposition_concept",
    "threshold",
    "binder_type",
    "connective",
    "temporal",
    "carrier",
    "priority_ref",
)


def _apply_symbols(expr: Optional[Expr]) -> list[str]:
    if expr is None:
        return []
    out: list[str] = []
    if expr.op == "apply":
        out.append(expr.symbol_id)
    for a in getattr(expr, "args", ()) or ():
        if hasattr(a, "op"):
            out.extend(_apply_symbols(a))
    return out


def _numeric_literals(expr: Optional[Expr]) -> list[tuple[Any, Optional[str]]]:
    if expr is None:
        return []
    out: list[tuple[Any, Optional[str]]] = []
    if expr.op == "literal" and isinstance(expr.value, (int, float)) and not isinstance(expr.value, bool):
        out.append((expr.value, expr.type.unit))
    for a in getattr(expr, "args", ()) or ():
        if hasattr(a, "op"):
            out.extend(_numeric_literals(a))
    return out


def _shape(expr: Optional[Expr]) -> str:
    if expr is None:
        return "none"
    if expr.op in ("and", "or", "implies"):
        return expr.op
    return "single"


def slots_of(norm: Norm) -> dict[str, set[str]]:
    """把一条 typed Norm 投影成关键槽集合。"""
    slots: dict[str, set[str]] = {name: set() for name in SLOT_NAMES}
    slots["modality"].add(norm.modality.value)

    consequent_symbols = _apply_symbols(norm.consequent)
    if consequent_symbols:
        slots["action"].add(consequent_symbols[0])

    scope_symbols = _apply_symbols(norm.scope)
    slots["scope_concept"].update(scope_symbols)

    cond_symbols = _apply_symbols(norm.condition)
    for exc in norm.exceptions:
        cond_symbols.extend(_apply_symbols(exc.condition))
        cond_symbols.extend(_apply_symbols(exc.authorization))
    slots["condition_concept"].update(cond_symbols)

    # 命题概念: 规范整体涉及的谓词/属性。含蕴含结论的符号，
    # 这样"只有 A 才 B"无论编码在 condition 还是 consequent 都能对齐。
    prop_symbols = list(scope_symbols) + list(cond_symbols) + consequent_symbols
    slots["proposition_concept"].update(prop_symbols)

    for value, unit in _numeric_literals(norm.condition) + _numeric_literals(norm.scope):
        slots["threshold"].add(f"{value}{unit or ''}")
    for value, unit in _numeric_literals(norm.consequent):
        slots["threshold"].add(f"{value}{unit or ''}")

    for b in norm.binders:
        slots["binder_type"].add(b.concept_id or b.type.kind.value)

    # 连接词形状: 优先看 condition；没有 condition 时看结论的连接形状
    # ("只有 A 才 B" 编码为 implies 结论，"A 或 B" 可编码为 or 结论)。
    shape_source = norm.condition
    if shape_source is None and norm.consequent.op in ("and", "or", "implies"):
        shape_source = norm.consequent
    slots["connective"].add(_shape(shape_source))

    for value, unit in _numeric_literals(norm.condition):
        if unit in ("day", "month", "year"):
            slots["temporal"].add(f"{value}{unit}")

    if norm.carrier is not None and norm.carrier.concept_id:
        slots["carrier"].add(norm.carrier.concept_id)

    for ref in norm.priority_refs:
        slots["priority_ref"].add(ref)
    return slots


@dataclass
class SlotScore:
    matched: int = 0
    predicted: int = 0
    gold: int = 0

    @property
    def precision(self) -> float:
        return self.matched / self.predicted if self.predicted else 0.0

    @property
    def recall(self) -> float:
        return self.matched / self.gold if self.gold else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def merge(self, other: "SlotScore") -> "SlotScore":
        return SlotScore(
            matched=self.matched + other.matched,
            predicted=self.predicted + other.predicted,
            gold=self.gold + other.gold,
        )


def score_slots(gold: dict[str, set[str]], pred: dict[str, set[str]]) -> SlotScore:
    """比较一组关键槽。空槽不计入分母。"""
    score = SlotScore()
    for name in SLOT_NAMES:
        g = set(gold.get(name, set()))
        p = set(pred.get(name, set()))
        if not g and not p:
            continue
        score.gold += len(g)
        score.predicted += len(p)
        score.matched += len(g & p)
    return score


@dataclass
class BehaviorOutcome:
    case_id: str
    item_id: str
    expected: str
    actual: str
    matched: bool
    detail: str = ""


def evaluate_behavior_case(
    norm: Norm,
    facts: FactBase,
    expected_kind: str,
    case_id: str,
    item_id: str,
) -> BehaviorOutcome:
    """执行一个行为案例。"""
    status = norm_status(norm, facts)
    matched = matches_kind(status, expected_kind)
    actual = _kind_of(status)
    return BehaviorOutcome(
        case_id=case_id,
        item_id=item_id,
        expected=expected_kind,
        actual=actual,
        matched=matched,
        detail=status.reason,
    )


def _kind_of(status) -> str:
    if status.violated is True:
        return "violation"
    if status.satisfied is True:
        return "satisfaction"
    if status.active is False:
        return "inactive"
    return "unknown"


@dataclass
class ItemMetrics:
    item_id: str
    slot: SlotScore = field(default_factory=SlotScore)
    behavior_total: int = 0
    behavior_matched: int = 0
    hallucinated_symbols: list[str] = field(default_factory=list)
    missed_slots: list[str] = field(default_factory=list)
    unknown_rules: int = 0
    rules_total: int = 0
    rejected_rules: int = 0


@dataclass
class GroupMetrics:
    """一组编译结果的整体指标 (报告全分母)。"""

    group: str = ""
    items: int = 0
    slot: SlotScore = field(default_factory=SlotScore)
    behavior_total: int = 0
    behavior_matched: int = 0
    rules_total: int = 0
    rules_accepted: int = 0
    rules_with_unresolved: int = 0
    hallucination_total: int = 0
    items_with_hallucination: int = 0
    items_with_omission: int = 0
    compilable_total: int = 0
    compilable_ok: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    elapsed_ms: float = 0.0

    @property
    def slot_precision(self) -> float:
        return self.slot.precision

    @property
    def slot_recall(self) -> float:
        return self.slot.recall

    @property
    def slot_f1(self) -> float:
        return self.slot.f1

    @property
    def behavior_rate(self) -> float:
        return self.behavior_matched / self.behavior_total if self.behavior_total else 0.0

    @property
    def acceptance_rate(self) -> float:
        return self.rules_accepted / self.rules_total if self.rules_total else 0.0

    @property
    def compilable_rate(self) -> float:
        return self.compilable_ok / self.compilable_total if self.compilable_total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "items": self.items,
            "slot_matched": self.slot.matched,
            "slot_predicted": self.slot.predicted,
            "slot_gold": self.slot.gold,
            "slot_precision": round(self.slot.precision, 4),
            "slot_recall": round(self.slot.recall, 4),
            "slot_f1": round(self.slot.f1, 4),
            "behavior_matched": self.behavior_matched,
            "behavior_total": self.behavior_total,
            "behavior_rate": round(self.behavior_rate, 4),
            "rules_total": self.rules_total,
            "rules_accepted": self.rules_accepted,
            "acceptance_rate": round(self.acceptance_rate, 4),
            "rules_with_unresolved": self.rules_with_unresolved,
            "hallucination_total": self.hallucination_total,
            "items_with_hallucination": self.items_with_hallucination,
            "items_with_omission": self.items_with_omission,
            "compilable_total": self.compilable_total,
            "compilable_ok": self.compilable_ok,
            "compilable_rate": round(self.compilable_rate, 4),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }
