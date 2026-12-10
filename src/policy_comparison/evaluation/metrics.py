"""M5 指标 (Issue #6 / M5-05).

全部指标报告分子/分母:

* 分类 P/R/F1 (按 disposition 分列, 含混淆矩阵)
* 误报减少率、真实问题保留率
* unknown 比例与自动覆盖率
* 证据回链率
* 全量与增量耗时
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from policy_comparison.schemas import Disposition

from .runner import QueryResult

#: 需要单独报告 P/R/F1 的类别
CLASSES = (
    Disposition.COVERED_IN_MODEL,
    Disposition.MODEL_GAP,
    Disposition.EXPLICIT_CONFLICT_CANDIDATE,
    Disposition.NOT_APPLICABLE,
    Disposition.INCONSISTENT,
    Disposition.UNKNOWN,
)


@dataclass
class ClassScore:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def to_dict(self) -> dict:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


@dataclass
class EvaluationReport:
    """一次评估的完整指标。"""

    group: str = ""
    total: int = 0
    matched: int = 0
    classes: dict[str, ClassScore] = field(default_factory=dict)
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)
    unknown_actual: int = 0
    unknown_expected: int = 0
    automatic_coverage: int = 0
    with_witness: int = 0
    evidence_total: int = 0
    evidence_backlinked: int = 0
    elapsed_ms: float = 0.0
    failures: list[dict] = field(default_factory=list)

    @property
    def agreement(self) -> float:
        return self.matched / self.total if self.total else 0.0

    @property
    def unknown_rate(self) -> float:
        return self.unknown_actual / self.total if self.total else 0.0

    @property
    def coverage_rate(self) -> float:
        return self.automatic_coverage / self.total if self.total else 0.0

    @property
    def backlink_rate(self) -> float:
        return self.evidence_backlinked / self.evidence_total if self.evidence_total else 0.0

    def to_dict(self) -> dict:
        return {
            "group": self.group,
            "total": self.total,
            "matched": self.matched,
            "agreement": round(self.agreement, 4),
            "unknown_actual": self.unknown_actual,
            "unknown_expected": self.unknown_expected,
            "unknown_rate": round(self.unknown_rate, 4),
            "automatic_coverage": self.automatic_coverage,
            "coverage_rate": round(self.coverage_rate, 4),
            "with_witness": self.with_witness,
            "evidence_total": self.evidence_total,
            "evidence_backlinked": self.evidence_backlinked,
            "backlink_rate": round(self.backlink_rate, 4),
            "elapsed_ms": round(self.elapsed_ms, 2),
            "classes": {k: v.to_dict() for k, v in self.classes.items()},
            "confusion": self.confusion,
            "failures": self.failures,
        }


def score_reports(
    results: Sequence[QueryResult],
    group: str = "",
) -> EvaluationReport:
    """把逐条判定结果汇总成指标报告。"""
    report = EvaluationReport(group=group, total=len(results))
    report.classes = {c.value: ClassScore() for c in CLASSES}

    for result in results:
        expected = result.expected.get("disposition")
        actual = result.outcome.disposition.value
        report.confusion.setdefault(expected or "unset", {})
        report.confusion[expected or "unset"][actual] = (
            report.confusion[expected or "unset"].get(actual, 0) + 1
        )
        if result.matches:
            report.matched += 1
        else:
            report.failures.append(result.to_dict())
        if actual == Disposition.UNKNOWN.value:
            report.unknown_actual += 1
        if expected == Disposition.UNKNOWN.value:
            report.unknown_expected += 1
        if actual != Disposition.UNKNOWN.value:
            report.automatic_coverage += 1
        if result.outcome.witness:
            report.with_witness += 1
        report.elapsed_ms += result.outcome.timing_ms

        for cls in CLASSES:
            score = report.classes[cls.value]
            if expected == cls.value and actual == cls.value:
                score.tp += 1
            elif expected != cls.value and actual == cls.value:
                score.fp += 1
            elif expected == cls.value and actual != cls.value:
                score.fn += 1
            else:
                score.tn += 1

    return report


def false_positive_reduction(
    baseline: Sequence[QueryResult],
    improved: Sequence[QueryResult],
) -> dict:
    """误报减少率: baseline 把不该报的问题报出来的数量 vs improved。"""
    def fp_count(results: Sequence[QueryResult]) -> int:
        count = 0
        for r in results:
            expected = r.expected.get("disposition")
            actual = r.outcome.disposition.value
            if expected in (None, Disposition.UNKNOWN.value):
                continue
            if actual in (Disposition.MODEL_GAP.value, Disposition.EXPLICIT_CONFLICT_CANDIDATE.value):
                if actual != expected:
                    count += 1
        return count

    before = fp_count(baseline)
    after = fp_count(improved)
    return {
        "baseline_false_positives": before,
        "improved_false_positives": after,
        "false_positive_reduction": before - after,
        "false_positive_reduction_rate": round((before - after) / before, 4) if before else 0.0,
    }


def true_issue_retention(
    baseline: Sequence[QueryResult],
    improved: Sequence[QueryResult],
) -> dict:
    """真实问题保留率: 本应报出的目标, 在 improved 中仍然报出的比例。"""
    def detected(results: Sequence[QueryResult]) -> int:
        count = 0
        for r in results:
            expected = r.expected.get("disposition")
            if expected in (Disposition.MODEL_GAP.value, Disposition.EXPLICIT_CONFLICT_CANDIDATE.value):
                if r.outcome.disposition.value == expected:
                    count += 1
        return count

    before = detected(baseline)
    after = detected(improved)
    return {
        "baseline_detected": before,
        "improved_detected": after,
        "retention_rate": round(after / before, 4) if before else 0.0,
    }
