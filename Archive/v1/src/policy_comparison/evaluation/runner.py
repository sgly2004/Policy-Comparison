"""跑一组查询并产出原始预测 (Issue #6 / M5).

原始预测不做任何过滤: 失败、unknown、unsupported 全部保留, 分母按输入
查询数计算。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

from policy_comparison.schemas import Fact, Norm, RegistrySnapshot

from .classify import CompareOutcome, classify
from .protocol import CompareProtocol, ProtocolResult


@dataclass
class QuerySpec:
    """一条待判定的目标及其上下文。"""

    id: str
    t_code: str
    title: str
    target: Norm
    rules: tuple[Norm, ...] = ()
    facts: tuple[Fact, ...] = ()
    #: 人工冻结的期望结果
    expected: dict = field(default_factory=dict)
    notes: str = ""
    #: 该查询的未决语义 (来自编译阶段的 unresolved), 会影响结论等级
    unresolved: tuple[str, ...] = ()
    #: 用于 slice/full 对拍的规则全集 (默认等于 rules)
    full_rules: Optional[tuple[Norm, ...]] = None
    #: 共享概念库快照; 给了它, 背景理论 B 由 #4 的 background compiler 编译
    snapshot: Optional[RegistrySnapshot] = None


@dataclass
class QueryResult:
    spec_id: str
    t_code: str
    title: str
    outcome: CompareOutcome
    expected: dict
    protocol: ProtocolResult | None
    spec: QuerySpec | None = None
    error: str | None = None
    details: dict = field(default_factory=dict)

    @property
    def matches(self) -> bool:
        want = self.expected.get("disposition")
        if want is None:
            return False
        want_status = self.expected.get("solver_status")
        return (
            self.error is None
            and self.outcome.disposition.value == want
            and (want_status is None or self.outcome.solver_status.value == want_status)
        )

    def to_dict(self) -> dict:
        d = self.expected.get("disposition")
        return {
            "id": self.spec_id,
            "t_code": self.t_code,
            "title": self.title,
            "expected_disposition": d,
            "expected_solver_status": self.expected.get("solver_status"),
            "actual_disposition": self.outcome.disposition.value,
            "actual_solver_status": self.outcome.solver_status.value,
            "applicability": self.outcome.applicability,
            "conflict": self.outcome.conflict,
            "carrier_gap": self.outcome.carrier_gap,
            "reason": self.outcome.reason,
            "witness": self.outcome.witness,
            "unresolved": list(self.outcome.unresolved),
            "timing_ms": round(self.outcome.timing_ms, 3),
            "matches": self.matches,
            "notes": self.spec.notes if self.spec is not None else "",
            "error": self.error,
            **self.details,
        }


def evaluate_queries(
    specs: Sequence[QuerySpec],
    protocol: Optional[CompareProtocol] = None,
    snapshot: Optional[RegistrySnapshot] = None,
) -> list[QueryResult]:
    """对每条查询跑一遍协议并分类。

    snapshot 给定时, 背景理论 B 由 #4 的 background compiler 从注册表的
    validated 关系编译; 单条查询自己的 snapshot 优先。
    """
    proto = protocol or CompareProtocol()
    results: list[QueryResult] = []
    for spec in specs:
        protocol_result = proto.compare(
            spec.target,
            spec.rules,
            spec.facts,
            snapshot=spec.snapshot if spec.snapshot is not None else snapshot,
        )
        merged_unresolved = (
            tuple(spec.unresolved)
            + tuple(u.reason for u in spec.target.unresolved)
            + tuple(protocol_result.background_unresolved)
        )
        outcome = classify(protocol_result, unresolved=merged_unresolved)
        result = QueryResult(
            spec_id=spec.id,
            t_code=spec.t_code,
            title=spec.title,
            outcome=outcome,
            expected=dict(spec.expected),
            protocol=protocol_result,
            spec=spec,
        )
        results.append(result)
    return results
