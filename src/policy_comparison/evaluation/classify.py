"""把协议结果映射成多维 disposition (Issue #6 / M5).

Doc/02: disposition 不是二分类, 一条目标可以同时具备覆盖结论、冲突线索、
载体缺口与未决项。本模块只做确定性映射, 不引入任何判断。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from policy_comparison.schemas import Disposition, SolverStatus

from .protocol import ProtocolResult

_STATUS_MAP = {
    "sat": SolverStatus.SAT,
    "unsat": SolverStatus.UNSAT,
    "unknown": SolverStatus.UNKNOWN,
    "unsupported": SolverStatus.UNSUPPORTED,
}


@dataclass
class CompareOutcome:
    """一条目标的多维判定结果。"""

    target_id: str
    disposition: Disposition
    solver_status: SolverStatus
    applicability: str = "unknown"
    covered_by: tuple[str, ...] = ()
    conflict: bool = False
    carrier_gap: bool = False
    witness: dict[str, object] = field(default_factory=dict)
    reason: str = ""
    unresolved: tuple[str, ...] = ()
    timing_ms: float = 0.0
    evidence_refs: tuple[str, ...] = ()


def classify(result: ProtocolResult, unresolved: tuple[str, ...] = ()) -> CompareOutcome:
    """按 Doc/02 的判定顺序产出多维结论。"""
    status = _STATUS_MAP.get(result.counterexample.status, SolverStatus.UNKNOWN)

    if result.background.status == "unsupported" or result.counterexample.status == "unsupported":
        return CompareOutcome(
            target_id=result.target_id,
            disposition=Disposition.UNSUPPORTED,
            solver_status=SolverStatus.UNSUPPORTED,
            reason="该片段无法被求解器编码",
            unresolved=unresolved,
            timing_ms=result.timing_ms,
        )

    if result.background.is_unsat:
        return CompareOutcome(
            target_id=result.target_id,
            disposition=Disposition.INCONSISTENT,
            solver_status=SolverStatus.UNSAT,
            reason="背景事实 B 本身不可满足",
            unresolved=unresolved,
            timing_ms=result.timing_ms,
        )

    if result.target_activation.is_unsat:
        # 目标在背景范围内不适用
        return CompareOutcome(
            target_id=result.target_id,
            disposition=Disposition.NOT_APPLICABLE,
            solver_status=SolverStatus.UNSAT,
            applicability="not_applicable",
            reason="目标激活条件在背景范围内不可满足",
            unresolved=unresolved,
            timing_ms=result.timing_ms,
        )

    if result.internal.is_unsat:
        return CompareOutcome(
            target_id=result.target_id,
            disposition=Disposition.INCONSISTENT,
            solver_status=SolverStatus.UNSAT,
            reason="内规集合自身矛盾",
            unresolved=unresolved,
            timing_ms=result.timing_ms,
        )

    if result.target_and_internal.is_unsat:
        # 内规与目标激活条件不相容: 属冲突而不是覆盖
        return CompareOutcome(
            target_id=result.target_id,
            disposition=Disposition.EXPLICIT_CONFLICT_CANDIDATE,
            solver_status=SolverStatus.UNSAT,
            conflict=True,
            reason="内规与目标激活条件不可同时满足",
            unresolved=unresolved,
            timing_ms=result.timing_ms,
        )

    # 显式冲突 (Doc/02 第 5 步): 内规禁止外规要求的事, 或内规既许可又禁止
    if result.conflict.is_sat or result.permission_conflict.is_sat:
        reason = (
            "内规禁止了外规要求的行为"
            if result.conflict.is_sat
            else "内规对同一行为既许可又禁止"
        )
        return CompareOutcome(
            target_id=result.target_id,
            disposition=Disposition.EXPLICIT_CONFLICT_CANDIDATE,
            solver_status=SolverStatus.SAT,
            conflict=True,
            reason=reason,
            unresolved=unresolved,
            timing_ms=result.timing_ms,
        )

    # 承接载体缺口 (Doc/02 第 6 步): 外规指定载体但内规没有承接
    carrier_gap = False
    if result.target_carrier:
        carrier_gap = result.target_carrier not in result.internal_carriers

    if result.counterexample.is_unsat:
        disposition = (
            Disposition.COVERED_IN_MODEL if not unresolved else Disposition.UNKNOWN
        )
        if carrier_gap and not unresolved:
            # 要求已被内规蕴含, 但指定承接载体没有对应内规 -> 遗漏线索
            disposition = Disposition.OMISSION_CANDIDATE
        return CompareOutcome(
            target_id=result.target_id,
            disposition=disposition,
            solver_status=SolverStatus.UNSAT,
            applicability="unknown",
            carrier_gap=carrier_gap,
            reason=("内规蕴含目标要求" if not carrier_gap else "内规蕴含目标要求但缺少指定承接载体"),
            unresolved=unresolved,
            timing_ms=result.timing_ms,
        )

    if result.counterexample.is_sat:
        disposition = Disposition.MODEL_GAP if not unresolved else Disposition.UNKNOWN
        return CompareOutcome(
            target_id=result.target_id,
            disposition=disposition,
            solver_status=SolverStatus.SAT,
            applicability="unknown",
            carrier_gap=carrier_gap,
            witness=result.counterexample.witness,
            reason="存在满足内规但违反目标要求的模型",
            unresolved=unresolved,
            timing_ms=result.timing_ms,
        )

    return CompareOutcome(
        target_id=result.target_id,
        disposition=Disposition.UNKNOWN,
        solver_status=SolverStatus.UNKNOWN,
        reason=result.counterexample.reason or "求解器未给出结论",
        unresolved=unresolved,
        timing_ms=result.timing_ms,
    )
