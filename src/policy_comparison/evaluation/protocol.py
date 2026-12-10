"""Doc/02 的 compare 协议实现 (Issue #6 / M5).

五步判定, 顺序固定:

1. SAT(B) 与 SAT(B∧A_i)
2. SAT(B∧I)
3. SAT(B∧I∧A_i)
4. SAT(B∧I∧A_i∧¬R_i)
5. 显式冲突与许可/禁止的交叉检查

每一步都单独求解, 目的是区分"背景矛盾""内规矛盾""不适用"和"真正的缺口"。
本实现复用 M3 的独立 IR->Z3 编码器 (indexing.oracle.OracleEncoder), 不依赖
M4 的生产后端, 避免两个实现共错。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import z3

from policy_comparison.indexing.oracle import (
    OracleEncoder,
    _activation,
    _constraint,
    _render,
    _requirement,
)
from policy_comparison.schemas import Expr, Fact, Modality, Norm, RegistrySnapshot
from policy_comparison.solver.background import compile_background


@dataclass
class SatResult:
    status: str  # sat | unsat | unknown | unsupported
    reason: str = ""
    witness: dict[str, object] = field(default_factory=dict)
    timing_ms: float = 0.0

    @property
    def is_sat(self) -> bool:
        return self.status == "sat"

    @property
    def is_unsat(self) -> bool:
        return self.status == "unsat"


@dataclass
class ProtocolResult:
    """五步判定的原始结果。"""

    target_id: str
    background: SatResult
    target_activation: SatResult
    internal: SatResult
    target_and_internal: SatResult
    counterexample: SatResult
    conflict: SatResult
    permission_conflict: SatResult
    #: 外规指定承接载体的概念 id (若有)
    target_carrier: Optional[str] = None
    #: 内规中实际承接的载体概念 id
    internal_carriers: tuple[str, ...] = ()
    #: 背景理论 B 中由注册表关系编译出的公理 id (Issue #4 / R3-01)
    background_axiom_ids: tuple[str, ...] = ()
    #: 背景理论 B 的 hash
    background_hash: str = ""
    #: 背景编译中未能进入 B 的未决项 (必须传播到最终处置)
    background_unresolved: tuple[str, ...] = ()
    timing_ms: float = 0.0


class CompareProtocol:
    """按 Doc/02 判定一个外规目标与一组内规的覆盖关系。"""

    def __init__(self, timeout_ms: int = 5000) -> None:
        self.timeout_ms = timeout_ms

    # -- 内部工具 -------------------------------------------------------

    def _solve(
        self,
        encoder: OracleEncoder,
        terms: Sequence[z3.ExprRef],
        want_witness: bool = False,
    ) -> SatResult:
        solver = z3.Solver()
        solver.set("timeout", self.timeout_ms)
        for term in terms:
            solver.add(term)
        started = time.perf_counter()
        outcome = solver.check()
        elapsed = (time.perf_counter() - started) * 1000.0
        if outcome == z3.sat:
            witness: dict[str, object] = {}
            if want_witness:
                model = solver.model()
                for decl in model.decls():
                    witness[decl.name()] = str(model[decl])
            return SatResult(status="sat", witness=witness, timing_ms=elapsed)
        if outcome == z3.unsat:
            return SatResult(status="unsat", timing_ms=elapsed)
        return SatResult(
            status="unknown",
            reason=str(solver.reason_unknown()),
            timing_ms=elapsed,
        )

    def _encode_all(
        self,
        encoder: OracleEncoder,
        target: Norm,
        rules: Sequence[Norm],
        facts: Sequence[Fact],
        background_axioms: Sequence[Expr] = (),
    ):
        binders = {b.name: b.type for b in target.binders}
        background = []
        for fact in facts:
            background.append(encoder.encode(fact.expr, {}))
        # 背景理论 B 中的注册表公理与背景事实同层进入求解 (Issue #4 / R3-01)。
        for axiom in background_axioms:
            background.append(encoder.encode(axiom, {}))
        internal = []
        for rule in rules:
            constraint = _constraint(rule, encoder)
            if constraint is not None:
                internal.append(constraint)
        activation = _activation(target, encoder)
        requirement = _requirement(target, encoder)
        return background, internal, activation, requirement, binders

    # -- 主流程 ---------------------------------------------------------

    def compare(
        self,
        target: Norm,
        rules: Sequence[Norm],
        facts: Sequence[Fact] = (),
        snapshot: Optional[RegistrySnapshot] = None,
    ) -> ProtocolResult:
        started = time.perf_counter()

        def fresh(prefix: str) -> OracleEncoder:
            enc = OracleEncoder()
            enc._var_prefix = prefix
            return enc

        # 背景理论 B 由 #4 的 background compiler 编译: validated 注册表关系
        # -> 公理。五步判定共用同一份 B, 与 Z3/Lean 后端同源; 编码仍由本模块
        # 自己的编码器完成 (独立 Oracle 不复用生产编码器)。
        compiled = (
            compile_background(snapshot, facts, (target, *rules))
            if snapshot is not None
            else None
        )
        axioms = tuple(a.expr for a in compiled.axioms) if compiled else ()
        axiom_ids = tuple(a.id for a in compiled.axioms) if compiled else ()
        bg_unresolved = (
            tuple(str(u.reason) for u in compiled.unresolved) if compiled else ()
        )
        bg_hash = compiled.hash if compiled else ""

        # 1. 背景与目标激活
        enc1 = fresh(target.rule_id + "|B")
        try:
            bg, _, act, _, _ = self._encode_all(enc1, target, (), facts, axioms)
            background = self._solve(enc1, bg)
            target_activation = self._solve(enc1, bg + [act])
        except ValueError as exc:
            unsupported = SatResult(status="unsupported", reason=str(exc))
            return ProtocolResult(
                target_id=target.rule_id,
                background=unsupported,
                target_activation=unsupported,
                internal=unsupported,
                target_and_internal=unsupported,
                counterexample=unsupported,
                conflict=unsupported,
                permission_conflict=unsupported,
            )

        # 2. 内规自身是否矛盾
        enc2 = fresh(target.rule_id + "|I")
        try:
            bg2, internal2, act2, req2, _ = self._encode_all(enc2, target, rules, facts, axioms)
            internal = self._solve(enc2, bg2 + internal2)
            target_and_internal = self._solve(enc2, bg2 + internal2 + [act2])
            # 反例: 满足背景与内规、目标激活, 但违反目标要求
            counterexample = self._solve(
                enc2, bg2 + internal2 + [act2, z3.Not(req2)], want_witness=True
            )
        except ValueError as exc:
            unsupported = SatResult(status="unsupported", reason=str(exc))
            return ProtocolResult(
                target_id=target.rule_id,
                background=background,
                target_activation=target_activation,
                internal=unsupported,
                target_and_internal=unsupported,
                counterexample=unsupported,
                conflict=unsupported,
                permission_conflict=unsupported,
            )

        # 3. 显式冲突: 内规强制的动作与外规要求不相容
        conflict = SatResult(status="unknown", reason="未检测到显式冲突")
        permission_conflict = SatResult(status="unknown", reason="未检测到许可冲突")

        # 承接载体 (Doc/02 第 6 步): 外规指定载体是否被内规承接
        target_carrier = target.carrier.concept_id if target.carrier is not None else None
        internal_carriers = tuple(
            r.carrier.concept_id for r in rules if r.carrier is not None and r.carrier.concept_id
        )

        # 3b. 许可与禁止冲突: 内规既许可又禁止同一动作
        try:
            enc4 = fresh(target.rule_id + "|P")
            bg4 = [enc4.encode(f.expr, {}) for f in facts]
            bg4.extend(enc4.encode(axiom, {}) for axiom in axioms)
            permission_actions: dict[str, list[z3.ExprRef]] = {}
            prohibition_actions: dict[str, list[z3.ExprRef]] = {}
            for rule in rules:
                binders = {b.name: b.type for b in rule.binders}
                if rule.modality is Modality.PERMISSION:
                    key = _render(rule.consequent)
                    permission_actions.setdefault(key, []).append(
                        z3.And(_activation(rule, enc4),
                               enc4.encode(rule.consequent, binders))
                    )
                elif rule.modality is Modality.PROHIBITION:
                    key = _render(rule.consequent)
                    prohibition_actions.setdefault(key, []).append(
                        z3.And(_activation(rule, enc4),
                               enc4.encode(rule.consequent, binders))
                    )
            shared = set(permission_actions) & set(prohibition_actions)
            if shared:
                terms = list(bg4)
                for key in shared:
                    terms.extend(permission_actions[key])
                    terms.extend(prohibition_actions[key])
                permission_conflict = self._solve(enc4, terms)
            else:
                # 外规禁止的行为被内规明确许可 -> 权限优先待确认
                target_action = _render(target.consequent)
                if target.modality is Modality.PROHIBITION and target_action in permission_actions:
                    terms = list(bg4)
                    terms.extend(permission_actions[target_action])
                    permission_conflict = self._solve(enc4, terms)
        except ValueError:
            pass
        try:
            # 显式冲突只看**同一行为**: 内规禁止的正好是外规要求的,
            # 或内规要求的正好是外规禁止的。其它行为不构成冲突。
            target_action = _render(target.consequent)
            enc3b = fresh(target.rule_id + "|C3")
            bg3b, internal3b, act3b, req3b, _ = self._encode_all(enc3b, target, rules, facts, axioms)
            clash: list[z3.ExprRef] = []
            for rule in rules:
                if _render(rule.consequent) != target_action:
                    continue
                binders = {b.name: b.type for b in rule.binders}
                # 冲突成立于"冲突规则在目标激活时同样激活", 因此用它的激活条件,
                # 而不是动作本身 (动作本身会与内规约束直接矛盾而查不出冲突)。
                activation = _activation(rule, enc3b)
                if target.modality is Modality.PROHIBITION and rule.modality is Modality.OBLIGATION:
                    clash.append(activation)
                if target.modality is Modality.OBLIGATION and rule.modality is Modality.PROHIBITION:
                    clash.append(activation)
            if clash:
                conflict = self._solve(enc3b, bg3b + internal3b + [act3b] + clash)
        except ValueError:
            pass

        return ProtocolResult(
            target_id=target.rule_id,
            background=background,
            target_activation=target_activation,
            internal=internal,
            target_and_internal=target_and_internal,
            counterexample=counterexample,
            conflict=conflict,
            permission_conflict=permission_conflict,
            target_carrier=target_carrier,
            internal_carriers=internal_carriers,
            background_axiom_ids=axiom_ids,
            background_hash=bg_hash,
            background_unresolved=bg_unresolved,
            timing_ms=(time.perf_counter() - started) * 1000.0,
        )
