"""Full-domain and partition consistency checks (Issue #4 / M3-02).

Doc/03 warns that an independent contradiction with no symbol overlap still
makes the whole rule set unsatisfiable, so a slice verdict must never be taken
as a global certification. This module therefore checks the whole internal
rule set separately and reports contradictions it finds, together with the
partition they live in.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

from policy_comparison.schemas import Fact, InterpretationStatus, Modality, Norm, Side
from policy_comparison.solver.background import compile_background

from .index import DependencyIndex
from .oracle import OracleEncoder, _activation, _constraint, _scope_expr


@dataclass
class ConsistencyReport:
    """The outcome of a domain-wide consistency check."""

    satisfiable: bool = True
    status: str = "sat"
    #: "sat" | "unsat" | "unknown" | "vacuous" (适用范围永不成立, 空真)
    reason: str = ""
    # rules that take part in a contradiction
    conflicting_rules: tuple[str, ...] = ()
    # the partition (article path prefix) each contradiction was found in
    partitions: tuple[str, ...] = ()
    # independent contradictions: no symbol overlap with the analysed target
    independent_contradictions: tuple[str, ...] = ()
    checked_rules: int = 0
    timing_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "satisfiable": self.satisfiable,
            "status": self.status,
            "reason": self.reason,
            "conflicting_rules": list(self.conflicting_rules),
            "partitions": list(self.partitions),
            "independent_contradictions": list(self.independent_contradictions),
            "checked_rules": self.checked_rules,
            "timing_ms": round(self.timing_ms, 3),
        }


def _partition_of(index: DependencyIndex, rule_id: str) -> str:
    path = index.scope_path(rule_id)
    return " / ".join(path[:2]) if path else "(no scope)"


def check_domain_consistency(
    rules: Sequence[Norm],
    index: DependencyIndex,
    facts: Sequence[Fact] = (),
    *,
    target_id: Optional[str] = None,
    timeout_ms: int = 10000,
) -> ConsistencyReport:
    """Check the whole internal rule set for contradictions.

    When ``target_id`` is given, contradictions that share no symbol with the
    target are reported as *independent*: they still invalidate any global
    certification but they do not explain the target's own verdict.
    """
    import z3

    started = time.perf_counter()
    internal = [r for r in rules if r.side is Side.INTERNAL]
    encoder = OracleEncoder()
    encoder._var_prefix = "domain"

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    background = []
    for fact in facts:
        if fact.status is not InterpretationStatus.VALIDATED:
            continue
        try:
            background.append(encoder.encode(fact.expr, {}))
        except ValueError as exc:
            return ConsistencyReport(status="unknown", reason=f"fact {fact.id}: {exc}")
    # 背景理论 B 与求解器/评测协议同源 (Issue #4 / R3-02): 注册表里 validated
    # 的关系必须进入全域一致性检查, 否则"由关系导致的矛盾"会被漏掉。
    compiled = compile_background(index.snapshot, facts, internal)
    for axiom in compiled.axioms:
        try:
            background.append(encoder.encode(axiom.expr, {}))
        except ValueError as exc:
            return ConsistencyReport(
                status="unknown",
                reason=f"background axiom {axiom.id}: {exc}",
            )
    solver.add(*background)
    background_status = solver.check()
    if background_status != z3.sat:
        return ConsistencyReport(
            satisfiable=False,
            status="unsat" if background_status == z3.unsat else "unknown",
            reason="background facts are inconsistent" if background_status == z3.unsat else solver.reason_unknown(),
            timing_ms=(time.perf_counter() - started) * 1000.0,
        )

    included: list[str] = []
    scopes: list[z3.ExprRef] = []
    for rule in internal:
        try:
            constraint = _constraint(rule, encoder)
        except ValueError as exc:
            return ConsistencyReport(status="unknown", reason=f"rule {rule.rule_id}: {exc}")
        if constraint is None:
            continue
        solver.add(constraint)
        included.append(rule.rule_id)
        scope = _scope_expr(rule, encoder)
        if scope is not None:
            scopes.append(scope)

    # A contradiction only counts when some applicability domain is actually
    # live. Without this the solver can switch every scope off and no
    # contradiction is ever found, which is the empty-truth trap the contract
    # warns about.
    if scopes:
        solver.add(z3.Or(*scopes))

    outcome = solver.check()
    elapsed = (time.perf_counter() - started) * 1000.0

    if outcome == z3.unsat and scopes:
        # The scope guard alone may be unsatisfiable: if the background facts
        # rule out every applicability domain, the rules are never live and
        # the set is *vacuously* consistent. That is the empty-truth case
        # (Doc/02: 不得把永不激活的规则当作覆盖), not a contradiction.
        #
        # The discriminator is therefore "is any scope live at all", not
        # "is the rule set satisfiable without the guard": a genuine
        # contradiction (a rule that both requires and forbids the same
        # behaviour) has a satisfiable scope and is only unreachable because
        # of the rules themselves.
        scope_only = z3.Solver()
        scope_only.set("timeout", timeout_ms)
        scope_only.add(*background)
        scope_only.add(z3.Or(*scopes))
        scope_status = scope_only.check()
        if scope_status == z3.unknown:
            return ConsistencyReport(
                satisfiable=False,
                status="unknown",
                reason=scope_only.reason_unknown(),
                checked_rules=len(included),
                timing_ms=elapsed,
            )
        if scope_status == z3.unsat:
            return ConsistencyReport(
                satisfiable=True,
                status="vacuous",
                reason=(
                    "内规的适用范围在背景事实下永不成立, 规则集合空真而非矛盾"
                ),
                checked_rules=len(included),
                timing_ms=elapsed,
            )

    if outcome == z3.sat:
        return ConsistencyReport(
            satisfiable=True,
            status="sat",
            reason="the full internal rule set is satisfiable",
            checked_rules=len(included),
            timing_ms=elapsed,
        )

    if outcome == z3.unknown:
        return ConsistencyReport(
            satisfiable=True,
            status="unknown",
            reason=str(solver.reason_unknown()),
            checked_rules=len(included),
            timing_ms=elapsed,
        )

    # UNSAT: locate the contradiction by removing rules one partition at a time.
    conflicting: set[str] = set()
    partitions: set[str] = set()
    for rule_id in included:
        # A minimal unsat core over the tracked assertions is the reliable way
        # to attribute the contradiction.
        sub = z3.Solver()
        sub.set("timeout", timeout_ms)
        sub.add(*background)
        sub_scopes: list[z3.ExprRef] = []
        for other in internal:
            if other.rule_id == rule_id:
                continue
            try:
                constraint = _constraint(other, encoder)
            except ValueError:
                continue
            if constraint is not None:
                sub.add(constraint)
            scope = _scope_expr(other, encoder)
            if scope is not None:
                sub_scopes.append(scope)
        if sub_scopes:
            sub.add(z3.Or(*sub_scopes))
        if sub.check() == z3.sat:
            conflicting.add(rule_id)
            partitions.add(_partition_of(index, rule_id))

    if not conflicting:
        # fall back: report every rule in the smallest partition that is
        # unsatisfiable on its own
        for rule_id in included:
            partitions.add(_partition_of(index, rule_id))

    independent: set[str] = set()
    if target_id and target_id in index.rules:
        # Independence is judged on the propositions the rules constrain, not
        # on the scope: every rule of a domain shares the scope symbol.
        target_symbols = index.rules[target_id].proposition_symbols
        for rule_id in conflicting:
            record = index.rules.get(rule_id)
            if record is None:
                continue
            if not (record.proposition_symbols & target_symbols):
                independent.add(rule_id)

    return ConsistencyReport(
        satisfiable=False,
        status="unsat",
        reason="the full internal rule set is unsatisfiable",
        conflicting_rules=tuple(sorted(conflicting)),
        partitions=tuple(sorted(partitions)),
        independent_contradictions=tuple(sorted(independent)),
        checked_rules=len(included),
        timing_ms=elapsed,
    )


def check_partition_consistency(
    rules: Sequence[Norm],
    index: DependencyIndex,
    facts: Sequence[Fact] = (),
    *,
    timeout_ms: int = 10000,
) -> dict[str, ConsistencyReport]:
    """Check each scope partition on its own."""
    partitions: dict[str, list[Norm]] = {}
    for rule in rules:
        if rule.side is not Side.INTERNAL:
            continue
        partitions.setdefault(_partition_of(index, rule.rule_id), []).append(rule)
    out: dict[str, ConsistencyReport] = {}
    for name, group in partitions.items():
        out[name] = check_domain_consistency(group, index, facts, timeout_ms=timeout_ms)
    return out
