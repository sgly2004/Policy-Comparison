"""Z3 backend for the M4 solver (Doc/02 backend contract).

Properties required by Doc/02 and implemented here:

* The type check runs *before* any encoding; a rule that does not type
  check makes the query unsupported instead of being weakened.
* Every background fact, every internal rule and every goal is introduced
  as a *named* tracked assumption, so an unsat core can be extracted.
* A sat answer returns a serialisable model with only the meaningful
  variables (the slots of the query).  The model is replayed in an
  independent solver instance before it is reported.
* An unsat answer returns the core; the core is replayed in an independent
  solver instance before it is reported.  A core is *not* an independent
  proof and is labelled as such.
* The solver version and the parameters are fixed and recorded, a timeout
  is always set, and the SMT-LIB of every query is kept under
  artifacts/local/solver (a gitignored path).
* Anything that cannot be encoded is reported as unsupported; nothing is
  silently weakened.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import z3

from policy_comparison.schemas import Expr, ExprTypeKind, Norm

from .background import background_assumptions
from .ir import (
    UnsupportedFragment,
    collect_slots,
    enum_index,
    render_term,
    type_gate,
)
from policy_comparison.timepoints import parse_time_point

from .protocol import (
    CheckOutcome,
    CheckSpec,
    SolverBackend,
    SolverQuery,
    SolverRun,
    admitted_facts,
    rule_constraint_expr,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ARTIFACT_DIR = REPO_ROOT / "artifacts" / "local" / "solver"

#: Fixed solver parameters (Doc/02: fixed version and parameters).
FIXED_PARAMETERS = {
    "smt.random_seed": 0,
    "unsat_core": True,
}


def _safe_name(prefix: str, key: str) -> str:
    """A z3 symbol name derived from the structural key of a slot.

    The name is a pure function of the IR, so two independent encodings
    of the same query use the same symbols and a witness can be replayed
    across encodings.
    """
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return f"{prefix}_{digest}"


class _Encoder:
    """Deterministic AST to Z3 compiler for one query."""

    def __init__(self, query: SolverQuery) -> None:
        self.query = query
        background = background_assumptions(query)
        self.table = collect_slots(
            [query.target, *query.rules],
            admitted_facts(query),
            extra=tuple(background.values()),
        )
        self.bits: Dict[str, z3.ExprRef] = {}
        self.nums: Dict[str, z3.ExprRef] = {}
        for key in self.table.bits:
            self.bits[key] = z3.Bool(_safe_name("A", key))
        for key in self.table.nums:
            name = _safe_name("N", key)
            scale = query.rational_scales.get(key)
            if key not in self.table.rational_slots:
                self.nums[key] = z3.Int(name)
            elif scale:
                self.nums[key] = z3.ToReal(z3.Int(name)) / scale
            else:
                self.nums[key] = z3.Real(name)
        self.bound_constraints: List[z3.ExprRef] = []
        self._build_bound_constraints()

    def _build_bound_constraints(self) -> None:
        """Finite bounds of the model space (Doc/02: bounded result).

        Enum slots are restricted to their declared domain; numeric slots
        are restricted to the bounds the query declares.  Both are part of
        the model space, not of the theory, so they are untracked.
        """
        for key, scale in self.query.rational_scales.items():
            if key not in self.table.rational_slots or type(scale) is not int or scale <= 0:
                raise UnsupportedFragment(f"invalid rational scale for slot {key!r}")
        for key, domain in self.table.enum_domains.items():
            term = self.nums[key]
            options = [term == z3.IntVal(enum_index(domain, value)) for value in domain]
            self.bound_constraints.append(z3.Or(*options))
        for key, (lo, hi) in self.query.bounds.numeric_bounds.items():
            term = self.nums.get(key)
            if term is None:
                raise UnsupportedFragment(
                    f"numeric bound declared for unknown slot {key!r}"
                )
            if lo is not None and hi is not None and lo > hi:
                raise UnsupportedFragment(f"numeric bound has an empty domain for slot {key!r}")
            if lo is not None:
                self.bound_constraints.append(term >= z3.IntVal(lo))
            if hi is not None:
                self.bound_constraints.append(term <= z3.IntVal(hi))

    def encode(self, expr: Expr) -> z3.ExprRef:
        """Compile one IR expression into a z3 term."""
        op = expr.op
        if op == "literal":
            value = expr.value
            if isinstance(value, bool):
                return z3.BoolVal(value)
            if isinstance(value, int):
                return z3.IntVal(value)
            if expr.type.kind is ExprTypeKind.TIME_POINT:
                # 时间点的规范编码由共享模块给出, 两端必须一致
                return z3.IntVal(parse_time_point(value))
            domain = expr.type.domain or ()
            return z3.IntVal(enum_index(domain, value))
        if op in ("var", "apply"):
            key = render_term(expr)
            if expr.type.kind is ExprTypeKind.BOOL:
                return self.bits[key]
            if expr.type.kind in (
                ExprTypeKind.ENUM,
                ExprTypeKind.INT,
                ExprTypeKind.RATIONAL,
                ExprTypeKind.DURATION,
                ExprTypeKind.TIME_POINT,
            ):
                return self.nums[key]
            raise UnsupportedFragment(
                f"cannot encode a term of type {expr.type.kind.value}"
            )
        if op == "not":
            return z3.Not(self.encode(expr.args[0]))
        if op == "and":
            return z3.And(*[self.encode(a) for a in expr.args])
        if op == "or":
            return z3.Or(*[self.encode(a) for a in expr.args])
        if op == "implies":
            return z3.Implies(self.encode(expr.args[0]), self.encode(expr.args[1]))
        if op in ("eq", "lt", "le", "gt", "ge"):
            left_expr, right_expr = expr.args[0], expr.args[1]
            if left_expr.type.kind is ExprTypeKind.ENTITY_TYPE:
                if render_term(left_expr) == render_term(right_expr):
                    return z3.BoolVal(True)
                raise UnsupportedFragment(
                    "the identity of two distinct entity terms is not decidable"
                )
            left = self.encode(left_expr)
            right = self.encode(right_expr)
            if op == "eq":
                return left == right
            if op == "lt":
                return left < right
            if op == "le":
                return left <= right
            if op == "gt":
                return left > right
            return left >= right
        if op == "add":
            return z3.Sum([self.encode(a) for a in expr.args])
        if op == "sub":
            return self.encode(expr.args[0]) - self.encode(expr.args[1])
        if op == "mul_const":
            constant = expr.args[1].value
            if not isinstance(constant, int) or isinstance(constant, bool):
                raise UnsupportedFragment("mul_const needs an integer literal constant")
            return self.encode(expr.args[0]) * z3.IntVal(constant)
        raise UnsupportedFragment(f"unsupported operator {op!r}")

    def slot_terms(self) -> Dict[str, z3.ExprRef]:
        """Every slot constant of the query, in slot order."""
        out: Dict[str, z3.ExprRef] = {}
        for key in self.table.bits:
            out[key] = self.bits[key]
        for key in self.table.nums:
            out[key] = self.nums[key]
        return out


class Z3Backend(SolverBackend):
    """The Z3 backend of the M4 solver."""

    name = "z3"

    def __init__(
        self,
        timeout_ms: int = 10000,
        artifact_dir: Optional[Path] = None,
        keep_smt2: bool = True,
    ) -> None:
        self.timeout_ms = timeout_ms
        self.artifact_dir = Path(artifact_dir) if artifact_dir else DEFAULT_ARTIFACT_DIR
        self.keep_smt2 = keep_smt2
        self.version = f"z3-{z3.get_version_string()}"

    # -- public API ----------------------------------------------------

    def run(
        self,
        query: SolverQuery,
        specs: Sequence[CheckSpec],
    ) -> SolverRun:
        started = time.perf_counter()
        gate = type_gate(
            [query.target] + list(query.rules),
            admitted_facts(query),
            query.snapshot,
        )
        if gate:
            return SolverRun(
                backend=self.name,
                version=self.version,
                checks={
                    spec.name: CheckOutcome(
                        name=spec.name,
                        status="unsupported",
                        reason=gate,
                    )
                    for spec in specs
                },
                timing_ms=(time.perf_counter() - started) * 1000.0,
                diagnostics=(gate,),
            )
        try:
            encoder = _Encoder(query)
            assumptions = self._assumption_formulas(query)
        except UnsupportedFragment as exc:
            reason = f"{exc.reason} {exc.detail}".strip()
            return SolverRun(
                backend=self.name,
                version=self.version,
                checks={
                    spec.name: CheckOutcome(
                        name=spec.name,
                        status="unsupported",
                        reason=reason,
                    )
                    for spec in specs
                },
                timing_ms=(time.perf_counter() - started) * 1000.0,
                diagnostics=(reason,),
            )

        checks: Dict[str, CheckOutcome] = {}
        for spec in specs:
            try:
                checks[spec.name] = self._solve_check(query, spec, encoder, assumptions)
            except (UnsupportedFragment, z3.Z3Exception) as exc:
                checks[spec.name] = CheckOutcome(spec.name, "unsupported", reason=str(exc))
        return SolverRun(
            backend=self.name,
            version=self.version,
            checks=checks,
            timing_ms=(time.perf_counter() - started) * 1000.0,
        )

    # -- internals -----------------------------------------------------

    @staticmethod
    def _assumption_formulas(query: SolverQuery) -> Dict[str, Expr]:
        out: Dict[str, Expr] = {}
        for fact in admitted_facts(query):
            out[f"fact:{fact.id}"] = fact.expr
        for rule in query.rules:
            out[f"rule:{rule.rule_id}"] = rule_constraint_expr(rule)
        # the background axioms (validated registry relations)
        out.update(background_assumptions(query))
        return out

    def _new_solver(self, timeout_ms: int) -> z3.Solver:
        solver = z3.Solver()
        solver.set("timeout", timeout_ms)
        for key, value in FIXED_PARAMETERS.items():
            solver.set(key, value)
        return solver

    def _solve_check(
        self,
        query: SolverQuery,
        spec: CheckSpec,
        encoder: _Encoder,
        assumptions: Dict[str, Expr],
    ) -> CheckOutcome:
        started = time.perf_counter()
        statuses: List[str] = []
        witness: Dict[str, object] = {}
        core: Tuple[str, ...] = ()
        artifacts: Dict[str, str] = {}
        reason = ""
        replayed = False
        core_ok = False
        sub_results = []
        timeout_ms = min(self.timeout_ms, query.timeout_ms)

        for index, sub in enumerate(spec.subs):
            solver = self._new_solver(timeout_ms)
            for constraint in encoder.bound_constraints:
                solver.add(constraint)
            trackers: Dict[str, z3.ExprRef] = {}
            for aid in sub.assumptions:
                formula = assumptions[aid]
                tracker = z3.Bool("track|" + _safe_name("t", aid))
                solver.assert_and_track(encoder.encode(formula), tracker)
                trackers[aid] = tracker
            goal = encoder.encode(sub.goal)
            goal_tracker = z3.Bool("track|goal")
            solver.assert_and_track(goal, goal_tracker)

            result = solver.check()
            sub_result = {"index": index, "assumptions": sub.assumptions, "status": str(result)}
            sub_results.append(sub_result)
            if self.keep_smt2:
                executable = self._new_solver(timeout_ms)
                executable.add(*encoder.bound_constraints)
                executable.add(*(encoder.encode(assumptions[aid]) for aid in sub.assumptions), goal)
                path = self._write_smt2(query, spec.name, index, executable, timeout_ms)
                artifacts[f"smt2[{index}]"] = path
                sub_result["smt2"] = path
            if result == z3.sat:
                sub_witness = self._model_of(solver, encoder)
                replay_ok = self._replay_witness(query, sub, assumptions, sub_witness)
                statuses.append("sat" if replay_ok else "error")
                sub_result.update(witness=sub_witness, witness_replayed=replay_ok)
                if not replay_ok:
                    reason = "the witness could not be replayed"
                elif not replayed:
                    witness = sub_witness
                    replayed = True
            elif result == z3.unsat:
                sub_core = self._core_of(solver, trackers)
                replay_ok = self._replay_core(query, sub, assumptions, sub_core)
                statuses.append("unsat" if replay_ok else "error")
                sub_result.update(core=sub_core, core_replayed=replay_ok)
                if not replay_ok:
                    reason = "the unsat core could not be replayed"
                elif not core_ok:
                    core = sub_core
                    core_ok = True
            elif result == z3.unknown:
                reason = solver.reason_unknown()
                disposition = "timeout" if reason in ("timeout", "canceled") else "unknown"
                statuses.append(disposition)
                sub_result.update(status=disposition, reason=reason)
            else:
                statuses.append("error")
                reason = str(solver.reason_unknown())

        if "sat" in statuses:
            status = "sat"
        elif "unsupported" in statuses:
            status = "unsupported"
        elif statuses and all(s == "unsat" for s in statuses):
            status = "unsat"
        elif "error" in statuses:
            status = "error"
        elif "timeout" in statuses:
            status = "timeout"
        else:
            status = "unknown"

        return CheckOutcome(
            name=spec.name,
            status=status,
            reason=reason,
            witness=witness,
            core=core,
            core_replayed=core_ok,
            witness_replayed=(status == "sat" and replayed),
            timing_ms=(time.perf_counter() - started) * 1000.0,
            artifacts=artifacts,
            sub_results=tuple(sub_results),
        )

    @staticmethod
    def _model_of(solver: z3.Solver, encoder: _Encoder) -> Dict[str, object]:
        """The meaningful variables of the model, in slot order."""
        model = solver.model()
        out: Dict[str, object] = {}
        for key in encoder.table.bits:
            value = model.eval(encoder.bits[key], model_completion=True)
            out[key] = bool(z3.is_true(value))
        for key in encoder.table.nums:
            value = model.eval(encoder.nums[key], model_completion=True)
            if key in encoder.table.enum_domains:
                out[key] = encoder.table.enum_domains[key][value.as_long()]
            elif z3.is_rational_value(value) and value.denominator_as_long() != 1:
                out[key] = value.as_fraction().__str__()
            elif z3.is_rational_value(value):
                out[key] = value.numerator_as_long()
            else:
                out[key] = value.as_long()
        return out

    @staticmethod
    def _core_of(solver: z3.Solver, trackers: Dict[str, z3.ExprRef]) -> Tuple[str, ...]:
        """The named assumptions that make the goal unsatisfiable.

        The goal itself is not part of the core: the core is the subset of
        the *assumptions* that is already unsatisfiable together with the
        goal.  The core is a diagnostic, not an independent proof.
        """
        names = []
        for core_term in solver.unsat_core():
            text = str(core_term)
            if text.startswith("track|"):
                names.append(text[len("track|"):])
        # map the hashed tracker names back to the assumption ids
        reverse = {_safe_name("t", aid): aid for aid in trackers}
        return tuple(reverse[name] for name in names if name in reverse)

    def _replay_witness(
        self,
        query: SolverQuery,
        sub,
        assumptions: Dict[str, Expr],
        witness: Dict[str, object],
    ) -> bool:
        """Check the model in an independent solver instance."""
        replay = _Encoder(query)
        solver = self._new_solver(min(self.timeout_ms, query.timeout_ms))
        for constraint in replay.bound_constraints:
            solver.add(constraint)
        for aid in sub.assumptions:
            solver.add(replay.encode(assumptions[aid]))
        solver.add(replay.encode(sub.goal))
        if witness.keys() != replay.slot_terms().keys():
            return False
        for key, value in witness.items():
            if key in replay.bits:
                solver.add(replay.bits[key] == z3.BoolVal(value))
            elif key in replay.table.enum_domains:
                solver.add(replay.nums[key] == enum_index(replay.table.enum_domains[key], value))
            elif key in replay.table.rational_slots:
                solver.add(replay.nums[key] == z3.RealVal(value))
            elif key in replay.nums:
                solver.add(replay.nums[key] == z3.IntVal(int(value)))
            else:
                return False
        return solver.check() == z3.sat

    def _replay_core(
        self,
        query: SolverQuery,
        sub,
        assumptions: Dict[str, Expr],
        core: Tuple[str, ...],
    ) -> bool:
        """Check that the reported core is unsatisfiable on its own."""
        replay = _Encoder(query)
        solver = self._new_solver(min(self.timeout_ms, query.timeout_ms))
        for constraint in replay.bound_constraints:
            solver.add(constraint)
        for aid in core:
            if aid not in assumptions:
                return False
            solver.add(replay.encode(assumptions[aid]))
        solver.add(replay.encode(sub.goal))
        return solver.check() == z3.unsat

    def _write_smt2(
        self,
        query: SolverQuery,
        check_name: str,
        index: int,
        solver: z3.Solver,
        timeout_ms: int,
    ) -> str:
        try:
            self.artifact_dir.mkdir(parents=True, exist_ok=True)
            path = self.artifact_dir / f"{query.query_hash}__{check_name}__{index}.smt2"
            path.write_text(f"(set-option :timeout {timeout_ms})\n" + solver.to_smt2(), encoding="utf-8")
            return str(path)
        except OSError as exc:  # pragma: no cover - artifact writing is best effort
            return f"<smt2 not written: {exc}>"
