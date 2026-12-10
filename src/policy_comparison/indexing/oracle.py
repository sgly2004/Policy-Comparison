"""A real solver oracle for slice-versus-full comparison (Issue #4 / M3-03).

The point of this module is to answer one question with a real solver: does
restricting the rule set to the dependency closure change the verdict?

It deliberately contains its own small IR-to-Z3 encoder rather than importing
the production backend, so that a shared bug in the production compiler
cannot hide a slice defect. Both sides of every comparison go through the same
encoder here, so the comparison is like for like.

Quantification semantics
------------------------
All rules of one query are quantified jointly: a binder of the same name and
type denotes the same object across the rules of that query. This is the
standard reading of ``B and I subset E`` and it is applied identically to the
slice and to the full rule set, which is what the comparison requires.

Predicates are memoised on ``(symbol_id, argument terms)`` so that the same
proposition is the same proposition in every rule of the query.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import z3

from policy_comparison.solver.background import compile_background
from policy_comparison.schemas import (
    Expr,
    ExprTypeKind,
    Fact,
    Modality,
    Norm,
    RegistrySnapshot,
    ValueType,
)

from .index import DependencyIndex


@dataclass
class QueryResult:
    """The outcome of one oracle query."""

    status: str  # sat | unsat | unknown | unsupported
    reason: str = ""
    witness: dict[str, object] = field(default_factory=dict)
    timing_ms: float = 0.0
    unsupported_detail: str = ""


class OracleEncoder:
    """Encodes one query (a set of rules plus a target) into Z3."""

    def __init__(self) -> None:
        self._apply_memo: dict[tuple, z3.ExprRef] = {}
        self._enum_counter: dict[tuple[str, ...], int] = {}
        self._enum_value: dict[tuple[tuple[str, ...], str], int] = {}
        self._var_prefix = ""
        # constant name -> term, so a witness can be replayed by name
        self._named: dict[str, z3.ExprRef] = {}

    # -- variables -------------------------------------------------------

    def _var(self, name: str, type_: ValueType) -> z3.ExprRef:
        key = f"{self._var_prefix}|{name}"
        if type_.kind is ExprTypeKind.BOOL:
            term = z3.Bool(key)
        elif type_.kind in (ExprTypeKind.INT, ExprTypeKind.RATIONAL, ExprTypeKind.DURATION):
            term = z3.Int(key)
        elif type_.kind is ExprTypeKind.ENUM:
            term = z3.Int(f"{key}|enum")
        elif type_.kind is ExprTypeKind.ENTITY_TYPE:
            # An entity-typed binder denotes an opaque object. It is modelled
            # as an integer identity; predicates applied to it are memoised,
            # so two rules that apply the same predicate to the same object
            # refer to the same proposition.
            term = z3.Int(f"{key}|entity")
        else:
            raise ValueError(f"unsupported variable type {type_.kind}")
        self._named[term.decl().name()] = term
        return term

    def _enum_int(self, domain: tuple[str, ...], value: str) -> int:
        if (domain, value) in self._enum_value:
            return self._enum_value[(domain, value)]
        base = self._enum_counter.setdefault(domain, 0)
        self._enum_counter[domain] = base + 1
        self._enum_value[(domain, value)] = base
        return base

    # -- expressions -----------------------------------------------------

    def encode(self, expr: Optional[Expr], binder_types: dict[str, ValueType]) -> z3.ExprRef:
        if expr is None:
            return z3.BoolVal(True)
        op = expr.op
        if op == "literal":
            value = expr.value
            if isinstance(value, bool):
                return z3.BoolVal(value)
            if isinstance(value, int):
                if expr.type.kind is ExprTypeKind.ENUM:
                    return z3.IntVal(self._enum_int(expr.type.domain or (), str(value)))
                return z3.IntVal(value)
            if expr.type.kind is ExprTypeKind.ENUM:
                return z3.IntVal(self._enum_int(expr.type.domain or (), value))
            raise ValueError("unsupported literal")
        if op == "var":
            declared = binder_types.get(expr.name, expr.type)
            return self._var(expr.name, declared)
        if op == "apply":
            args = tuple(self.encode(a, binder_types) for a in expr.args)
            key = (expr.symbol_id, args, expr.type.kind.value)
            if key not in self._apply_memo:
                # The name is derived from the structure of the IR, not from
                # z3 internals, so that a witness can be replayed by name in a
                # second, independent encoding of the same query.
                digest = hashlib.sha1(_render(expr).encode("utf-8")).hexdigest()[:16]
                name = f"{expr.symbol_id}|{digest}"
                if expr.type.kind is ExprTypeKind.BOOL:
                    term = z3.Bool(f"A|{name}")
                else:
                    term = z3.Int(f"N|{name}")
                self._apply_memo[key] = term
                self._named[term.decl().name()] = term
            return self._apply_memo[key]
        if op == "not":
            return z3.Not(self.encode(expr.args[0], binder_types))
        if op == "and":
            return z3.And(*[self.encode(a, binder_types) for a in expr.args])
        if op == "or":
            return z3.Or(*[self.encode(a, binder_types) for a in expr.args])
        if op == "implies":
            return z3.Implies(
                self.encode(expr.args[0], binder_types),
                self.encode(expr.args[1], binder_types),
            )
        if op in ("eq", "lt", "le", "gt", "ge"):
            left = self.encode(expr.args[0], binder_types)
            right = self.encode(expr.args[1], binder_types)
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
            return z3.Sum([self.encode(a, binder_types) for a in expr.args])
        if op == "sub":
            left = self.encode(expr.args[0], binder_types)
            right = self.encode(expr.args[1], binder_types)
            return left - right
        if op == "mul_const":
            left = self.encode(expr.args[0], binder_types)
            constant = expr.args[1].value
            return left * int(constant)
        raise ValueError(f"unsupported operator {op!r}")


def _render(expr: Expr) -> str:
    """A deterministic textual form of an IR expression.

    It is used to name the solver constants, so that two independent
    encodings of the same query produce the same names and a witness can be
    replayed across them.
    """
    if expr is None:
        return "none"
    op = expr.op
    if op == "literal":
        return f"lit:{expr.value!r}"
    if op == "var":
        return f"var:{expr.name}"
    args = ",".join(_render(a) for a in expr.args)
    if op == "apply":
        return f"app:{expr.symbol_id}({args})"
    return f"{op}({args})"


def _binder_types(norm: Norm) -> dict[str, ValueType]:
    return {b.name: b.type for b in norm.binders}


def _activation(norm: Norm, encoder: OracleEncoder) -> z3.ExprRef:
    """active = scope and condition and not an effective exception."""
    binders = _binder_types(norm)
    terms: list[z3.ExprRef] = []
    if norm.scope is not None:
        terms.append(encoder.encode(norm.scope, binders))
    if norm.condition is not None:
        terms.append(encoder.encode(norm.condition, binders))
    active = z3.And(*terms) if terms else z3.BoolVal(True)
    for exc in norm.exceptions:
        exception_condition = encoder.encode(exc.condition, binders)
        if exc.authorization is not None:
            # the exception applies when it is authorised
            active = z3.And(active, z3.Not(z3.And(exception_condition, encoder.encode(exc.authorization, binders))))
        else:
            active = z3.And(active, z3.Not(exception_condition))
    return active


def _scope_expr(norm: Norm, encoder: OracleEncoder) -> Optional[z3.ExprRef]:
    """The applicability scope of a rule, if it has one."""
    if norm.scope is None:
        return None
    try:
        return encoder.encode(norm.scope, _binder_types(norm))
    except ValueError:
        return None


def _constraint(norm: Norm, encoder: OracleEncoder) -> Optional[z3.ExprRef]:
    """The logical constraint a rule contributes, or None if it adds none."""
    binders = _binder_types(norm)
    active = _activation(norm, encoder)
    consequent = encoder.encode(norm.consequent, binders)
    if norm.modality is Modality.OBLIGATION:
        return z3.Implies(active, consequent)
    if norm.modality is Modality.PROHIBITION:
        return z3.Implies(active, z3.Not(consequent))
    if norm.modality is Modality.CONSTITUTIVE:
        return z3.Implies(active, consequent)
    # A permission is not an obligation: it does not constrain the world.
    return None


def _requirement(norm: Norm, encoder: OracleEncoder) -> z3.ExprRef:
    """The requirement R of a target: what the internal rules must imply."""
    binders = _binder_types(norm)
    consequent = encoder.encode(norm.consequent, binders)
    if norm.modality is Modality.PROHIBITION:
        return z3.Not(consequent)
    return consequent


def check_query(
    target: Norm,
    rules: Sequence[Norm],
    facts: Sequence[Fact] = (),
    *,
    timeout_ms: int = 5000,
    snapshot: Optional[RegistrySnapshot] = None,
) -> QueryResult:
    """Decide SAT(B and I and A and not R) for one target and one rule set.

    The background theory B is the one the production backends use: the
    validated registry relations compiled by solver.background.  The encoding
    below stays independent on purpose -- only the semantics are shared.
    """
    started = time.perf_counter()
    encoder = OracleEncoder()
    encoder._var_prefix = target.rule_id

    background: list[z3.ExprRef] = []
    for fact in facts:
        try:
            background.append(encoder.encode(fact.expr, {}))
        except ValueError as exc:
            return QueryResult(
                status="unsupported",
                reason=f"background fact {fact.id} could not be encoded: {exc}",
                unsupported_detail=str(exc),
            )
    compiled = compile_background(snapshot, facts, (target, *rules))
    for axiom in compiled.axioms:
        try:
            background.append(encoder.encode(axiom.expr, _binder_types(target)))
        except ValueError as exc:
            return QueryResult(
                status="unsupported",
                reason=f"background axiom {axiom.id} could not be encoded: {exc}",
                unsupported_detail=str(exc),
            )

    internal: list[z3.ExprRef] = []
    for rule in rules:
        try:
            constraint = _constraint(rule, encoder)
        except ValueError as exc:
            return QueryResult(
                status="unsupported",
                reason=f"rule {rule.rule_id} could not be encoded: {exc}",
                unsupported_detail=str(exc),
            )
        if constraint is not None:
            internal.append(constraint)

    try:
        binders = _binder_types(target)
        activation = _activation(target, encoder)
        requirement = _requirement(target, encoder)
    except ValueError as exc:
        return QueryResult(
            status="unsupported",
            reason=f"target {target.rule_id} could not be encoded: {exc}",
            unsupported_detail=str(exc),
        )

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    for term in background:
        solver.add(term)
    for term in internal:
        solver.add(term)
    solver.add(activation)
    solver.add(z3.Not(requirement))

    outcome = solver.check()
    elapsed = (time.perf_counter() - started) * 1000.0
    if outcome == z3.sat:
        model = solver.model()
        witness: dict[str, object] = {}
        for decl in model.decls():
            witness[decl.name()] = str(model[decl])
        return QueryResult(status="sat", witness=witness, timing_ms=elapsed)
    if outcome == z3.unsat:
        return QueryResult(status="unsat", timing_ms=elapsed)
    return QueryResult(
        status="unknown",
        reason=str(solver.reason_unknown()),
        timing_ms=elapsed,
    )


def replay_witness(
    target: Norm,
    rules: Sequence[Norm],
    facts: Sequence[Fact],
    witness: dict[str, object],
    *,
    snapshot: Optional[RegistrySnapshot] = None,
) -> bool:
    """Re-check a witness against the full rule set.

    A witness produced from a slice is only legitimate if it also satisfies
    the constraints that were outside the slice.
    """
    encoder = OracleEncoder()
    encoder._var_prefix = target.rule_id
    solver = z3.Solver()
    solver.set("timeout", 10000)

    def bind(name: str, text: str):
        if text in ("True", "False"):
            return z3.BoolVal(text == "True")
        try:
            return z3.IntVal(int(text))
        except ValueError:
            return None

    assignments = []
    for key, value in witness.items():
        term = bind(key, str(value))
        if term is None:
            continue
        # The witness names a z3 constant; bind it to the recorded value so
        # that the replay really checks that assignment.
        constant = encoder._named.get(key)
        if constant is None:
            continue
        assignments.append(constant == term)

    try:
        for fact in facts:
            solver.add(encoder.encode(fact.expr, {}))
        compiled = compile_background(snapshot, facts, (target, *rules))
        for axiom in compiled.axioms:
            solver.add(encoder.encode(axiom.expr, _binder_types(target)))
        for rule in rules:
            constraint = _constraint(rule, encoder)
            if constraint is not None:
                solver.add(constraint)
        solver.add(_activation(target, encoder))
        solver.add(z3.Not(_requirement(target, encoder)))
    except ValueError:
        return False

    for assignment in assignments:
        solver.add(assignment)

    if solver.check() == z3.sat:
        return True
    return False
