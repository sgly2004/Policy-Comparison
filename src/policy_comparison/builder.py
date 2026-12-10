"""Constructors for the typed expression AST.

These helpers keep gold IR, fixtures and the solver backends readable. They
are thin wrappers over the schema models: they never bypass validation.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

from .schemas import (
    AddExpr,
    AndExpr,
    ApplyExpr,
    CmpExpr,
    EvidenceRef,
    Expr,
    ExprTypeKind,
    ImpliesExpr,
    LiteralExpr,
    MulConstExpr,
    NotExpr,
    OrExpr,
    SubExpr,
    ValueType,
    VarExpr,
)

BOOL = ValueType(kind=ExprTypeKind.BOOL)


def lit(
    value,
    type_: ValueType,
    evidence: Sequence[EvidenceRef] = (),
) -> Expr:
    """A literal of the given type."""
    return LiteralExpr(type=type_, evidence=tuple(evidence), value=value)


def var(name: str, type_: ValueType, evidence: Sequence[EvidenceRef] = ()) -> Expr:
    """A bound variable."""
    return VarExpr(type=type_, evidence=tuple(evidence), name=name)


def apply(
    symbol_id: str,
    args: Sequence[Expr],
    type_: ValueType,
    evidence: Sequence[EvidenceRef] = (),
) -> Expr:
    """Apply a registry symbol to arguments."""
    return ApplyExpr(
        type=type_,
        evidence=tuple(evidence),
        symbol_id=symbol_id,
        args=tuple(args),
    )


def time_point(
    value: str,
    evidence: Sequence[EvidenceRef] = (),
) -> Expr:
    """An independent time point literal (an ISO date).

    The value stays a date string in the IR; the canonical numeric encoding
    (days since the epoch) is defined once in policy_comparison.timepoints and
    used by every backend, so the two backends cannot disagree on what a date
    means.
    """
    from .timepoints import time_point_type

    return LiteralExpr(type=time_point_type(), evidence=tuple(evidence), value=value)


def not_(arg: Expr, evidence: Sequence[EvidenceRef] = ()) -> Expr:
    return NotExpr(type=BOOL, evidence=tuple(evidence), args=(arg,))


def and_(*args: Expr, evidence: Sequence[EvidenceRef] = ()) -> Expr:
    return AndExpr(type=BOOL, evidence=tuple(evidence), args=tuple(args))


def or_(*args: Expr, evidence: Sequence[EvidenceRef] = ()) -> Expr:
    return OrExpr(type=BOOL, evidence=tuple(evidence), args=tuple(args))


def implies(left: Expr, right: Expr, evidence: Sequence[EvidenceRef] = ()) -> Expr:
    return ImpliesExpr(type=BOOL, evidence=tuple(evidence), args=(left, right))


def cmp(op: str, left: Expr, right: Expr, evidence: Sequence[EvidenceRef] = ()) -> Expr:
    """Build eq / lt / le / gt / ge."""
    if op not in ("eq", "lt", "le", "gt", "ge"):
        raise ValueError(f"unsupported comparison operator {op!r}")
    return CmpExpr(type=BOOL, evidence=tuple(evidence), op=op, args=(left, right))


def gt(left: Expr, right: Expr, evidence: Sequence[EvidenceRef] = ()) -> Expr:
    return cmp("gt", left, right, evidence)


def le(left: Expr, right: Expr, evidence: Sequence[EvidenceRef] = ()) -> Expr:
    return cmp("le", left, right, evidence)


def lt(left: Expr, right: Expr, evidence: Sequence[EvidenceRef] = ()) -> Expr:
    return cmp("lt", left, right, evidence)


def ge(left: Expr, right: Expr, evidence: Sequence[EvidenceRef] = ()) -> Expr:
    return cmp("ge", left, right, evidence)


def eq(left: Expr, right: Expr, evidence: Sequence[EvidenceRef] = ()) -> Expr:
    return cmp("eq", left, right, evidence)


def add(*args: Expr, type_: ValueType, evidence: Sequence[EvidenceRef] = ()) -> Expr:
    return AddExpr(type=type_, evidence=tuple(evidence), args=tuple(args))


def sub(left: Expr, right: Expr, type_: ValueType, evidence: Sequence[EvidenceRef] = ()) -> Expr:
    return SubExpr(type=type_, evidence=tuple(evidence), args=(left, right))


def mul_const(
    left: Expr,
    constant: int,
    type_: ValueType,
    evidence: Sequence[EvidenceRef] = (),
) -> Expr:
    """Multiply by an integer literal constant (keeps arithmetic linear)."""
    return MulConstExpr(
        type=type_,
        evidence=tuple(evidence),
        args=(left, lit(constant, type_)),
    )


def zero(unit: str) -> ValueType:
    return ValueType(kind=ExprTypeKind.RATIONAL, unit=unit)
