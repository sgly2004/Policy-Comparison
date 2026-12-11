"""V2 validation: types, units, sources, variables and references.

Migrated from the V1 policy_comparison.validation module and
policy_comparison.compiler.units (baseline commit
2030a922b20db3970686a6a176162a719386a08e).

The one deliberate change: V1 refused to type check a rule whose symbols
were not yet in the global concept registry.  In V2 a rule is checked
against the *local* symbol table of its own bundle, so M1 can emit a symbol
that M2 has not normalised yet.  Nothing is weakened: an undeclared symbol
is still an error, it is simply checked against the bundle instead of the
global registry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from .logic import Expr, Rule
from .types import (
    BOOL_TYPE,
    Binder,
    ExprTypeKind,
    ScopedSymbol,
    SourceRef,
    ValueType,
)

# --------------------------------------------------------------------- units

#: currency unit -> fen
#:
#: The model writes the unit of the original text.  "万" and "亿" are
#: the units that the real procurement clauses use most often, so they
#: are converted exactly, never guessed.  A unit that is not in this
#: table is an error: an unknown unit is never silently read as a
#: currency amount.
_MONEY_SCALE: dict = {
    "fen": 1,
    "分": 1,
    "yuan": 100,
    "元": 100,
    "万元": 100 * 10000,
    "亿元": 100 * 100000000,
    "万": 100 * 10000,
    "亿": 100 * 100000000,
    "rmb": 100,
    "cny": 100,
}

_DURATION_UNITS = {
    "day": "day",
    "天": "day",
    "日": "day",
    "month": "month",
    "月": "month",
    "year": "year",
    "年": "year",
}

_RATIO_UNITS = {"percent": "percent", "%": "percent", "百分比": "percent"}

_COUNT_UNITS = ("个", "次", "件", "项", "份", "count", "items")


def normalize_unit(raw: Optional[str]):
    """Normalise a unit string; return (canonical unit, type family).

    An unknown unit returns (None, UNKNOWN) so that the caller marks the
    expression unresolved instead of guessing a dimension.
    """
    if raw is None:
        return None, ExprTypeKind.UNKNOWN
    unit = raw.strip()
    if not unit:
        return None, ExprTypeKind.UNKNOWN
    if unit in _MONEY_SCALE:
        return "fen", ExprTypeKind.RATIONAL
    if unit in _DURATION_UNITS:
        return _DURATION_UNITS[unit], ExprTypeKind.DURATION
    if unit in _RATIO_UNITS:
        return "percent", ExprTypeKind.RATIONAL
    if unit in _COUNT_UNITS:
        return "count", ExprTypeKind.INT
    if unit == "fen":
        return "fen", ExprTypeKind.RATIONAL
    if unit in ("day", "month", "year"):
        return unit, ExprTypeKind.DURATION
    if unit == "percent":
        return "percent", ExprTypeKind.RATIONAL
    if unit == "count":
        return "count", ExprTypeKind.INT
    return None, ExprTypeKind.UNKNOWN


def money_in_fen(value, raw_unit: str) -> Optional[int]:
    """Convert an amount into fen; None when the unit is unknown."""
    scale = _MONEY_SCALE.get(raw_unit.strip())
    if scale is None:
        return None
    from decimal import Decimal

    return int(Decimal(str(value)) * scale)


def harmonise_money(left, right) -> tuple:
    """Give two money amounts the same unit, exactly.

    Both sides are converted into fen, so a comparison of "100 wan" with
    "1000000 yuan" is decided on the value and not on the spelling.  The
    conversion is exact: no rounding, no floating point.
    """
    left_value, left_unit = left
    right_value, right_unit = right
    left_fen = money_in_fen(left_value, left_unit)
    right_fen = money_in_fen(right_value, right_unit)
    if left_fen is None or right_fen is None:
        return left, right
    return left_fen, right_fen


# ------------------------------------------------------------------- issues


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    path: str = ""

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "path": self.path}


@dataclass
class ValidationReport:
    issues: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def add(self, code: str, message: str, path: str = "") -> None:
        self.issues.append(ValidationIssue(code, message, path))

    def codes(self) -> list:
        return sorted({i.code for i in self.issues})

    def to_dict(self) -> dict:
        return {"ok": self.ok, "issues": [i.to_dict() for i in self.issues]}


# ------------------------------------------------------------- symbol table


class SymbolTable:
    """The symbols a rule may reference.

    For a local bundle this is the bundle's own concepts.  For a snapshot
    it is the canonical symbols.  The table maps a symbol id to its
    signature so that applications can be arity and type checked.
    """

    def __init__(self, symbols: Iterable[ScopedSymbol] = ()) -> None:
        self.by_id: dict = {}
        for symbol in symbols:
            self.by_id[symbol.local_id] = symbol

    def __contains__(self, symbol_id: str) -> bool:
        return symbol_id in self.by_id

    def get(self, symbol_id: str) -> Optional[ScopedSymbol]:
        return self.by_id.get(symbol_id)

    def signature(self, symbol_id: str) -> Optional[object]:
        symbol = self.by_id.get(symbol_id)
        return symbol.signature if symbol is not None else None

    def kind(self, symbol_id: str) -> Optional[str]:
        symbol = self.by_id.get(symbol_id)
        return symbol.kind.value if symbol is not None else None

    def add(self, symbol: ScopedSymbol) -> None:
        self.by_id[symbol.local_id] = symbol


# ------------------------------------------------------------------ checker


class RuleValidator:
    """Type, unit, variable, reference and source validation of rules."""

    def __init__(self, table: SymbolTable, source_texts: Optional[dict] = None) -> None:
        self.table = table
        self.source_texts = source_texts or {}

    # -- public ---------------------------------------------------------

    def validate_rule(self, rule: Rule) -> ValidationReport:
        report = ValidationReport()
        self._check_binders(rule, report)
        for expr in rule.all_exprs():
            self._check_expr(expr, rule, report)
        self._check_sources(rule, report)
        if rule.kind.value == "norm":
            if rule.consequent is None or rule.consequent.type.kind is not ExprTypeKind.BOOL:
                report.add(
                    "norm_consequent_not_bool",
                    "rule " + rule.rule_id + " has no Boolean consequent",
                    rule.rule_id,
                )
            if rule.activation is None or rule.activation.type.kind is not ExprTypeKind.BOOL:
                report.add(
                    "norm_activation_not_bool",
                    "rule " + rule.rule_id + " has no Boolean activation",
                    rule.rule_id,
                )
        if rule.formula.type.kind is not ExprTypeKind.BOOL:
            report.add(
                "formula_not_bool",
                "rule " + rule.rule_id + " has a non-Boolean formula",
                rule.rule_id,
            )
        if rule.kind.value == "norm":
            self._check_projection(rule, report)
        return report

    def validate_rules(self, rules: Sequence[Rule]) -> ValidationReport:
        report = ValidationReport()
        for rule in rules:
            sub = self.validate_rule(rule)
            report.issues.extend(sub.issues)
        return report

    # -- internals ------------------------------------------------------

    def _check_projection(self, rule: Rule, report: ValidationReport) -> None:
        """The activation and the consequent must agree with the formula.

        The formula is the single source of the semantic content: a rule
        whose internal representation disagrees with its formula would be
        read differently by the solver and by the report.
        """
        from .logic import norm_projection
        from .rewrite import render_term

        try:
            guard, consequent = norm_projection(rule)
        except ValueError as exc:
            report.add("formula_not_implication", str(exc), rule.rule_id)
            return
        if rule.activation is not None and render_term(rule.activation) != render_term(guard):
            report.add(
                "activation_disagrees_with_formula",
                "rule " + rule.rule_id + ": the activation is not the guard of the formula",
                rule.rule_id,
            )
        if rule.consequent is not None and render_term(rule.consequent) != render_term(consequent):
            report.add(
                "consequent_disagrees_with_formula",
                "rule " + rule.rule_id + ": the consequent is not the body of the formula",
                rule.rule_id,
            )

    def _check_binders(self, rule: Rule, report: ValidationReport) -> None:
        declared = {b.name for b in rule.binders}
        used: set = set()
        for expr in rule.all_exprs():
            self._collect_vars(expr, used)
        for name in sorted(used - declared):
            report.add(
                "undeclared_variable",
                "rule " + rule.rule_id + " uses undeclared variable " + name,
                rule.rule_id,
            )

    def _collect_vars(self, expr: Expr, out: set) -> None:
        if expr.op == "var":
            out.add(expr.name)
        for arg in expr.args:
            self._collect_vars(arg, out)

    def _check_expr(self, expr: Expr, rule: Rule, report: ValidationReport) -> None:
        op = expr.op
        if op == "apply":
            symbol = self.table.get(expr.symbol_id)
            if symbol is None:
                report.add(
                    "undeclared_symbol",
                    "rule " + rule.rule_id + " references undeclared symbol " + expr.symbol_id,
                    rule.rule_id,
                )
                return
            signature = symbol.signature
            if signature is not None:
                if len(expr.args) != signature.arity:
                    report.add(
                        "arity_mismatch",
                        "symbol "
                        + expr.symbol_id
                        + " expects "
                        + str(signature.arity)
                        + " arguments but got "
                        + str(len(expr.args)),
                        rule.rule_id,
                    )
                else:
                    for index, arg in enumerate(expr.args):
                        param = signature.params[index]
                        if not param.type.compatible_with(arg.type):
                            report.add(
                                "argument_type_mismatch",
                                "argument "
                                + str(index)
                                + " of "
                                + expr.symbol_id
                                + " expects "
                                + param.type.kind.value
                                + " but got "
                                + arg.type.kind.value,
                                rule.rule_id,
                            )
            if symbol.kind.value in ("action", "predicate") and expr.type.kind is not ExprTypeKind.BOOL:
                report.add(
                    "non_boolean_application",
                    "symbol " + expr.symbol_id + " must be applied in a Boolean position",
                    rule.rule_id,
                )
        elif op in ("and", "or", "implies"):
            for arg in expr.args:
                if arg.type.kind is not ExprTypeKind.BOOL:
                    report.add(
                        "non_boolean_argument",
                        "rule " + rule.rule_id + " uses a non-Boolean operand of " + op,
                        rule.rule_id,
                    )
        elif op == "not":
            if expr.args[0].type.kind is not ExprTypeKind.BOOL:
                report.add(
                    "non_boolean_argument",
                    "rule " + rule.rule_id + " negates a non-Boolean operand",
                    rule.rule_id,
                )
        elif op in ("eq", "lt", "le", "gt", "ge"):
            left, right = expr.args[0], expr.args[1]
            if left.type.kind is ExprTypeKind.RATIONAL and right.type.kind is ExprTypeKind.RATIONAL:
                if (
                    left.type.unit
                    and right.type.unit
                    and left.type.unit != right.type.unit
                ):
                    report.add(
                        "unit_mismatch",
                        "rule "
                        + rule.rule_id
                        + " compares "
                        + str(left.type.unit)
                        + " with "
                        + str(right.type.unit),
                        rule.rule_id,
                    )
        elif op == "literal":
            if expr.type.kind is ExprTypeKind.RATIONAL:
                if not expr.unit:
                    report.add(
                        "missing_unit",
                        "rule " + rule.rule_id + " has a rational literal without a unit",
                        rule.rule_id,
                    )
                else:
                    canonical, kind = normalize_unit(expr.unit)
                    if canonical is None:
                        report.add(
                            "unknown_unit",
                            "rule " + rule.rule_id + " uses the unknown unit " + expr.unit,
                            rule.rule_id,
                        )
                    elif kind is not ExprTypeKind.RATIONAL:
                        report.add(
                            "unit_type_mismatch",
                            "rule " + rule.rule_id + " uses " + expr.unit + " as a rational",
                            rule.rule_id,
                        )
        for arg in expr.args:
            self._check_expr(arg, rule, report)

    def _check_sources(self, rule: Rule, report: ValidationReport) -> None:
        for ref in rule.source_refs:
            self._check_source_ref(ref, rule, report)

    def _check_source_ref(self, ref: SourceRef, rule: Rule, report: ValidationReport) -> None:
        text = self.source_texts.get(ref.item_id)
        if text is None:
            return
        quote = ref.quote.strip()
        if not quote:
            report.add(
                "missing_quote",
                "rule " + rule.rule_id + " has a source ref without a quote",
                rule.rule_id,
            )
            return
        if quote not in text:
            report.add(
                "quote_not_in_source",
                "rule "
                + rule.rule_id
                + " cites a quote that is not present in the original text of "
                + ref.item_id,
                rule.rule_id,
            )
            return
        if ref.span is None:
            report.add(
                "unanchored_quote",
                "rule " + rule.rule_id + " cites a quote without a verified span",
                rule.rule_id,
            )
            return
        start = text.find(quote)
        if start != ref.span.start or start + len(quote) != ref.span.end:
            report.add(
                "span_mismatch",
                "rule "
                + rule.rule_id
                + " cites a span that does not match the quoted text of "
                + ref.item_id,
                rule.rule_id,
            )
