"""Static validation of the typed IR (Issue #1 / M0-01). 
Doc/02 requires that invalid or unsupported constructs return *structured*
errors and that illegal constructs never enter the solver. This module
implements the type / signature / unit / scope / exception / reference
checker. It never repairs a rule silently: every problem is reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from .errors import ErrorCode, ValidationIssue, ValidationReport
from .timepoints import TimePointError, arithmetic_result_type, parse_time_point
from .schemas import (
    Binder,
    Concept,
    Expr,
    ExprTypeKind,
    Modality,
    Norm,
    Relation,
    RelationType,
    RegistrySnapshot,
    Side,
    ValueType,
)


BOOLEAN_OPERATORS = {"and", "or", "implies", "not", "eq", "lt", "le", "gt", "ge"}


@dataclass
class _Ctx:
    """Validation context for one norm."""

    norm: Norm
    snapshot: RegistrySnapshot
    issues: list[ValidationIssue] = field(default_factory=list)

    def add(
        self,
        code: ErrorCode,
        message: str,
        path: str = "",
        detail: Optional[str] = None,
    ) -> None:
        self.issues.append(
            ValidationIssue(
                code=code,
                message=message,
                path=path,
                rule_id=self.norm.rule_id,
                item_id=self.norm.item_ids[0] if self.norm.item_ids else None,
                detail=detail,
            )
        )


def _type_of(expr: Expr) -> ValueType:
    return expr.type


def _binder_types(norm: Norm) -> dict[str, ValueType]:
    return {b.name: b.type for b in norm.binders}


def _check_expr(
    expr: Expr,
    ctx: _Ctx,
    binders: dict[str, ValueType],
    path: str,
    concepts: dict[str, Concept],
) -> None:
    """Recursively type-check one expression subtree."""
    # 1. every node must carry provenance
    if not expr.has_evidence:
        ctx.add(
            ErrorCode.MISSING_SOURCE,
            "expression node has no evidence (source span or explicit note)",
            path,
        )

    op = expr.op

    if op == "literal":
        v = expr.value
        if isinstance(v, bool):
            if expr.type.kind is not ExprTypeKind.BOOL:
                ctx.add(
                    ErrorCode.TYPE_MISMATCH,
                    f"boolean literal typed as {expr.type.kind.value}",
                    path,
                )
        elif isinstance(v, int):
            # a duration is expressed as an integer count of its unit (30 days)
            if expr.type.kind not in (
                ExprTypeKind.INT,
                ExprTypeKind.RATIONAL,
                ExprTypeKind.DURATION,
            ):
                ctx.add(
                    ErrorCode.TYPE_MISMATCH,
                    f"integer literal typed as {expr.type.kind.value}",
                    path,
                )
        elif isinstance(v, str):
            if expr.type.kind is ExprTypeKind.ENUM:
                if expr.type.domain and v not in expr.type.domain:
                    ctx.add(
                        ErrorCode.INVALID_ENUM_DOMAIN,
                        f"literal {v!r} not in enum domain",
                        path,
                    )
            elif expr.type.kind is ExprTypeKind.TIME_POINT:
                try:
                    parse_time_point(v)
                except TimePointError as exc:
                    ctx.add(
                        ErrorCode.TYPE_MISMATCH,
                        f"invalid time point literal: {exc}",
                        path,
                    )
            else:
                ctx.add(
                    ErrorCode.TYPE_MISMATCH,
                    f"string literal typed as {expr.type.kind.value}",
                    path,
                )
        return

    if op == "var":
        if expr.name not in binders:
            ctx.add(
                ErrorCode.UNBOUND_VARIABLE,
                f"variable {expr.name!r} is not bound by any binder",
                path,
            )
        else:
            bt = binders[expr.name]
            if not bt.compatible_with(expr.type):
                ctx.add(
                    ErrorCode.TYPE_MISMATCH,
                    f"variable {expr.name!r} declared {expr.type.kind.value} but binder says {bt.kind.value}",
                    path,
                )
        return

    if op == "apply":
        concept = concepts.get(expr.symbol_id)
        if concept is None:
            ctx.add(
                ErrorCode.UNKNOWN_SYMBOL,
                f"symbol {expr.symbol_id!r} is not in the registry snapshot",
                path,
            )
            for i, a in enumerate(expr.args):
                _check_expr(a, ctx, binders, f"{path}.args[{i}]", concepts)
            return
        sig = concept.signature
        if sig is None:
            if expr.args:
                ctx.add(
                    ErrorCode.ARITY_MISMATCH,
                    f"symbol {expr.symbol_id!r} has no signature but got {len(expr.args)} args",
                    path,
                )
        else:
            if len(sig.params) != len(expr.args):
                ctx.add(
                    ErrorCode.ARITY_MISMATCH,
                    f"symbol {expr.symbol_id!r} expects {len(sig.params)} args, got {len(expr.args)}",
                    path,
                )
            else:
                for i, (p, a) in enumerate(zip(sig.params, expr.args)):
                    if not p.type.compatible_with(a.type):
                        ctx.add(
                            ErrorCode.TYPE_MISMATCH,
                            f"argument {i} of {expr.symbol_id!r}: expected {p.type.kind.value}, got {a.type.kind.value}",
                            f"{path}.args[{i}]",
                        )
                    _check_expr(a, ctx, binders, f"{path}.args[{i}]", concepts)
            if not sig.returns.compatible_with(expr.type):
                ctx.add(
                    ErrorCode.TYPE_MISMATCH,
                    f"symbol {expr.symbol_id!r} returns {sig.returns.kind.value}, node typed {expr.type.kind.value}",
                    path,
                )
        return

    # generic operators: check arity, argument types and result type
    args = list(expr.args)

    if op == "not":
        if len(args) != 1:
            ctx.add(ErrorCode.ARITY_MISMATCH, f"not takes 1 arg, got {len(args)}", path)
        for i, a in enumerate(args):
            _check_expr(a, ctx, binders, f"{path}.args[{i}]", concepts)
            if a.type.kind is not ExprTypeKind.BOOL:
                ctx.add(
                    ErrorCode.TYPE_MISMATCH,
                    f"not expects boolean argument, got {a.type.kind.value}",
                    f"{path}.args[{i}]",
                )
        if expr.type.kind is not ExprTypeKind.BOOL:
            ctx.add(ErrorCode.TYPE_MISMATCH, "not must produce boolean", path)
        return

    if op in ("and", "or", "implies"):
        if len(args) < 2:
            ctx.add(
                ErrorCode.ARITY_MISMATCH,
                f"{op} takes at least 2 args, got {len(args)}",
                path,
            )
        for i, a in enumerate(args):
            _check_expr(a, ctx, binders, f"{path}.args[{i}]", concepts)
            if a.type.kind is not ExprTypeKind.BOOL:
                ctx.add(
                    ErrorCode.TYPE_MISMATCH,
                    f"{op} expects boolean arguments, got {a.type.kind.value}",
                    f"{path}.args[{i}]",
                )
        if expr.type.kind is not ExprTypeKind.BOOL:
            ctx.add(ErrorCode.TYPE_MISMATCH, f"{op} must produce boolean", path)
        return

    if op in ("eq", "lt", "le", "gt", "ge"):
        if len(args) != 2:
            ctx.add(ErrorCode.ARITY_MISMATCH, f"{op} takes 2 args, got {len(args)}", path)
        for i, a in enumerate(args):
            _check_expr(a, ctx, binders, f"{path}.args[{i}]", concepts)
        if len(args) == 2:
            a, b = args
            if a.type.kind is ExprTypeKind.ENUM or b.type.kind is ExprTypeKind.ENUM:
                if not a.type.compatible_with(b.type):
                    ctx.add(
                        ErrorCode.TYPE_MISMATCH,
                        "enum comparison across incompatible domains",
                        path,
                    )
            elif a.type.kind in (ExprTypeKind.RATIONAL, ExprTypeKind.DURATION):
                if a.type.unit != b.type.unit:
                    ctx.add(
                        ErrorCode.UNIT_CONFLICT,
                        f"comparing {a.type.unit} with {b.type.unit}",
                        path,
                    )
            elif a.type.kind is not b.type.kind:
                ctx.add(
                    ErrorCode.TYPE_MISMATCH,
                    f"comparing {a.type.kind.value} with {b.type.kind.value}",
                    path,
                )
            if op == "eq" and a.type.kind is ExprTypeKind.BOOL:
                ctx.add(
                    ErrorCode.TYPE_MISMATCH,
                    "boolean equality must use equivalence, not eq on predicates",
                    path,
                )
        if expr.type.kind is not ExprTypeKind.BOOL:
            ctx.add(ErrorCode.TYPE_MISMATCH, f"{op} must produce boolean", path)
        return

    if op in ("add", "sub"):
        if len(args) < 2:
            ctx.add(
                ErrorCode.ARITY_MISMATCH,
                f"{op} takes at least 2 args, got {len(args)}",
                path,
            )
        for i, a in enumerate(args):
            _check_expr(a, ctx, binders, f"{path}.args[{i}]", concepts)
            # 类型组合判定交给下面的统一规则: 数值加减要求同单位,
            # 时间点加减按 timepoints 的统一语义, 不能在这里把时间点挡掉
        if all(a.type.kind in (ExprTypeKind.INT, ExprTypeKind.RATIONAL) for a in args):
            if len(args) >= 2:
                units = {a.type.unit for a in args}
                if len(units) > 1:
                    ctx.add(
                        ErrorCode.UNIT_CONFLICT,
                        f"{op} mixes units {sorted(u for u in units if u)}",
                        path,
                    )
            if expr.type.kind not in (ExprTypeKind.INT, ExprTypeKind.RATIONAL):
                ctx.add(ErrorCode.TYPE_MISMATCH, f"{op} must produce a number", path)
            return
        # 时间点与时长的加减: 规则集中在 timepoints, M0 / 求值器 / 两端求解器共用
        if len(args) != 2:
            ctx.add(ErrorCode.TYPE_MISMATCH, f"{op} must produce a number", path)
            return
        result = arithmetic_result_type(op, args[0].type, args[1].type)
        if result is None:
            ctx.add(
                ErrorCode.TYPE_MISMATCH,
                f"{op} is not defined for {args[0].type.kind.value}"
                f" and {args[1].type.kind.value}",
                path,
            )
        elif not result.compatible_with(expr.type):
            ctx.add(
                ErrorCode.TYPE_MISMATCH,
                f"{op} produces {result.kind.value} but the node is typed"
                f" {expr.type.kind.value}",
                path,
            )
        return

    if op == "mul_const":
        if len(args) != 2:
            ctx.add(ErrorCode.ARITY_MISMATCH, f"mul_const takes 2 args, got {len(args)}", path)
        for i, a in enumerate(args):
            _check_expr(a, ctx, binders, f"{path}.args[{i}]", concepts)
        if len(args) == 2:
            a, b = args
            if not (a.type.kind in (ExprTypeKind.INT, ExprTypeKind.RATIONAL) and b.op == "literal" and isinstance(b.value, int) and not isinstance(b.value, bool)):
                ctx.add(
                    ErrorCode.NON_LINEAR,
                    "mul_const requires a numeric operand and an integer literal constant",
                    path,
                )
            elif a.type.kind is ExprTypeKind.RATIONAL and b.value != 1:
                # scaling a money amount by an integer constant is still linear,
                # but the unit must stay the same.
                pass
        if expr.type.kind not in (ExprTypeKind.INT, ExprTypeKind.RATIONAL):
            ctx.add(ErrorCode.TYPE_MISMATCH, "mul_const must produce a number", path)
        return

    ctx.add(
        ErrorCode.UNSUPPORTED_CONSTRUCT,
        f"unsupported operator {op!r}",
        path,
    )


def validate_norm(
    norm: Norm,
    snapshot: RegistrySnapshot,
    known_item_ids: Optional[Iterable[str]] = None,
) -> ValidationReport:
    """Validate a single Norm against a registry snapshot."""
    concepts = snapshot.concept_map()
    ctx = _Ctx(norm=norm, snapshot=snapshot)
    binders = _binder_types(norm)

    # 1. item references must exist
    if known_item_ids is not None:
        known = set(known_item_ids)
        for item_id in norm.item_ids:
            if item_id not in known:
                ctx.add(
                    ErrorCode.UNKNOWN_ITEM,
                    f"norm references unknown item {item_id!r}",
                    "item_ids",
                )

    # 2. binders: enum domains must be non-empty and distinct
    for b in norm.binders:
        if b.domain is not None:
            if not b.domain:
                ctx.add(
                    ErrorCode.INVALID_ENUM_DOMAIN,
                    f"binder {b.name!r} has an empty finite domain",
                    "binders",
                )
            elif len(set(b.domain)) != len(b.domain):
                ctx.add(
                    ErrorCode.INVALID_ENUM_DOMAIN,
                    f"binder {b.name!r} has duplicate domain values",
                    "binders",
                )

    # 3. scope / condition must be boolean
    if norm.scope is not None:
        if norm.scope.type.kind is not ExprTypeKind.BOOL:
            ctx.add(
                ErrorCode.TYPE_MISMATCH,
                "scope must be boolean",
                "scope",
            )
        _check_expr(norm.scope, ctx, binders, "scope", concepts)
    if norm.condition is not None:
        if norm.condition.type.kind is not ExprTypeKind.BOOL:
            ctx.add(
                ErrorCode.TYPE_MISMATCH,
                "condition must be boolean",
                "condition",
            )
        _check_expr(norm.condition, ctx, binders, "condition", concepts)

    # 4. consequent: obligation / prohibition / permission require a boolean consequent
    if norm.modality in (Modality.OBLIGATION, Modality.PROHIBITION, Modality.PERMISSION):
        if norm.consequent.type.kind is not ExprTypeKind.BOOL:
            ctx.add(
                ErrorCode.TYPE_MISMATCH,
                f"{norm.modality.value} consequent must be a boolean predicate",
                "consequent",
            )
    _check_expr(norm.consequent, ctx, binders, "consequent", concepts)

    # 5. exceptions
    known_rule_ids = set()
    for i, exc in enumerate(norm.exceptions):
        if exc.condition.type.kind is not ExprTypeKind.BOOL:
            ctx.add(
                ErrorCode.EXCEPTION_MALFORMED,
                "exception condition must be boolean",
                f"exceptions[{i}].condition",
            )
        _check_expr(exc.condition, ctx, binders, f"exceptions[{i}].condition", concepts)
        if exc.authorization is not None:
            if exc.authorization.type.kind is not ExprTypeKind.BOOL:
                ctx.add(
                    ErrorCode.EXCEPTION_MALFORMED,
                    "exception authorisation must be boolean",
                    f"exceptions[{i}].authorization",
                )
            _check_expr(
                exc.authorization,
                ctx,
                binders,
                f"exceptions[{i}].authorization",
                concepts,
            )
        if not exc.evidence:
            ctx.add(
                ErrorCode.MISSING_SOURCE,
                f"exception {exc.id!r} has no evidence",
                f"exceptions[{i}]",
            )

    # 6. OR must not be split into separate obligations (Doc/02)
    if norm.modality is Modality.OBLIGATION and norm.consequent.op == "or":
        # A disjunctive consequent inside one norm is fine, but the compiler
        # must not have emitted one obligation per disjunct. That is detected
        # at the rule-set level by check_rule_set().
        pass

    # 7. validated norms must carry provenance overall
    if not norm.evidence:
        ctx.add(
            ErrorCode.MISSING_SOURCE,
            f"norm {norm.rule_id!r} carries no evidence",
            "evidence",
        )

    # 8. background facts must not be external rules (circular proof)
    if norm.side is Side.EXTERNAL and norm.modality is Modality.CONSTITUTIVE:
        # constitutive rules are allowed but must not act as the background B
        # of themselves; the solver enforces that separately.
        pass

    return ValidationReport(issues=tuple(ctx.issues))


def check_rule_set(
    norms: Iterable[Norm],
    snapshot: RegistrySnapshot,
    known_item_ids: Optional[Iterable[str]] = None,
) -> ValidationReport:
    """Cross-rule checks that a single-norm check cannot make. 
    Notably: an OR in the source must not have been split into several
    obligations. Two obligations that share the *same* item and the same
    consequent span are treated as a mis-split.
    """
    report = ValidationReport()
    norms = list(norms)
    obligations: dict[tuple, list[Norm]] = {}
    for n in norms:
        if n.modality is not Modality.OBLIGATION:
            continue
        key = (n.item_ids[0] if n.item_ids else "", _span_key(n))
        obligations.setdefault(key, []).append(n)
    for (item_id, span_key), group in obligations.items():
        if len(group) > 1 and span_key:
            report = report.merge(
                ValidationReport(
                    issues=(
                        ValidationIssue(
                            code=ErrorCode.OR_MIS_SPLIT,
                            message=(
                                "multiple obligations share the same item and consequent span; "
                                "a disjunctive clause must not be split into separate obligations"
                            ),
                            path="consequent",
                            rule_id=group[0].rule_id,
                            item_id=item_id or None,
                            detail=f"{len(group)} rules: "
                            + ", ".join(g.rule_id for g in group),
                        ),
                    ),
                )
            )
    return report


def _span_key(norm: Norm) -> str:
    """A stable key for the source anchor of a norm consequent."""
    for ev in norm.evidence:
        if ev.span is not None:
            return f"{ev.span.basis}:{ev.span.start}:{ev.span.end}"
    return ""


def validate_snapshot(snapshot: RegistrySnapshot) -> ValidationReport:
    """Structural checks on the registry snapshot itself."""
    report = ValidationReport()
    concepts = snapshot.concept_map()
    issues: list[ValidationIssue] = []
    for c in snapshot.concepts:
        if c.replaced_by and c.replaced_by not in concepts:
            issues.append(
                ValidationIssue(
                    code=ErrorCode.UNKNOWN_SYMBOL,
                    message=f"concept {c.id!r} redirects to unknown {c.replaced_by!r}",
                    path="replaced_by",
                )
            )
    for r in snapshot.relations:
        if r.lhs not in concepts:
            issues.append(
                ValidationIssue(
                    code=ErrorCode.UNKNOWN_SYMBOL,
                    message=f"relation {r.id!r} references unknown lhs {r.lhs!r}",
                    path="lhs",
                )
            )
        if r.rhs not in concepts:
            issues.append(
                ValidationIssue(
                    code=ErrorCode.UNKNOWN_SYMBOL,
                    message=f"relation {r.id!r} references unknown rhs {r.rhs!r}",
                    path="rhs",
                )
            )
        if r.type is RelationType.SUBCLASS and r.lhs == r.rhs:
            issues.append(
                ValidationIssue(
                    code=ErrorCode.UNKNOWN_SYMBOL,
                    message=f"relation {r.id!r} is a self-subclass",
                    path="type",
                )
            )
    for m in snapshot.mentions:
        if m.concept_id and m.concept_id not in concepts:
            issues.append(
                ValidationIssue(
                    code=ErrorCode.UNKNOWN_SYMBOL,
                    message=f"mention binds unknown concept {m.concept_id!r}",
                    path="concept_id",
                )
            )
        for cid in m.candidate_ids:
            if cid not in concepts:
                issues.append(
                    ValidationIssue(
                        code=ErrorCode.UNKNOWN_SYMBOL,
                        message=f"mention candidate references unknown concept {cid!r}",
                        path="candidate_ids",
                    )
                )
    return ValidationReport(issues=tuple(issues))
