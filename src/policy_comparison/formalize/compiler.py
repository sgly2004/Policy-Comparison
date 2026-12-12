"""V2 M1: the deterministic compiler from the model answer to the typed AST.

The compiler never calls a model.  It turns the JSON of one formalisation
call into the typed AST of core.logic and checks it:

* every referenced concept id exists and has a compatible arity, and the
  concept ids of the answer are rewritten to the local ids of the bundle;
* every formula node has a well defined type, the unit of a value decides
  its dimension, and the two operands of a comparison have the same type;
* every quote is anchored back into the original text, so that every rule
  can be traced to the source;
* the structure of a norm rule is normalised: the activation, the
  condition, the consequent and the exceptions become one formula.

Everything that cannot be checked becomes an explicit error.  The caller
turns the errors into a repair request that carries the error message back
to the model; when the repair also fails the clause is marked partial or
failed -- never silently accepted.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any, Optional

from ..core.logic import Expr, Rule
from ..core.source import AtomicClause, anchor_quote
from ..core.types import (
    BOOL_TYPE,
    Binder,
    ConceptKind,
    ExprTypeKind,
    Modality,
    ParamSpec,
    QUANTIFICATIONS,
    RuleKind,
    Signature,
    SourceRef,
    ValueType,
)
from ..core.validate import comparable_operands, money_in_fen, normalize_unit
from .schema import empty_bundle_status_errors


class CompileError(Exception):
    """A structural or type error in the model answer."""

    def __init__(self, errors: list) -> None:
        super().__init__("; ".join(str(e) for e in errors[:5]))
        self.errors = list(errors)


_TYPE_BY_NAME = {
    "bool": ExprTypeKind.BOOL,
    "entity_type": ExprTypeKind.ENTITY_TYPE,
    "entity": ExprTypeKind.ENTITY_TYPE,
    "int": ExprTypeKind.INT,
    "rational": ExprTypeKind.RATIONAL,
    "enum": ExprTypeKind.ENUM,
    "time_point": ExprTypeKind.TIME_POINT,
    "duration": ExprTypeKind.DURATION,
    "unknown": ExprTypeKind.UNKNOWN,
}

_BOOLEAN_KINDS = ("predicate", "action")

_NUMERIC_KINDS = (
    ExprTypeKind.INT,
    ExprTypeKind.RATIONAL,
    ExprTypeKind.DURATION,
    ExprTypeKind.TIME_POINT,
)


def _value_type(name: Any, unit: Optional[str] = None, domain: Any = None) -> ValueType:
    kind_name = str(name or "unknown").strip().lower()
    kind = _TYPE_BY_NAME.get(kind_name, ExprTypeKind.UNKNOWN)
    if kind is ExprTypeKind.ENUM:
        values = tuple(str(v) for v in (domain or ()))
        if not values:
            return ValueType(kind=ExprTypeKind.UNKNOWN)
        return ValueType(kind=kind, domain=values)
    if kind in (ExprTypeKind.RATIONAL, ExprTypeKind.DURATION, ExprTypeKind.TIME_POINT):
        if unit is None or not str(unit).strip():
            # a numeric type without a unit: the dimension is known, the
            # unit is not.  This is not the same as an unknown type: the
            # comparison of two such numbers is still meaningful.
            return ValueType(kind=kind)
        canonical, family = normalize_unit(unit)
        if canonical is None:
            return ValueType(kind=ExprTypeKind.UNKNOWN)
        return ValueType(
            kind=family if family is not ExprTypeKind.UNKNOWN else kind,
            unit=None if family is ExprTypeKind.INT else canonical,
        )
    return ValueType(kind=kind)


def _convert_rational(value: Any, raw_unit: Optional[str]) -> tuple:
    """Convert a rational literal into the canonical unit.

    Money is converted into fen with an exact integer result; percentages
    and counts keep their value.  An unknown unit is an error, never a
    guess.
    """
    canonical, family = normalize_unit(raw_unit)
    if canonical is None:
        raise CompileError(["the unit " + repr(raw_unit) + " is unknown"])
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise CompileError(["the literal value " + repr(value) + " is not a number"]) from exc
    if not number.is_finite():
        raise CompileError(["the literal value must be finite"])
    if canonical == "fen":
        scale = money_in_fen(1, raw_unit or "")
        if scale is None:
            raise CompileError(["the unit " + repr(raw_unit) + " is unknown"])
        return int(number * scale), canonical
    if canonical == "count":
        if number != number.to_integral_value():
            raise CompileError(["a count literal must be an integer"])
        return int(number), canonical
    return str(number.normalize()), canonical


def _Lit(value, type: ValueType) -> Expr:
    from ..core.logic import LiteralExpr

    return LiteralExpr(value=value, type=type, unit=type.unit)


def _Var(name: str, type: ValueType) -> Expr:
    from ..core.logic import VarExpr

    return VarExpr(name=name, type=type)


def _Apply(symbol_id: str, args: tuple, type: ValueType) -> Expr:
    from ..core.logic import ApplyExpr

    return ApplyExpr(symbol_id=symbol_id, args=args, type=type)


def _Bool(op: str, args: tuple) -> Expr:
    from ..core.logic import AndExpr, ImpliesExpr, NotExpr, OrExpr

    if op == "not":
        return NotExpr(args=args, type=BOOL_TYPE)
    if op == "and":
        return AndExpr(args=args, type=BOOL_TYPE)
    if op == "or":
        return OrExpr(args=args, type=BOOL_TYPE)
    return ImpliesExpr(args=args, type=BOOL_TYPE)


def _Cmp(op: str, args: tuple) -> Expr:
    """A comparison node.

    A comparison is NOT an implication.  The two must never be confused:
    "the amount is above 100 wan" is a relation between two numbers, and
    encoding it as an implication would make the solver compare the
    *truth* of the two sides instead of their values.
    """
    from ..core.logic import CmpExpr

    return CmpExpr(op=op, args=args, type=BOOL_TYPE)


def _Arith(op: str, args: tuple, type: ValueType) -> Expr:
    from ..core.logic import AddExpr, MulConstExpr, SubExpr

    if op == "add":
        return AddExpr(args=args, type=type)
    if op == "sub":
        return SubExpr(args=args, type=type)
    return MulConstExpr(args=args, type=type)


def _harmonise_units(left: Expr, right: Expr) -> tuple:
    """Give two numbers the same unit, when their kinds agree.

    The unit of a number whose unit is not stated is fixed by the
    other side of the comparison.  Two stated units that do not agree
    are left as they are: the type check of the operands reports them.
    """
    if left.type.kind is not right.type.kind:
        return left, right
    if left.type.kind not in (
        ExprTypeKind.RATIONAL,
        ExprTypeKind.DURATION,
        ExprTypeKind.TIME_POINT,
    ):
        return left, right
    left_unit = left.type.unit
    right_unit = right.type.unit
    if left_unit == right_unit:
        return left, right
    if left_unit and not right_unit:
        return left, _retype(right, left_unit)
    if right_unit and not left_unit:
        return _retype(left, right_unit), right
    return left, right


def _retype(expr: Expr, unit: str) -> Expr:
    """Give an expression the unit of the other side of the comparison.

    The kind follows the unit: the unit decides the dimension of the
    value, so a duration does not become a rational and a rational does
    not become a duration.
    """
    from ..core.logic import ExprAdapter

    canonical, family = normalize_unit(unit)
    kind = family if family is not ExprTypeKind.UNKNOWN else expr.type.kind
    data = expr.model_dump(mode="python")
    data["type"] = ValueType(kind=kind, unit=canonical or unit)
    if expr.op == "lit":
        data["unit"] = canonical or unit
    return ExprAdapter.rebuild(data)


def _conjuncts(expr: Expr) -> list:
    """The top level conjuncts of an expression."""
    if expr.op == "and":
        out: list = []
        for arg in expr.args:
            out.extend(_conjuncts(arg))
        return out
    return [expr]


def _holds_conjunct(guard: Expr, expr: Expr) -> bool:
    """Is the expression one of the conjuncts of the guard?

    The comparison is structural: the same rendering means the same
    propositional slot.  It is used to check the fields the model states
    next to the formula against the guard of the formula.
    """
    from ..core.rewrite import render_term

    wanted = render_term(expr)
    return any(render_term(conjunct) == wanted for conjunct in _conjuncts(guard))


def _exceptions_of(guard: Expr) -> list:
    """The conditions that the guard subtracts.

    A conjunct that is a negation is a condition that does not have to
    hold: it is the exception of the rule.  The exceptions are read off
    the formula, so that they can never disagree with it.
    """
    out: list = []
    for conjunct in _conjuncts(guard):
        if conjunct.op == "not" and len(conjunct.args) == 1:
            out.append(conjunct.args[0])
    return out


def _not(expr: Expr) -> Expr:
    """The negation of an expression."""
    return _Bool(op="not", args=(expr,))


class _Compiler:
    """One compiler run over one model answer."""

    def __init__(self, clause: AtomicClause, role: str) -> None:
        self.clause = clause
        self.role = role
        self.errors: list = []
        self.concepts: dict = {}
        self.signatures: dict = {}

    # -- helpers --------------------------------------------------------

    def fail(self, message: str) -> None:
        self.errors.append(message)

    def local_id(self, concept_id: str) -> str:
        return self.clause.item_id + "|" + self.role + "|" + concept_id

    def source_ref(self, quote: str) -> Optional[SourceRef]:
        """Anchor a quote in the original text of the clause."""
        if not quote or not quote.strip():
            return None
        span = anchor_quote(self.clause.text, quote)
        if span is None:
            return None
        return SourceRef(
            doc_id=self.clause.doc_id,
            doc_version=self.clause.doc_version,
            item_id=self.clause.item_id,
            article_path=self.clause.article_path,
            span=span,
            quote=quote.strip(),
            basis="item_text",
        )

    # -- concepts -------------------------------------------------------

    def compile_concepts(self, payload: list) -> list:
        from ..core.records import LocalConcept

        out: list = []
        for index, raw in enumerate(payload):
            if not isinstance(raw, dict):
                self.fail("concept " + str(index) + " is not an object")
                continue
            cid = str(raw.get("id") or ("c" + str(index)))
            kind_name = str(raw.get("kind") or "").strip().lower()
            try:
                kind = ConceptKind(kind_name)
            except ValueError:
                self.fail("concept " + cid + " has the unknown kind " + repr(kind_name))
                continue
            signature = self._signature(cid, kind_name, raw.get("signature"))
            if signature is False:
                continue
            self.signatures[cid] = signature
            evidence = []
            for item in raw.get("evidence") or []:
                quote = str((item or {}).get("quote") or "")
                ref = self.source_ref(quote)
                if ref is None:
                    self.fail(
                        "concept "
                        + cid
                        + " cites a quote that is not in the original text: "
                        + quote[:40]
                    )
                    continue
                evidence.append(ref)
            if not evidence:
                self.fail("concept " + cid + " has no evidence quote from the original text")
            out.append(
                LocalConcept(
                    local_id=self.local_id(cid),
                    item_id=self.clause.item_id,
                    role=self.role,
                    ordinal=index,
                    name=str(raw.get("name") or cid),
                    kind=kind,
                    definition=str(raw.get("definition") or ""),
                    signature=signature if isinstance(signature, Signature) else None,
                    scope=str(raw.get("scope") or ""),
                    validity="",
                    aliases=tuple(str(x) for x in (raw.get("aliases") or [])),
                    source_refs=tuple(evidence),
                    unresolved=tuple(str(x) for x in (raw.get("unresolved") or [])),
                )
            )
            self.concepts[cid] = out[-1]
        return out

    def _signature(self, cid: str, kind_name: str, raw_signature: Any):
        if not isinstance(raw_signature, dict):
            return None
        params = []
        for param in raw_signature.get("params") or []:
            if not isinstance(param, dict):
                self.fail("concept " + cid + " has a malformed parameter")
                return False
            name = str(param.get("name") or "")
            if not name:
                self.fail("concept " + cid + " has a parameter without a name")
                return False
            params.append(
                ParamSpec(
                    name=name,
                    type=_value_type(param.get("type"), param.get("unit"), param.get("domain")),
                )
            )
        returns_raw = raw_signature.get("returns")
        if isinstance(returns_raw, dict):
            returns = _value_type(
                returns_raw.get("type"), returns_raw.get("unit"), returns_raw.get("domain")
            )
        else:
            returns = _value_type(returns_raw)
        if kind_name in _BOOLEAN_KINDS and returns.kind is not ExprTypeKind.BOOL:
            if returns.kind is not ExprTypeKind.UNKNOWN:
                self.fail(
                    "concept " + cid + " is a " + kind_name + " but does not return bool; "
                    "an action or a predicate must be applied to its arguments and must "
                    "return true or false"
                )
        if kind_name == "attribute":
            if returns.kind is ExprTypeKind.BOOL:
                # An attribute is a measurable property: it carries a number.
                # A boolean attribute is a predicate and has to be declared
                # as one, because the solver would otherwise compare a
                # truth value with a threshold.
                self.fail(
                    "concept " + cid + " is an attribute but returns bool; an attribute "
                    "carries a number (declare it as a predicate if it is a yes/no "
                    "property, and put the threshold in the formula as a comparison)"
                )
            elif returns.kind not in _NUMERIC_KINDS + (ExprTypeKind.UNKNOWN,):
                self.fail(
                    "concept " + cid + " is an attribute but returns " + returns.kind.value
                )
        if kind_name == "entity_type":
            # An entity type is a class of things, not a number and not a
            # truth value.  It may only be applied to the entity it
            # classifies, and it must not carry a threshold.
            if returns.kind not in (ExprTypeKind.BOOL, ExprTypeKind.ENTITY_TYPE, ExprTypeKind.UNKNOWN):
                self.fail(
                    "concept " + cid + " is an entity type but returns " + returns.kind.value
                )
        return Signature(params=tuple(params), returns=returns)

    # -- expressions ----------------------------------------------------

    def compile_expr(
        self,
        node: Any,
        binders: dict,
        path: str = "formula",
    ) -> Optional[Expr]:
        if node is None:
            return None
        if not isinstance(node, dict):
            self.fail(path + " is not an object")
            return None
        op = str(node.get("op") or "")
        if op == "lit":
            return self._compile_literal(node, path)
        if op == "var":
            name = str(node.get("name") or "")
            binder = binders.get(name)
            if binder is None:
                self.fail(path + " uses the undeclared variable " + repr(name))
                return None
            return _Var(name=name, type=binder.type)
        if op == "apply":
            symbol = str(node.get("symbol") or "")
            if symbol not in self.concepts:
                self.fail(path + " references the unknown concept " + repr(symbol))
                return None
            args = []
            for index, arg in enumerate(node.get("args") or []):
                compiled = self.compile_expr(arg, binders, path + ".args[" + str(index) + "]")
                if compiled is None:
                    return None
                args.append(compiled)
            signature = self.signatures.get(symbol)
            if signature is not None and signature.arity != len(args):
                self.fail(
                    "concept "
                    + symbol
                    + " expects "
                    + str(signature.arity)
                    + " arguments but "
                    + str(len(args))
                    + " were given; apply it to exactly the variables of its signature ("
                    + ", ".join(param.name for param in signature.params)
                    + ")"
                )
                return None
            returns = signature.returns if signature is not None else BOOL_TYPE
            return _Apply(symbol_id=self.local_id(symbol), args=tuple(args), type=returns)
        if op in ("not", "and", "or", "implies", "iff"):
            args = []
            for index, arg in enumerate(node.get("args") or []):
                compiled = self.compile_expr(arg, binders, path + ".args[" + str(index) + "]")
                if compiled is None:
                    return None
                if compiled.type.kind is not ExprTypeKind.BOOL:
                    self.fail(path + " has a non-Boolean operand of " + op)
                    return None
                args.append(compiled)
            if op == "not" and len(args) != 1:
                self.fail(path + " needs exactly one operand for not")
                return None
            if op in ("implies", "iff") and len(args) != 2:
                self.fail(path + " needs exactly two operands for " + op)
                return None
            if op in ("and", "or") and len(args) < 2:
                self.fail(path + " needs at least two operands")
                return None
            if op == "iff":
                # The biconditional is not a node of the typed AST: it is
                # desugared into the two implications, so that the solver
                # and the report read one and the same formula.
                forward = _Bool(op="implies", args=(args[0], args[1]))
                backward = _Bool(op="implies", args=(args[1], args[0]))
                return _Bool(op="and", args=(forward, backward))
            return _Bool(op=op, args=tuple(args))
        if op in ("eq", "lt", "le", "gt", "ge"):
            args = []
            for index, arg in enumerate(node.get("args") or []):
                compiled = self.compile_expr(arg, binders, path + ".args[" + str(index) + "]")
                if compiled is None:
                    return None
                args.append(compiled)
            if len(args) != 2:
                self.fail(path + " needs exactly two operands")
                return None
            left, right = _harmonise_units(args[0], args[1])
            code, reason = comparable_operands(left.type, right.type)
            if code:
                self.fail(
                    path
                    + " compares "
                    + left.type.describe()
                    + " with "
                    + right.type.describe()
                    + ": "
                    + reason
                )
                return None
            return _Cmp(op=op, args=(left, right))
        if op in ("add", "sub"):
            args = []
            for index, arg in enumerate(node.get("args") or []):
                compiled = self.compile_expr(arg, binders, path + ".args[" + str(index) + "]")
                if compiled is None:
                    return None
                args.append(compiled)
            if len(args) != 2:
                self.fail(path + " needs exactly two operands")
                return None
            left, right = _harmonise_units(args[0], args[1])
            code, reason = comparable_operands(left.type, right.type)
            if code:
                self.fail(
                    path
                    + " adds "
                    + left.type.describe()
                    + " to "
                    + right.type.describe()
                    + ": "
                    + reason
                )
                return None
            result_type = left.type
            if left.type.kind is ExprTypeKind.UNKNOWN:
                result_type = right.type
            return _Arith(op=op, args=(left, right), type=result_type)
        if op == "mul_const":
            args = []
            for index, arg in enumerate(node.get("args") or []):
                compiled = self.compile_expr(arg, binders, path + ".args[" + str(index) + "]")
                if compiled is None:
                    return None
                args.append(compiled)
            if len(args) != 2:
                self.fail(path + " needs exactly two operands")
                return None
            if args[1].op != "lit" or not isinstance(args[1].value, int):
                self.fail(path + " needs an integer constant as its second operand")
                return None
            return _Arith(op="mul_const", args=(args[0], args[1]), type=args[0].type)
        self.fail(path + " uses the unknown operator " + repr(op))
        return None

    def _compile_literal(self, node: dict, path: str) -> Optional[Expr]:
        raw_type = str(node.get("type") or "bool").strip().lower()
        kind = _TYPE_BY_NAME.get(raw_type, ExprTypeKind.UNKNOWN)
        if kind is ExprTypeKind.UNKNOWN:
            self.fail(path + " has the unknown literal type " + repr(raw_type))
            return None
        value = node.get("value")
        if kind is ExprTypeKind.BOOL:
            if not isinstance(value, bool):
                self.fail(path + " must carry a boolean value")
                return None
            return _Lit(value=value, type=BOOL_TYPE)
        if kind is ExprTypeKind.RATIONAL:
            try:
                converted, unit = _convert_rational(value, node.get("unit"))
            except CompileError as exc:
                self.fail(path + ": " + exc.errors[0])
                return None
            # The unit decides the dimension of the value: a day is a
            # duration and not a rational.  The kind the model states is
            # the dimension it believes; the unit is the more specific
            # statement, and it is the one the shared knowledge base
            # reads.
            canonical, family = normalize_unit(unit)
            if canonical is None or family is ExprTypeKind.UNKNOWN:
                return _Lit(value=converted, type=ValueType(kind=ExprTypeKind.RATIONAL, unit=unit))
            return _Lit(value=converted, type=ValueType(
                kind=family, unit=None if family is ExprTypeKind.INT else canonical,
            ))
        if kind is ExprTypeKind.INT:
            try:
                return _Lit(value=int(value), type=ValueType(kind=ExprTypeKind.INT))
            except (TypeError, ValueError):
                self.fail(path + " must carry an integer value")
                return None
        if kind is ExprTypeKind.ENUM:
            return _Lit(
                value=str(value), type=ValueType(kind=ExprTypeKind.ENUM, domain=(str(value),))
            )
        if kind in (ExprTypeKind.DURATION, ExprTypeKind.TIME_POINT):
            canonical, family = normalize_unit(node.get("unit"))
            if canonical is None or family is ExprTypeKind.INT:
                self.fail(path + " has an invalid time unit " + repr(node.get("unit")))
                return None
            return _Lit(value=str(value), type=ValueType(kind=family, unit=canonical))
        return _Lit(value=str(value), type=ValueType(kind=ExprTypeKind.UNKNOWN))

    # -- rules ----------------------------------------------------------

    def compile_rules(self, payload: list) -> list:
        out: list = []
        for index, raw in enumerate(payload):
            if not isinstance(raw, dict):
                self.fail("rule " + str(index) + " is not an object")
                continue
            rid = str(raw.get("id") or ("r" + str(index)))
            kind_name = str(raw.get("kind") or "norm")
            try:
                kind = RuleKind(kind_name)
            except ValueError:
                self.fail("rule " + rid + " has the unknown kind " + repr(kind_name))
                continue
            modality_name = str(raw.get("modality") or "O").strip().upper()
            try:
                modality = Modality(modality_name)
            except ValueError:
                self.fail("rule " + rid + " has the unknown modality " + repr(modality_name))
                continue
            binders, binder_list, binder_errors = self._compile_binders(
                rid, raw.get("binders") or []
            )
            if binder_errors:
                # A binder that does not declare the concept it ranges
                # over makes the rule unusable: the rule is recorded as
                # unresolved and never enters the rule base.
                for message in binder_errors:
                    self.fail(message)
                continue
            formula = self.compile_expr(raw.get("formula"), binders, rid + ".formula")
            if formula is None:
                if raw.get("formula") is None:
                    self.fail(
                        "rule "
                        + rid
                        + " has no formula; the formula is the only source of a rule"
                    )
                continue
            activation = None
            condition = None
            scope = None
            scope_text = ""
            consequent = None
            exceptions: tuple = ()
            defined_symbol = None
            definition_direction = ""
            if kind is RuleKind.NORM:
                projected = self._project_norm(rid, raw, formula, modality, binders)
                if projected is None:
                    continue
                (
                    activation,
                    consequent,
                    exceptions,
                    scope,
                    condition,
                    scope_text,
                ) = projected
            else:
                if raw.get("activation") is not None:
                    self.fail("rule " + rid + " is not a norm but declares an activation")
                    continue
                if kind is RuleKind.DEFINITION:
                    declaration = self._definition_declaration(rid, raw, formula)
                    if declaration is None:
                        continue
                    defined_symbol, definition_direction = declaration
            if formula is None:
                continue
            evidence = []
            for item in raw.get("evidence") or []:
                quote = str((item or {}).get("quote") or "")
                ref = self.source_ref(quote)
                if ref is None:
                    self.fail(
                        "rule "
                        + rid
                        + " cites a quote that is not in the original text: "
                        + quote[:40]
                    )
                    continue
                evidence.append(ref)
            if not evidence:
                # A rule without a verified quote never enters the rule
                # base: the backlink of every rule is a hard gate.
                self.fail("rule " + rid + " has no evidence quote from the original text")
                continue
            out.append(
                Rule(
                    rule_id=self.clause.item_id + "|" + self.role + "|" + rid,
                    kind=kind,
                    modality=modality,
                    side=self.clause.side,
                    item_ids=(self.clause.item_id,),
                    binders=tuple(binder_list),
                    formula=formula,
                    activation=activation,
                    scope=scope,
                    condition=condition,
                    consequent=consequent,
                    exceptions=tuple(exceptions),
                    scope_text=scope_text,
                    validity=str(raw.get("validity") or ""),
                    unresolved=tuple(str(x) for x in (raw.get("unresolved") or [])),
                    source_refs=tuple(evidence),
                    defined_symbol=defined_symbol,
                    definition_direction=definition_direction or "equivalent",
                )
            )
        return out

    # -- the deterministic path of a rule ----------------------------

    def _compile_binders(self, rid: str, payload: list) -> tuple:
        """The binders of one rule.

        An entity typed binder has to say which concept it ranges over:
        the solver groups the case variables by that concept and never by
        the name of the variable.  A binder without it is a compile error
        that the repair request has to fix; the rule is never accepted
        with a binder that does not say what it ranges over.
        """
        binders: dict = {}
        binder_list: list = []
        errors: list = []
        for binder_raw in payload:
            if not isinstance(binder_raw, dict):
                errors.append("rule " + rid + " has a malformed binder")
                continue
            name = str(binder_raw.get("name") or "")
            if not name:
                errors.append("rule " + rid + " has a binder without a name")
                continue
            domain = binder_raw.get("domain") or []
            domain = tuple(str(v) for v in domain) if domain else None
            if domain:
                value_type = ValueType(kind=ExprTypeKind.ENUM, domain=domain)
            else:
                value_type = _value_type(binder_raw.get("type"), binder_raw.get("unit"))
            concept_id = self._binder_concept(rid, name, binder_raw, value_type, errors)
            quantification, referent = self._binder_denotation(
                rid, name, binder_raw, value_type, errors
            )
            role = self._binder_role(rid, name, binder_raw, errors)
            binder = Binder(
                name=name,
                type=value_type,
                domain=domain,
                concept_id=concept_id,
                quantification=quantification,
                referent=referent,
                role=role,
            )
            binders[name] = binder
            binder_list.append(binder)
        return binders, binder_list, errors

    def _binder_denotation(
        self,
        rid: str,
        name: str,
        binder_raw: dict,
        value_type: ValueType,
        errors: list,
    ) -> tuple:
        """How the binder denotes its objects, as the answer states it.

        The denotation is stated by the formalisation and is never
        inferred: an entity binder that does not say how it denotes its
        objects is a compile error, because the case model would have to
        guess whether the object is one particular object, several
        objects or an arbitrary participant.  A binder that does not
        state it is not read as a universal variable.
        """
        quantification = str(binder_raw.get("quantification") or "").strip().lower()
        referent = str(binder_raw.get("referent") or "").strip()
        if quantification and quantification not in QUANTIFICATIONS:
            errors.append(
                "rule "
                + rid
                + ": the binder "
                + name
                + " states the quantification "
                + repr(quantification)
                + ", which is not one of "
                + ", ".join(QUANTIFICATIONS)
            )
            quantification = ""
        if value_type.kind is ExprTypeKind.ENTITY_TYPE and not quantification:
            errors.append(
                "rule "
                + rid
                + ": the entity binder "
                + name
                + " must state the quantification that says how it denotes "
                + "its objects (one of "
                + ", ".join(QUANTIFICATIONS)
                + ")"
            )
        if quantification == "definite" and not referent:
            errors.append(
                "rule "
                + rid
                + ": the binder "
                + name
                + " is definite and must name the object it denotes in referent"
            )
            # The rule is refused by the error above, so the binder that
            # is built here carries a denotation that does not break
            # the record: the repair request has to fix it.
            quantification = "arbitrary"
        return quantification or "arbitrary", referent

    def _binder_role(
        self,
        rid: str,
        name: str,
        binder_raw: dict,
        errors: list,
    ) -> Optional[str]:
        """The business role of the object, as the answer states it.

        The role is a concept of the answer, so its id is the local id
        of that concept and the rewrite of M2 can map it to the shared
        library.  A role that the answer does not contain is an error:
        the business role of an object is never invented.
        """
        role = str(binder_raw.get("role") or "").strip()
        if not role:
            return None
        if role not in self.concepts:
            errors.append(
                "rule "
                + rid
                + ": the binder "
                + name
                + " names the business role "
                + repr(role)
                + ", which is not a concept of this answer"
            )
            return None
        return self.local_id(role)

    def _binder_concept(
        self,
        rid: str,
        name: str,
        binder_raw: dict,
        value_type: ValueType,
        errors: list,
    ) -> Optional[str]:
        """The concept a binder ranges over.

        The concept is stated by the model, never guessed from the name of
        the variable.  It is the local id of the concept, so that the
        rewrite of M2 can map it to a canonical id.
        """
        concept = str(binder_raw.get("concept") or "").strip()
        if not concept:
            if value_type.kind is ExprTypeKind.ENTITY_TYPE:
                errors.append(
                    "rule "
                    + rid
                    + ": the binder "
                    + name
                    + " is an entity binder and must declare the concept it ranges over "
                    + "in concept"
                )
            return None
        if concept not in self.concepts:
            errors.append(
                "rule "
                + rid
                + ": the binder "
                + name
                + " names the concept "
                + concept
                + ", which is not a concept of this answer"
            )
            return None
        return self.local_id(concept)

    def _project_norm(
        self,
        rid: str,
        raw: dict,
        formula: Expr,
        modality: Modality,
        binders: dict,
    ):
        """The activation, the consequent and the exceptions of a norm rule.

        The formula is the only semantic source.  The guard is its left
        side, the consequent is its body read through the modality, and
        the exceptions are the conditions that the guard subtracts.  The
        fields the model states next to the formula are cross checked
        against it: a field that contradicts the formula is a compile
        error, so that the repair request can fix it instead of the rule
        being silently read in two different ways.
        """
        from ..core.rewrite import render_term

        if formula.op != "implies" or len(formula.args) != 2:
            self.fail(
                "rule "
                + rid
                + ": a norm rule must be an implication implies(guard, body); the formula is "
                + "the only source of the rule"
            )
            return None
        guard = formula.args[0]
        body = formula.args[1]
        if modality is Modality.PROHIBITION:
            if body.op == "not" and len(body.args) == 1:
                # The body of a prohibition is the negated behaviour and
                # the consequent is the prohibited behaviour itself.
                consequent = body.args[0]
            else:
                self.fail(
                    "rule "
                    + rid
                    + ": a prohibition must be written as implies(guard, not(B)); the not has "
                    + "to wrap the prohibited behaviour itself"
                )
                return None
        else:
            consequent = body
        scope = None
        scope_text = ""
        condition = None
        stated_activation = None
        exceptions: list = []
        if raw.get("scope") is not None:
            if isinstance(raw.get("scope"), str):
                scope_text = str(raw.get("scope") or "")
            else:
                scope = self.compile_expr(raw.get("scope"), binders, rid + ".scope")
                if scope is None:
                    return None
        if raw.get("condition") is not None:
            condition = self.compile_expr(raw.get("condition"), binders, rid + ".condition")
            if condition is None:
                return None
        if raw.get("activation") is not None:
            stated_activation = self.compile_expr(
                raw.get("activation"), binders, rid + ".activation"
            )
            if stated_activation is None:
                return None
        for index, exception_raw in enumerate(raw.get("exceptions") or []):
            compiled = self.compile_expr(
                exception_raw, binders, rid + ".exceptions[" + str(index) + "]"
            )
            if compiled is None:
                return None
            exceptions.append(compiled)
        for label, expr in (
            ("scope", scope),
            ("condition", condition),
            ("activation", stated_activation),
        ):
            if expr is not None and not _holds_conjunct(guard, expr):
                self.fail(
                    "rule "
                    + rid
                    + ": the "
                    + label
                    + " is not part of the guard of the formula; the formula is the only "
                    + "source of the rule"
                )
                return None
        for exception in exceptions:
            if not _holds_conjunct(guard, _not(exception)):
                self.fail(
                    "rule "
                    + rid
                    + ": the exception is not subtracted from the guard of the formula; write "
                    + "the formula as implies(and(guard, not(exception)), body)"
                )
                return None
        if raw.get("consequent") is not None:
            stated = self.compile_expr(raw.get("consequent"), binders, rid + ".consequent")
            if stated is None:
                return None
            if render_term(stated) != render_term(consequent):
                self.fail(
                    "rule "
                    + rid
                    + ": the consequent does not agree with the body of the formula; the "
                    + "consequent of a prohibition is the prohibited behaviour itself"
                )
                return None
        return (
            guard,
            consequent,
            tuple(_exceptions_of(guard)),
            scope,
            condition,
            scope_text,
        )

    def _definition_declaration(self, rid: str, raw: dict, formula: Expr):
        """The symbol a definition defines and the direction of the definition.

        A definition states explicitly what it defines and in which
        direction.  It is never guessed from the shape of the formula: a
        composite definition mentions more than one symbol and would be
        lost by such a heuristic.
        """
        from ..core.rewrite import collect_symbols

        defined = str(raw.get("defined_symbol") or "").strip()
        if not defined:
            self.fail(
                "rule "
                + rid
                + ": a definition must state the symbol it defines in defined_symbol"
            )
            return None
        if defined not in self.concepts:
            self.fail(
                "rule "
                + rid
                + ": the defined symbol "
                + defined
                + " is not a concept of this answer"
            )
            return None
        direction = str(raw.get("direction") or "").strip().lower()
        if direction not in ("equivalent", "implies", "disjoint"):
            self.fail(
                "rule "
                + rid
                + ": a definition must state its direction (equivalent, implies or disjoint)"
            )
            return None
        symbols: set = set()
        collect_symbols(formula, symbols)
        if self.local_id(defined) not in symbols:
            self.fail(
                "rule "
                + rid
                + ": the formula of the definition does not mention the symbol it defines"
            )
            return None
        return self.local_id(defined), direction


def compile_bundle(clause: AtomicClause, payload: dict, role: str = "A"):
    """Compile one model answer into a LocalBundle.

    Returns (bundle, errors).  When the errors are not empty the bundle
    carries the status that the caller has to record; the caller may ask
    the model to repair the answer.
    """
    from ..core.records import LocalBundle

    errors = list(empty_bundle_status_errors(payload))
    compiler = _Compiler(clause, role)
    concepts = compiler.compile_concepts(payload.get("concepts") or []) if not errors else []
    rules = compiler.compile_rules(payload.get("rules") or []) if not errors else []
    errors.extend(compiler.errors)
    status = str(payload.get("status") or "failed")
    unresolved = [str(x) for x in (payload.get("unresolved") or [])]
    bundle = LocalBundle(
        item_id=clause.item_id,
        side=clause.side,
        role=role,
        status=status,
        concepts=tuple(concepts),
        rules=tuple(rules),
        unresolved=tuple(unresolved),
        source_hash=clause.content_hash,
    )
    return bundle, errors
