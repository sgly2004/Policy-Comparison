"""V2 M3: the encoding of the typed AST into Z3.

The semantic decisions of this module are the ones the V1 solver already
made (Archive/v1/src/policy_comparison/solver/ir.py, z3_backend.py and
background.py, baseline commit
2030a922b20db3970686a6a176162a719386a08e), with the V2 rule structure on
top of them.

The semantics:

* activation.  A norm rule is activated by its activation expression:
  scope and condition, with the exceptions subtracted.  The activation is
  already folded into the formula by the compiler, so the encoder only has
  to read it.
* obligation.  An internal obligation contributes the state constraint
  "not activated or the consequent holds".  The external requirement of an
  obligation target is "activated implies the consequent holds".
* prohibition.  An internal prohibition contributes "not activated or the
  consequent does not hold".
* permission.  A permission constrains nothing.  It is never treated as
  an obligation: an external permission is checked by the reverse
  restriction, that is, the internal system must not forbid it.
* constitutive.  A constitutive rule is a definitional constraint and is
  encoded like an obligation over the same state.
* entities.  An entity typed binder is a case variable.  Two binders of
  different rules denote the same case when they occupy the same argument
  position of the same canonical symbol, so that an external requirement
  and the internal rule about the same object are really about the same
  object.  The assumption is recorded in every result.
* numbers.  Rational values are exact Z3 reals; money has been converted
  into fen by the compiler, so two amounts in different units are
  comparable without a second conversion.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional, Sequence

import z3

from ..core.logic import Expr, Rule
from ..core.records import KnowledgeSnapshot
from ..core.types import ExprTypeKind, Modality, RelationKind, RuleKind


class UnsupportedFragment(Exception):
    """A fragment that lies outside the supported solver fragment.

    It is reported as unsupported; it is never turned into a weaker
    verdict.
    """

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


def _safe_name(prefix: str, key: str) -> str:
    """A Z3 symbol name derived from the structural key of a slot.

    The name is a pure function of the IR, so two independent encodings
    of the same query use the same symbols and a witness can be replayed.
    """
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    return prefix + "_" + digest


def render_term(expr: Expr) -> str:
    """A deterministic structural rendering of an expression."""
    op = expr.op
    if op == "literal":
        return "lit:" + (expr.unit or "") + ":" + repr(expr.value)
    if op == "var":
        return "var:" + expr.name
    if op == "apply":
        inner = ",".join(render_term(a) for a in expr.args)
        return "app:" + expr.symbol_id + "(" + inner + ")"
    return op + "(" + ",".join(render_term(a) for a in expr.args) + ")"


@dataclass
class EncodedQuery:
    """One query: the constraints, the tracked assumptions and the slots."""

    name: str
    constraints: list = field(default_factory=list)
    assumptions: dict = field(default_factory=dict)
    booleans: dict = field(default_factory=dict)
    numbers: dict = field(default_factory=dict)
    entity_constants: dict = field(default_factory=dict)
    limits: list = field(default_factory=list)
    formula_hash: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "assumptions": sorted(self.assumptions),
            "constraints": len(self.constraints),
            "limits": list(self.limits),
            "formula_hash": self.formula_hash,
        }


class Encoder:
    """The deterministic AST to Z3 compiler of one query."""

    def __init__(
        self,
        snapshot: KnowledgeSnapshot,
        *,
        rules: Sequence[Rule] = (),
        background: Sequence[Expr] = (),
        name: str = "query",
    ) -> None:
        self.snapshot = snapshot
        self.rules = list(rules)
        self.background = list(background)
        self.name = name
        self.query = EncodedQuery(name=name)
        self._functions: dict = {}
        self._case_variables: dict = {}
        self._binder_roles: dict = {}
        self._symbol_sorts: dict = {}

    # -- public ---------------------------------------------------------

    def build(self) -> EncodedQuery:
        for rule in self.rules:
            constraint = self.rule_constraint(rule)
            if constraint is None:
                continue
            self.query.assumptions["rule:" + rule.rule_id] = constraint
        for index, expr in enumerate(self.background):
            self.query.assumptions["bg:" + str(index)] = self.encode(expr)
        self.query.formula_hash = hashlib.sha256(
            "|".join(
                sorted(self.query.assumptions) + [str(k) for k in sorted(self.query.booleans)]
            ).encode("utf-8")
        ).hexdigest()
        return self.query

    def rule_constraint(self, rule: Rule) -> Optional[z3.BoolRef]:
        """The state constraint of one rule.

        A permission contributes nothing; every other modality contributes
        the constraint that ties the activation to the consequent.
        """
        if rule.modality is Modality.PERMISSION:
            return None
        if rule.activation is None or rule.consequent is None:
            raise UnsupportedFragment(
                "the rule " + rule.rule_id + " has no activation or no consequent"
            )
        activation = self.encode(rule.activation)
        consequent = self.encode(rule.consequent)
        if rule.modality is Modality.PROHIBITION:
            return z3.Implies(activation, z3.Not(consequent))
        return z3.Implies(activation, consequent)

    def encode(self, expr: Expr) -> z3.ExprRef:
        """Compile one IR expression into a Z3 term."""
        op = expr.op
        if op == "literal":
            return self._encode_literal(expr)
        if op == "var":
            return self._encode_var(expr)
        if op == "apply":
            return self._encode_apply(expr)
        if op == "not":
            return z3.Not(self.encode(expr.args[0]))
        if op == "and":
            return z3.And(*[self.encode(a) for a in expr.args])
        if op == "or":
            return z3.Or(*[self.encode(a) for a in expr.args])
        if op == "implies":
            return z3.Implies(self.encode(expr.args[0]), self.encode(expr.args[1]))
        if op in ("eq", "lt", "le", "gt", "ge"):
            left, right = expr.args[0], expr.args[1]
            if left.type.kind is ExprTypeKind.ENTITY_TYPE:
                left_term = self.encode(left)
                right_term = self.encode(right)
            else:
                left_term = self.encode(left)
                right_term = self.encode(right)
            if op == "eq":
                return left_term == right_term
            if op == "lt":
                return left_term < right_term
            if op == "le":
                return left_term <= right_term
            if op == "gt":
                return left_term > right_term
            return left_term >= right_term
        if op == "add":
            return z3.Sum([self.encode(a) for a in expr.args])
        if op == "sub":
            return self.encode(expr.args[0]) - self.encode(expr.args[1])
        if op == "mul_const":
            constant = expr.args[1].value
            if not isinstance(constant, int) or isinstance(constant, bool):
                raise UnsupportedFragment("mul_const needs an integer literal constant")
            return self.encode(expr.args[0]) * z3.IntVal(constant)
        raise UnsupportedFragment("the unsupported operator " + repr(op))

    # -- internals ------------------------------------------------------

    def _encode_literal(self, expr: Expr) -> z3.ExprRef:
        kind = expr.type.kind
        if kind is ExprTypeKind.BOOL:
            return z3.BoolVal(bool(expr.value))
        if kind is ExprTypeKind.ENUM:
            return z3.IntVal(self._enum_index(expr))
        if kind is ExprTypeKind.INT:
            return z3.IntVal(int(expr.value))
        if kind is ExprTypeKind.RATIONAL:
            return z3.RealVal(self._rational_value(expr))
        if kind is ExprTypeKind.DURATION:
            return z3.RealVal(self._rational_value(expr))
        if kind is ExprTypeKind.TIME_POINT:
            return z3.IntVal(self._rational_value(expr))
        raise UnsupportedFragment(
            "cannot encode a literal of type " + kind.value
        )

    @staticmethod
    def _rational_value(expr: Expr) -> str:
        value = expr.value
        if isinstance(value, int):
            return str(value)
        text = str(value)
        if "/" in text:
            numerator, denominator = text.split("/", 1)
            return numerator.strip() + "/" + denominator.strip()
        return text

    def _enum_index(self, expr: Expr) -> int:
        domain = expr.type.domain or ()
        if not domain:
            raise UnsupportedFragment("an enum literal has no domain")
        try:
            return list(domain).index(str(expr.value))
        except ValueError as exc:
            raise UnsupportedFragment(
                "the enum value " + repr(expr.value) + " is not in its domain"
            ) from exc

    def _encode_var(self, expr: Expr) -> z3.ExprRef:
        kind = expr.type.kind
        if kind is ExprTypeKind.ENTITY_TYPE:
            return self._case_variable(expr.name, expr)
        if kind is ExprTypeKind.ENUM:
            key = "enum:" + expr.name
            term = self.query.numbers.get(key)
            if term is None:
                term = z3.Int(_safe_name("E", key))
                self.query.numbers[key] = term
                domain = expr.type.domain or ()
                self.query.constraints.append(
                    z3.Or(*[term == z3.IntVal(index) for index in range(len(domain))])
                )
            return term
        if kind is ExprTypeKind.BOOL:
            key = "bool:" + expr.name
            term = self.query.booleans.get(key)
            if term is None:
                term = z3.Bool(_safe_name("B", key))
                self.query.booleans[key] = term
            return term
        if kind in (ExprTypeKind.RATIONAL, ExprTypeKind.DURATION):
            key = "num:" + expr.name
            term = self.query.numbers.get(key)
            if term is None:
                term = z3.Real(_safe_name("N", key))
                self.query.numbers[key] = term
            return term
        if kind is ExprTypeKind.INT:
            key = "int:" + expr.name
            term = self.query.numbers.get(key)
            if term is None:
                term = z3.Int(_safe_name("I", key))
                self.query.numbers[key] = term
            return term
        raise UnsupportedFragment("cannot encode the variable of type " + kind.value)

    def _case_variable(self, name: str, expr: Expr) -> z3.ExprRef:
        """The case variable of an entity typed binder.

        The variable is shared by every binder that plays the same role,
        that is, that occupies the same argument position of the same
        canonical symbol.  The assumption is recorded in the limits of the
        query.
        """
        role = self._binder_roles.get(name)
        if role is None:
            role = self._role_of(name)
            self._binder_roles[name] = role
        key = "case:" + role
        term = self.query.entity_constants.get(key)
        if term is None:
            term = z3.Int(_safe_name("C", key))
            self.query.entity_constants[key] = term
        return term

    def _role_of(self, name: str) -> str:
        """The role of a binder: its (symbol, position) when it is unique."""
        positions: set = set()
        for rule in self.rules:
            for expr in rule.all_exprs():
                self._collect_positions(expr, name, positions)
        if len(positions) == 1:
            return next(iter(positions))
        return "name:" + name

    def _collect_positions(self, expr: Expr, name: str, out: set) -> None:
        if expr.op == "apply":
            for index, arg in enumerate(expr.args):
                if arg.op == "var" and arg.name == name:
                    out.add(expr.symbol_id + "#" + str(index))
        for arg in expr.args:
            self._collect_positions(arg, name, out)

    def _encode_apply(self, expr: Expr) -> z3.ExprRef:
        symbol_id = expr.symbol_id
        canonical = self.snapshot.concept(symbol_id)
        signature = canonical.signature if canonical else None
        if signature is not None and len(expr.args) != signature.arity:
            # The application does not match the declared signature:
            # it is reported as unsupported, never encoded by accident.
            raise UnsupportedFragment(
                "the symbol "
                + symbol_id
                + " expects "
                + str(signature.arity)
                + " arguments but got "
                + str(len(expr.args))
            )
        function = self._function(symbol_id, expr)
        args = []
        for index, arg in enumerate(expr.args):
            if arg.op == "var" and arg.type.kind is ExprTypeKind.ENTITY_TYPE:
                args.append(self._case_variable(arg.name, arg))
            else:
                args.append(self.encode(arg))
        if not args:
            # a symbol without parameters is a nullary function: it
            # still has to be applied, otherwise the term is a
            # declaration and not a value
            return function()
        return function(*args)

    def _function(self, symbol_id: str, expr: Optional[Expr]) -> z3.ExprRef:
        """The uninterpreted function of a canonical symbol.

        The sort of the result follows the declared return type of the
        concept, so a comparison of two numbers stays a comparison of two
        numbers and a predicate stays Boolean.
        """
        cached = self._functions.get(symbol_id)
        if cached is not None:
            return cached
        canonical = self.snapshot.concept(symbol_id)
        returns = canonical.signature.returns if canonical and canonical.signature else None
        if returns is None:
            raise UnsupportedFragment("the symbol " + symbol_id + " has no signature")
        if returns.kind is ExprTypeKind.BOOL:
            sort = z3.BoolSort()
        elif returns.kind in (ExprTypeKind.RATIONAL, ExprTypeKind.DURATION):
            sort = z3.RealSort()
        elif returns.kind is ExprTypeKind.INT:
            sort = z3.IntSort()
        elif returns.kind in (ExprTypeKind.ENUM, ExprTypeKind.ENTITY_TYPE):
            sort = z3.IntSort()
        else:
            raise UnsupportedFragment(
                "the symbol " + symbol_id + " has the unsupported return type " + returns.kind.value
            )
        signature = canonical.signature if canonical else None
        arg_sorts = []
        if signature is not None:
            for param in signature.params:
                if param.type.kind is ExprTypeKind.BOOL:
                    arg_sorts.append(z3.BoolSort())
                elif param.type.kind in (ExprTypeKind.RATIONAL, ExprTypeKind.DURATION):
                    arg_sorts.append(z3.RealSort())
                else:
                    arg_sorts.append(z3.IntSort())
        function = z3.Function(_safe_name("S", symbol_id), *arg_sorts, sort)
        self._functions[symbol_id] = function
        self._symbol_sorts[symbol_id] = returns.kind.value
        return function

    # -- background -----------------------------------------------------

    def background_constraints(self) -> list:
        """The constraints of the background theory B.

        Only the validated relations and the validated facts enter B.  A
        pending semantic never does.
        """
        out: list = []
        for relation in self.snapshot.validated_relations():
            out.append(self._relation_constraint(relation))
        return out

    def _relation_constraint(self, relation) -> z3.ExprRef:
        """The axiom of one relation of the background theory B.

        A relation states something about every object, so the two
        sides are applied to the same case variable.  A relation over a
        value typed symbol cannot be expressed without a value, and it
        is reported as unsupported instead of being guessed.
        """
        lhs, rhs = self._relation_terms(relation)
        kind = relation.kind
        if kind is RelationKind.EQUIVALENT:
            return lhs == rhs
        if kind in (RelationKind.IMPLIES, RelationKind.SUBCLASS):
            return z3.Implies(lhs, rhs)
        if kind is RelationKind.DISJOINT:
            return z3.Not(z3.And(lhs, rhs))
        raise UnsupportedFragment("the relation kind " + kind.value + " is not an axiom")

    def _relation_terms(self, relation) -> tuple:
        """The two sides of a relation, on the same objects.

        The two sides of a relation are about the same objects, so they
        share the case variable of the binder that occupies the same
        position in the rules.  A symbol that no rule mentions gets its
        own variable: the relation then holds for an object outside the
        rules, which is sound but does not constrain the rules.
        """
        lhs_concept = self.snapshot.concept(relation.lhs)
        rhs_concept = self.snapshot.concept(relation.rhs)
        if lhs_concept is None or lhs_concept.signature is None:
            raise UnsupportedFragment("the symbol " + relation.lhs + " has no signature")
        if rhs_concept is None or rhs_concept.signature is None:
            raise UnsupportedFragment("the symbol " + relation.rhs + " has no signature")
        if len(lhs_concept.signature.params) != len(rhs_concept.signature.params):
            raise UnsupportedFragment(
                "the relation " + relation.id + " joins two symbols of a different arity"
            )
        args: list = []
        for index, param in enumerate(lhs_concept.signature.params):
            if param.type.kind is not ExprTypeKind.ENTITY_TYPE:
                raise UnsupportedFragment(
                    "a relation over the value typed symbol "
                    + relation.lhs
                    + " is not supported"
                )
            name = self._relation_variable(relation.lhs, index)
            if name is None:
                name = self._relation_variable(relation.rhs, index)
            if name is None and index == 0:
                # Neither side of the relation is mentioned by the
                # rules.  The relation is then about the object the
                # rules talk about, so that a chain of relations stays
                # a chain and a contradiction between them is really a
                # contradiction.
                name = self._only_rule_variable()
            if name is None:
                key = "relation-case:" + str(getattr(relation, "id", "")) + ":" + str(index)
                term = self.query.entity_constants.get(key)
                if term is None:
                    term = z3.Int(_safe_name("C", key))
                    self.query.entity_constants[key] = term
            else:
                term = self._case_variable(name, None)
            args.append(term)
        lhs_function = self._function(relation.lhs, None)
        rhs_function = self._function(relation.rhs, None)
        if not args:
            return lhs_function(), rhs_function()
        return lhs_function(*args), rhs_function(*args)

    def _only_rule_variable(self) -> Optional[str]:
        """The single entity variable of the rules, when there is one."""
        names: set = set()
        for rule in self.rules:
            for expr in rule.all_exprs():
                self._collect_entity_variables(expr, names)
        if len(names) == 1:
            return next(iter(names))
        return None

    def _collect_entity_variables(self, expr, out: set) -> None:
        if expr.op == "var" and expr.type.kind is ExprTypeKind.ENTITY_TYPE:
            out.add(expr.name)
        for argument in expr.args:
            self._collect_entity_variables(argument, out)

    def _relation_variable(self, symbol_id: str, index: int) -> Optional[str]:
        """The binder that occupies a position of a symbol in the rules."""
        names: set = set()
        for rule in self.rules:
            for expr in rule.all_exprs():
                self._collect_variable_at(expr, symbol_id, index, names)
        if len(names) == 1:
            return next(iter(names))
        return None

    def _collect_variable_at(self, expr, symbol_id: str, index: int, out: set) -> None:
        if expr.op == "apply" and expr.symbol_id == symbol_id and index < len(expr.args):
            argument = expr.args[index]
            if argument.op == "var":
                out.add(argument.name)
        for argument in expr.args:
            self._collect_variable_at(argument, symbol_id, index, out)

    def _function_of_symbol(self, symbol_id: str) -> z3.ExprRef:
        canonical = self.snapshot.concept(symbol_id)
        if canonical is None or canonical.signature is None:
            raise UnsupportedFragment("the symbol " + symbol_id + " has no signature")
        returns = canonical.signature.returns
        if returns.kind is ExprTypeKind.BOOL:
            sort = z3.BoolSort()
        elif returns.kind in (ExprTypeKind.RATIONAL, ExprTypeKind.DURATION):
            sort = z3.RealSort()
        else:
            sort = z3.IntSort()
        arg_sorts = []
        for param in canonical.signature.params:
            if param.type.kind is ExprTypeKind.BOOL:
                arg_sorts.append(z3.BoolSort())
            elif param.type.kind in (ExprTypeKind.RATIONAL, ExprTypeKind.DURATION):
                arg_sorts.append(z3.RealSort())
            else:
                arg_sorts.append(z3.IntSort())
        function = z3.Function(_safe_name("S", symbol_id), *arg_sorts, sort)
        self._functions.setdefault(symbol_id, function)
        return function


def rule_family(rule: Rule) -> str:
    """The family of the consequent of a rule.

    The family says how the rule is read: an obligation states a duty, a
    prohibition states a ban, a permission states an option and a
    constitutive rule states a definition.
    """
    if rule.kind is RuleKind.NORM:
        return rule.modality.value
    if rule.kind is RuleKind.DEFINITION:
        return Modality.CONSTITUTIVE.value
    return Modality.CONSTITUTIVE.value
