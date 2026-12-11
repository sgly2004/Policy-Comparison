"""V2 M2: the mathematical relation checker of the formal definitions.

A relation between two symbols that both carry an explicit formal
definition is not decided by a language model: it is computed with the
real Z3 backend, on a background that does *not* presuppose the relation
under test.

The checker answers four questions with the real solver:

* does the definition of the left symbol imply the definition of the
  right one?  (SAT(B and L and not R) is unsat)
* does the right one imply the left one?
* are the two definitions disjoint?  (SAT(B and L and R) is unsat)
* is a definition non-empty under B?  (SAT(B and L))

The background B is built from the definitions of the *other* symbols and
from the background facts.  The two definitions under test are excluded
from it, so that the answer never presupposes the relation.

Only a proven relation may become a fact of the background theory B.
Everything else -- unknown, timeout, unsupported fragment -- stays a
pending semantic; it is never a merge and never a fact.

The protocol of the checker is:

    check(left: DefinitionSpec, right: DefinitionSpec) -> RelationVerdict

A plain callable is accepted as well; it then receives the two
*definitional formulas* and returns a verdict or a tuple
(kind, detail) / (kind, direction, detail).  The canonicaliser never
imports the verification backend: the checker is injected.

The solver and the encoder are imported lazily: the checker belongs to
M2, the backend belongs to M3, and M2 must not depend on M3 at import
time.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from ..core.logic import Expr, Rule
from ..core.records import CanonicalConcept, KnowledgeSnapshot
from ..core.types import ConceptKind, ExprTypeKind, Modality, RuleKind, Side

#: The kinds of a verdict.
EQUIVALENT = "equivalent"
IMPLIES = "implies"
DISJOINT = "disjoint"
RELATED = "related"
UNKNOWN = "unknown"

#: The directions of a verdict.
SYMMETRIC = "symmetric"
LHS_TO_RHS = "lhs_to_rhs"
RHS_TO_LHS = "rhs_to_lhs"
NA = "na"


@dataclass(frozen=True)
class DefinitionSpec:
    """One formal definition of one symbol.

    The spec is the only thing the checker needs: the defining formula,
    the symbol it defines, the direction of the definition and the
    provenance.  The formula is the semantic source; the symbol id says
    which side of it is the defined symbol.
    """

    symbol_id: str
    formula: Expr
    direction: str = "equivalent"
    scope: str = ""
    binders: tuple = ()
    source_refs: tuple = ()
    local_id: str = ""
    item_id: str = ""
    rule_id: str = ""

    def to_dict(self) -> dict:
        return {
            "symbol_id": self.symbol_id,
            "direction": self.direction,
            "scope": self.scope,
            "local_id": self.local_id,
            "item_id": self.item_id,
            "rule_id": self.rule_id,
            "formula": self.formula.model_dump(mode="json"),
            "binders": [b.model_dump(mode="json") for b in self.binders],
            "source_refs": [r.model_dump(mode="json") for r in self.source_refs],
        }


@dataclass(frozen=True)
class RelationVerdict:
    """The answer of the solver to one relation question.

    kind is one of equivalent / implies / disjoint / related / unknown.
    proven is true only when the solver decided the question; a verdict
    that is not proven never becomes a fact.

    consulted says whether the checker was really asked.  A verdict that
    is unknown because the symbol carries no definitional formula at all
    was not consulted: the question was never put to the solver, and the
    reason says so.
    """

    kind: str = UNKNOWN
    direction: str = NA
    detail: str = ""
    proven: bool = False
    queries: tuple = ()
    background: tuple = ()
    consulted: bool = True

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "direction": self.direction,
            "detail": self.detail,
            "proven": self.proven,
            "consulted": self.consulted,
            "queries": [dict(q) for q in self.queries],
            "background": list(self.background),
        }


def _symbols_of(expr: Expr) -> set:
    from ..core.rewrite import collect_symbols

    return collect_symbols(expr, set())


def _safe_name(prefix: str, key: str) -> str:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    return prefix + "_" + digest


def _rule_of(spec: DefinitionSpec) -> Rule:
    """The rule that carries a definition into the encoder.

    The case variables of the binders are shared through the rules, so
    the two definitions under test have to be visible as rules of the
    same encoder: that is what makes both sides talk about the same
    object.
    """
    return Rule(
        rule_id=spec.rule_id or ("definition:" + spec.symbol_id),
        kind=RuleKind.DEFINITION,
        modality=Modality.CONSTITUTIVE,
        side=Side.INTERNAL,
        item_ids=(spec.item_id,) if spec.item_id else (),
        binders=tuple(spec.binders),
        formula=spec.formula,
        scope_text=spec.scope,
        source_refs=tuple(spec.source_refs),
        defined_symbol=spec.symbol_id,
        definition_direction=spec.direction,
    )


def _sort_of(kind) -> Any:
    import z3

    if kind is ExprTypeKind.BOOL:
        return z3.BoolSort()
    if kind in (ExprTypeKind.RATIONAL, ExprTypeKind.DURATION):
        return z3.RealSort()
    if kind in (ExprTypeKind.INT, ExprTypeKind.ENUM, ExprTypeKind.ENTITY_TYPE):
        return z3.IntSort()
    if kind is ExprTypeKind.TIME_POINT:
        return z3.IntSort()
    raise ValueError("the unsupported sort " + str(kind))


class LocalDefinitionEncoder:
    """A minimal encoder of the definition fragment into Z3.

    The shared encoder (verify.encode.Encoder) is the one background
    encoder of the project and the relation probe uses it whenever it
    can.  The probe carries an encoder of its own as well, because a
    relation question is a different query: it compares two formulas
    and needs no rule set and no background.  The semantics of the
    fragment are the same: one uninterpreted function per symbol, the
    case variable of an entity binder shared by the binders of the same
    concept, and exact rationals.
    """

    def __init__(self, symbols: dict) -> None:
        self.symbols = dict(symbols)
        self.functions: dict = {}
        self.case_variables: dict = {}
        self.constants: dict = {}

    # -- the public -----------------------------------------------------

    def encode(self, expr: Expr, rule: Optional[Rule] = None):
        import z3

        op = expr.op
        if op == "literal":
            return self._literal(expr)
        if op == "var":
            return self._var(expr, rule)
        if op == "apply":
            return self._apply(expr)
        if op == "not":
            return z3.Not(self.encode(expr.args[0], rule))
        if op == "and":
            return z3.And(*[self.encode(a, rule) for a in expr.args])
        if op == "or":
            return z3.Or(*[self.encode(a, rule) for a in expr.args])
        if op == "implies":
            return z3.Implies(
                self.encode(expr.args[0], rule), self.encode(expr.args[1], rule)
            )
        if op in ("eq", "lt", "le", "gt", "ge"):
            left = self.encode(expr.args[0], rule)
            right = self.encode(expr.args[1], rule)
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
            return z3.Sum([self.encode(a, rule) for a in expr.args])
        if op == "sub":
            return self.encode(expr.args[0], rule) - self.encode(expr.args[1], rule)
        if op == "mul_const":
            constant = expr.args[1].value
            if not isinstance(constant, int) or isinstance(constant, bool):
                raise ValueError("mul_const needs an integer literal constant")
            return self.encode(expr.args[0], rule) * z3.IntVal(constant)
        raise ValueError("the unsupported operator " + repr(op))

    # -- the internals --------------------------------------------------

    def _literal(self, expr: Expr):
        import z3

        kind = expr.type.kind
        if kind is ExprTypeKind.BOOL:
            return z3.BoolVal(bool(expr.value))
        if kind is ExprTypeKind.ENUM:
            domain = expr.type.domain or ()
            if str(expr.value) not in domain:
                raise ValueError("the enum value " + repr(expr.value) + " is not in its domain")
            return z3.IntVal(list(domain).index(str(expr.value)))
        if kind is ExprTypeKind.INT:
            return z3.IntVal(int(expr.value))
        if kind in (ExprTypeKind.RATIONAL, ExprTypeKind.DURATION):
            return z3.RealVal(self._rational(expr))
        if kind is ExprTypeKind.TIME_POINT:
            return z3.IntVal(int(expr.value))
        raise ValueError("cannot encode a literal of type " + kind.value)

    @staticmethod
    def _rational(expr: Expr) -> str:
        value = expr.value
        if isinstance(value, int):
            return str(value)
        text = str(value)
        if "/" in text:
            numerator, denominator = text.split("/", 1)
            return numerator.strip() + "/" + denominator.strip()
        return text

    def _var(self, expr: Expr, rule: Optional[Rule]):
        import z3

        kind = expr.type.kind
        if kind is ExprTypeKind.ENTITY_TYPE:
            key = self.case_key(expr.name, rule)
            term = self.case_variables.get(key)
            if term is None:
                term = z3.Int(_safe_name("C", key))
                self.case_variables[key] = term
            return term
        if kind is ExprTypeKind.ENUM:
            key = "enum:" + expr.name
            term = self.constants.get(key)
            if term is None:
                term = z3.Int(_safe_name("E", key))
                self.constants[key] = term
            return term
        if kind is ExprTypeKind.BOOL:
            key = "bool:" + expr.name
            term = self.constants.get(key)
            if term is None:
                term = z3.Bool(_safe_name("B", key))
                self.constants[key] = term
            return term
        if kind in (ExprTypeKind.RATIONAL, ExprTypeKind.DURATION):
            key = "num:" + expr.name
            term = self.constants.get(key)
            if term is None:
                term = z3.Real(_safe_name("N", key))
                self.constants[key] = term
            return term
        if kind is ExprTypeKind.INT:
            key = "int:" + expr.name
            term = self.constants.get(key)
            if term is None:
                term = z3.Int(_safe_name("I", key))
                self.constants[key] = term
            return term
        raise ValueError("cannot encode the variable of type " + kind.value)

    @staticmethod
    def case_key(name: str, rule: Optional[Rule]) -> str:
        """The case variable of a binder.

        The binders of the same concept share one case variable; a
        binder without a concept falls back to its name.
        """
        if rule is not None:
            for binder in rule.binders:
                if binder.name == name and binder.concept_id:
                    return "concept:" + str(binder.concept_id)
        return "name:" + name

    def _apply(self, expr: Expr):
        import z3

        from ..verify.encode import UnsupportedFragment

        symbol_id = expr.symbol_id
        symbol = self.symbols.get(symbol_id)
        signature = getattr(symbol, "signature", None) if symbol is not None else None
        if signature is None:
            raise UnsupportedFragment(
                "the symbol " + symbol_id + " has no signature"
            )
        if len(expr.args) != signature.arity:
            raise UnsupportedFragment(
                "the symbol "
                + symbol_id
                + " expects "
                + str(signature.arity)
                + " arguments but got "
                + str(len(expr.args))
            )
        function = self.functions.get(symbol_id)
        if function is None:
            arg_sorts = [_sort_of(param.type.kind) for param in signature.params]
            function = z3.Function(
                _safe_name("S", symbol_id),
                *arg_sorts,
                _sort_of(signature.returns.kind),
            )
            self.functions[symbol_id] = function
        args = [self.encode(argument) for argument in expr.args]
        if not args:
            return function()
        return function(*args)


class Z3RelationChecker:
    """Decides the relation between two formal definitions.

    The checker is the relation checker of the Reconciler.  Its protocol
    is "check(left: DefinitionSpec, right: DefinitionSpec) ->
    RelationVerdict".

    The context (the symbol table, the definitions and the background)
    is bound with :meth:"bind" before the first check, because the
    canonicaliser is the one that knows the rule base.
    """

    def __init__(
        self,
        *,
        timeout_ms: int = 10000,
        artifact_dir: Any = None,
        store: Any = None,
    ) -> None:
        self.timeout_ms = int(timeout_ms)
        self.artifact_dir = artifact_dir
        self.store = store
        #: the symbol table: symbol id -> the concept that declares it
        self.symbols: dict = {}
        #: the definitions of the run: symbol id -> DefinitionSpec
        self.definitions: dict = {}
        #: the independent background of the run: a list of formulas
        self.background: list = []
        #: how many solver sessions this checker opened
        self.calls = 0

    # -- the context ----------------------------------------------------

    def bind(
        self,
        *,
        symbols: Optional[dict] = None,
        definitions: Optional[dict] = None,
        background: Sequence = (),
    ) -> None:
        """Bind the symbol table, the definitions and the background."""
        if symbols is not None:
            self.symbols = dict(symbols)
        if definitions is not None:
            self.definitions = dict(definitions)
        self.background = list(background)

    # -- the protocol ---------------------------------------------------

    def check(self, left, right) -> RelationVerdict:
        """Decide the relation between two definitions."""
        if left is None or right is None:
            return RelationVerdict(
                UNKNOWN,
                detail="one of the two symbols has no definitional formula",
                consulted=False,
            )
        try:
            return self._check(left, right)
        except Exception as exc:  # noqa: BLE001 - a failure is a refusal
            return RelationVerdict(
                UNKNOWN,
                detail="the solver could not decide: "
                + type(exc).__name__
                + ": "
                + str(exc)[:200],
            )

    def __call__(self, left, right) -> RelationVerdict:
        return self.check(left, right)

    # -- the maths ------------------------------------------------------

    def _check(self, left: DefinitionSpec, right: DefinitionSpec) -> RelationVerdict:
        import z3

        from ..verify.solver import Z3Solver

        left_rule = _rule_of(left)
        right_rule = _rule_of(right)
        # both sides have to talk about the same object
        mismatch = _case_mismatch(left, right)
        if mismatch:
            return RelationVerdict(
                UNKNOWN,
                detail=mismatch,
                consulted=True,
            )
        try:
            lhs_class, rhs_class, backend = self._terms(left, right, left_rule, right_rule)
        except Exception as exc:  # noqa: BLE001 - an unsupported fragment
            from ..verify.encode import UnsupportedFragment

            reason = ""
            if isinstance(exc, UnsupportedFragment):
                reason = (exc.reason + " " + exc.detail).strip()[:200]
            else:
                reason = type(exc).__name__ + ": " + str(exc)[:200]
            return RelationVerdict(
                UNKNOWN,
                detail="the definition could not be encoded: " + reason,
            )
        # the background: the facts of the run and the definitions of the
        # symbols that are not under test.  The two definitions under test
        # are never part of it.
        background_exprs, background_ids = self._background_of(left, right)
        shared: list = []
        for index, expr in enumerate(background_exprs):
            try:
                shared.append(("bg:" + str(index), self._encode(expr, left_rule)))
            except Exception:  # noqa: BLE001 - an unusable background is skipped
                continue
        solver = Z3Solver(
            timeout_ms=self.timeout_ms,
            artifact_dir=self.artifact_dir,
        )
        session = solver.session(shared, name="relation")
        self.calls += 1
        queries: list = []

        def run(name: str, goal) -> str:
            outcome = session.check(name, goal=goal)
            queries.append(
                {
                    "name": name,
                    "status": outcome.status,
                    "reason": outcome.reason,
                    "smt2_path": outcome.smt2_path,
                    "solver_version": outcome.solver_version,
                }
            )
            return outcome.status

        started = time.perf_counter()
        forward = run("lhs_to_rhs", z3.And(lhs_class, z3.Not(rhs_class)))
        backward = run("rhs_to_lhs", z3.And(rhs_class, z3.Not(lhs_class)))
        both = run("disjoint", z3.And(lhs_class, rhs_class))
        non_empty = run("non_empty", lhs_class)
        elapsed = round((time.perf_counter() - started) * 1000.0, 2)
        detail = (
            "the solver ran "
            + str(len(queries))
            + " queries in "
            + str(elapsed)
            + " ms with "
            + backend
        )
        if forward in ("unknown", "timeout", "error") or backward in (
            "unknown",
            "timeout",
            "error",
        ):
            return RelationVerdict(
                UNKNOWN,
                detail=detail + "; the solver did not decide the implication",
                queries=tuple(queries),
                background=tuple(background_ids),
            )
        if non_empty == "unsat":
            return RelationVerdict(
                UNKNOWN,
                detail=detail
                + "; the definition of "
                + left.symbol_id
                + " is empty under the background, so no relation can be proved",
                queries=tuple(queries),
                background=tuple(background_ids),
            )
        implied: list = []
        if forward == "unsat":
            implied.append(LHS_TO_RHS)
        if backward == "unsat":
            implied.append(RHS_TO_LHS)
        if len(implied) == 2:
            kind = EQUIVALENT
            direction = SYMMETRIC
        elif len(implied) == 1:
            kind = IMPLIES
            direction = implied[0]
        elif both == "unsat":
            kind = DISJOINT
            direction = NA
        else:
            kind = RELATED
            direction = NA
        if kind in (EQUIVALENT, IMPLIES) and not self._both_equivalent_definitions(
            left, right
        ):
            # A one way definition only states an inclusion of the
            # defined symbol into its condition.  The conditions of the
            # two symbols may be comparable, but the symbols themselves
            # are not: the relation is not proven.
            return RelationVerdict(
                UNKNOWN,
                detail=detail
                + "; a one way definition does not prove a relation between the two symbols",
                queries=tuple(queries),
                background=tuple(background_ids),
            )
        return RelationVerdict(
            kind,
            direction=direction,
            detail=detail,
            proven=True,
            queries=tuple(queries),
            background=tuple(background_ids),
        )

    # -- the helpers ----------------------------------------------------

    @staticmethod
    def _both_equivalent_definitions(left, right) -> bool:
        return (left.direction or "equivalent") == "equivalent" and (
            right.direction or "equivalent"
        ) == "equivalent"

    def _background_of(self, left, right) -> tuple:
        """The independent background of one relation question."""
        excluded = {left.symbol_id, right.symbol_id}
        exprs: list = list(self.background)
        ids: list = ["fact:" + str(index) for index in range(len(exprs))]
        for symbol_id, spec in sorted(self.definitions.items()):
            if symbol_id in excluded:
                continue
            exprs.append(spec.formula)
            ids.append("definition:" + symbol_id)
        return exprs, ids

    def _terms(self, left, right, left_rule, right_rule) -> tuple:
        """The two class terms of the relation question.

        The shared encoder is used when it is available; the local
        encoder of the definition fragment is the fallback, and the
        verdict says which one was used.
        """
        lhs_expr = self._class_of(left)
        rhs_expr = self._class_of(right)
        try:
            from ..verify.encode import Encoder

            snapshot = self._synthetic_snapshot()
            encoder = Encoder(snapshot, rules=[left_rule, right_rule])
            return (
                encoder.rule_expr(left_rule, lhs_expr),
                encoder.rule_expr(right_rule, rhs_expr),
                "verify.encode.Encoder",
            )
        except Exception:  # noqa: BLE001 - the shared encoder is not usable
            pass
        encoder = LocalDefinitionEncoder(self.symbols)
        return (
            encoder.encode(lhs_expr, left_rule),
            encoder.encode(rhs_expr, right_rule),
            "the local definition encoder",
        )

    def _encode(self, expr: Expr, rule: Optional[Rule] = None):
        """Encode one background formula."""
        try:
            from ..verify.encode import Encoder

            encoder = Encoder(self._synthetic_snapshot(), rules=[rule] if rule else [])
            return encoder.rule_expr(rule, expr) if rule else encoder.encode(expr)
        except Exception:  # noqa: BLE001 - the shared encoder is not usable
            return LocalDefinitionEncoder(self.symbols).encode(expr, rule)

    def _class_of(self, spec: DefinitionSpec) -> Expr:
        """The class of a symbol: the condition its definition states.

        The defined symbol is the subject of the definition, so the
        other side of the formula is its class.  A definition that does
        not mention its symbol is used as it is.
        """
        formula = spec.formula
        symbol_id = spec.symbol_id
        if formula.op == "implies" and len(formula.args) == 2:
            left, right = formula.args
            left_symbols = _symbols_of(left)
            right_symbols = _symbols_of(right)
            if symbol_id in left_symbols and symbol_id not in right_symbols:
                return right
            if symbol_id in right_symbols and symbol_id not in left_symbols:
                return left
            return formula
        if formula.op == "eq" and len(formula.args) == 2:
            left, right = formula.args
            left_symbols = _symbols_of(left)
            right_symbols = _symbols_of(right)
            if symbol_id in left_symbols and symbol_id not in right_symbols:
                return right
            if symbol_id in right_symbols and symbol_id not in left_symbols:
                return left
        return formula

    def _synthetic_snapshot(self) -> KnowledgeSnapshot:
        """A snapshot that carries the signatures of the local symbols.

        The encoder needs the signature of every symbol it encodes; the
        local symbols are not canonical, so a throw away snapshot is
        built for the check.  It never leaves the checker.
        """
        concepts: list = []
        for symbol_id, symbol in sorted(self.symbols.items()):
            kind = getattr(symbol, "kind", ConceptKind.PREDICATE)
            if not isinstance(kind, ConceptKind):
                kind = ConceptKind.PREDICATE
            concepts.append(
                CanonicalConcept(
                    id=symbol_id,
                    name=str(getattr(symbol, "name", symbol_id) or symbol_id),
                    kind=kind,
                    definition=str(getattr(symbol, "definition", "") or ""),
                    signature=getattr(symbol, "signature", None),
                    scope=str(getattr(symbol, "scope", "") or ""),
                    aliases=tuple(getattr(symbol, "aliases", ()) or ()),
                    local_ids=(symbol_id,),
                    source_refs=tuple(getattr(symbol, "source_refs", ()) or ()),
                )
            )
        return KnowledgeSnapshot(canonical_symbols=tuple(concepts))


def _case_mismatch(left: DefinitionSpec, right: DefinitionSpec) -> str:
    """The reason why the two definitions do not talk about the same object.

    The case variable of a binder is bound by the concept the binder
    ranges over.  When the two definitions bind the same variable to
    different concepts, they are about different objects and no relation
    can be decided between them.
    """
    left_rule = _rule_of(left)
    right_rule = _rule_of(right)
    left_keys = _case_keys(left_rule)
    right_keys = _case_keys(right_rule)
    for name in sorted(set(left_keys) & set(right_keys)):
        if left_keys[name] != right_keys[name]:
            return (
                "the two definitions do not talk about the same object: the binder "
                + name
                + " is bound to "
                + left_keys[name]
                + " on one side and to "
                + right_keys[name]
                + " on the other"
            )
    return ""


def _case_keys(rule: Rule) -> dict:
    from ..core.rewrite import collect_variables

    keys: dict = {}
    for expr in rule.all_exprs():
        for name in collect_variables(expr, set()):
            keys[name] = LocalDefinitionEncoder.case_key(name, rule)
    return keys
