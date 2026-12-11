"""V2 M3: the encoding of the typed AST into Z3.

This module is the single place where the typed AST becomes a formula.
The equivalence check and the compliance check share it, so that the
background theory B is encoded once and in one way: there is no second
background builder that could drift away from the first one.

The semantics:

* activation.  A norm rule is activated by the guard of its formula.
  The formula is the single source of the semantic content of a rule
  (core.logic.norm_projection), so a revision of the formula really
  changes the formula the solver sees.
* obligation.  An internal obligation contributes the state constraint
  "not activated or the consequent holds".
* prohibition.  An internal prohibition contributes "not activated or
  the consequent does not hold".
* permission.  A permission constrains nothing.  It is never treated as
  an obligation: it is kept apart and compared by its own semantics.
* constitutive.  A definition is encoded by its declared direction:
  equivalent is a two way equivalence, implies is one way, disjoint is
  a mutual exclusion.
* entities.  The case variable of an entity typed binder is bound by
  the concept the binder ranges over (core.types.Binder.concept_id).
  Two binders of the same concept share one case variable, two binders
  of different concepts never share one, and renaming a binder does not
  change the logic.  A binder without a concept falls back to the
  position heuristic and the fallback is recorded in the limitations of
  the query; it is never silent.
* relations.  A relation is encoded under its guard and with its
  argument mapping: a relation that only holds under a guard is not
  turned into an unconditional fact, and a relation that only holds for
  one case is not turned into a universal fact.
* numbers.  Rational values are exact Z3 reals; money has been converted
  into fen by the compiler, so two amounts in different units are
  comparable without a second conversion.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional, Sequence

import z3

from ..core.logic import Definition, Expr, Fact, Relation, Rule, norm_projection
from ..core.rewrite import (
    case_key,
    cross_clause_actors,
    interchangeable_binders,
    multiple_binders,
    undetermined_binders,
)
from ..core.records import KnowledgeSnapshot
from ..core.types import ExprTypeKind, Modality, RelationKind, RuleKind


#: The case model of the run, in the words a reviewer can check.  Every
#: object of the case is the concept its binder ranges over; the rules
#: of the domain that bind the same concept speak about the same
#: object.  A conclusion that is made in this model is a statement about
#: that case and not about every actor of the regulation, and every
#: result that uses it says so.
CASE_MODEL_LIMITATION = (
    "the decision is made in the single case model of this run: every canonical "
    "concept denotes one actor of the case, and every rule that binds that "
    "concept speaks about that actor; the conclusion is a statement about this "
    "case and not about every actor of the regulation"
)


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


def _mentions(expr: Expr, symbol_id: str) -> bool:
    """Whether the expression mentions the symbol."""
    if expr.op == "apply" and expr.symbol_id == symbol_id:
        return True
    return any(_mentions(arg, symbol_id) for arg in expr.args)


def _biconditional_sides(formula: Expr) -> Optional[tuple]:
    """The two sides of a two way implication written as a conjunction.

    The intermediate representation has no operator for a two way
    implication, so one is written as the conjunction of the two
    implications.  The two sides are the sides of the equivalence.
    """
    if formula.op != "and" or len(formula.args) != 2:
        return None
    left, right = formula.args
    if left.op != "implies" or right.op != "implies":
        return None
    if len(left.args) != 2 or len(right.args) != 2:
        return None
    if left.args[1] != right.args[0] or left.args[0] != right.args[1]:
        return None
    return left.args[0], left.args[1]


def _variables_of(expr: Expr, out: Optional[set] = None) -> set:
    """Every variable name of an expression."""
    if out is None:
        out = set()
    if expr.op == "var":
        out.add(expr.name)
    for arg in expr.args:
        _variables_of(arg, out)
    return out


def _linked_rule_id(identifier: str) -> str:
    """The rule a background element was derived from.

    M2 names a definition "def:" + rule_id and a fact "fact:" + rule_id,
    so the origin of a background element is recoverable and the side of
    an element can be decided.
    """
    for prefix in ("def:", "fact:"):
        if identifier.startswith(prefix):
            return identifier[len(prefix) :]
    return ""


def _fact_items(fact: Fact) -> set:
    """The items a fact comes from."""
    return {ref.item_id for ref in fact.source_refs if ref.item_id}


def _definition_items(snapshot: KnowledgeSnapshot, definition: Definition) -> set:
    """The items a definition comes from."""
    items: set = set()
    if definition.item_id:
        items.add(definition.item_id)
    rule_id = _linked_rule_id(definition.id)
    if rule_id:
        for rule in list(snapshot.i_norms) + list(snapshot.e_norms):
            if rule.rule_id == rule_id:
                items.update(rule.item_ids)
    return items


def _definition_side(snapshot: KnowledgeSnapshot, definition: Definition) -> str:
    """The side a definition comes from: internal, external or unknown."""
    rule_id = _linked_rule_id(definition.id)
    if not rule_id:
        return ""
    for rule in snapshot.e_norms:
        if rule.rule_id == rule_id:
            return "external"
    for rule in snapshot.i_norms:
        if rule.rule_id == rule_id:
            return "internal"
    return ""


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


@dataclass
class EncodedRuleSet:
    """The encoding of one rule set.

    constraints are the constraints the rules impose.  permissions are
    kept apart, because a permission constrains nothing and is compared
    by its own semantics.  omitted carries the reason of every rule the
    fragment does not support.
    """

    constraints: list = field(default_factory=list)
    permissions: list = field(default_factory=list)
    omitted: list = field(default_factory=list)

    @property
    def labels(self) -> tuple:
        return tuple(label for label, _ in self.constraints)

    def conjunction(self):
        """The joint formula of the rule set.

        The joint formula is the conjunction of the constraints of the
        rules; a rule set without a constraint has the neutral element,
        and a permission never contributes one.
        """
        if not self.constraints:
            return z3.BoolVal(True)
        terms = [term for _, term in self.constraints]
        if len(terms) == 1:
            return terms[0]
        return z3.And(*terms)


class Encoder:
    """The deterministic AST to Z3 compiler of one query."""

    def __init__(
        self,
        snapshot: KnowledgeSnapshot,
        *,
        rules: Sequence[Rule] = (),
        background: Sequence = (),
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
        self._current_rule: Optional[Rule] = None
        self._limitations: list = []
        self._limitation_keys: set = set()
        self._cross_clause = cross_clause_actors(self.rules)
        self._case_role_overrides: dict = {}

    # -- public ---------------------------------------------------------

    def build(self) -> EncodedQuery:
        """Encode the rules and the background of the query.

        The formula hash is the hash of the real SMT-LIB rendering of the
        constraints, so two different inputs really produce two
        different hashes.
        """
        rule_set = self.rule_set_constraints(self.rules)
        for label, term in rule_set.constraints:
            self.query.assumptions[label] = term
        for index, expr in enumerate(self.background):
            self.query.assumptions["bg:" + str(index)] = self.encode(expr)
        self.query.formula_hash = self.formula_hash(
            list(self.query.assumptions.values())
        )
        self.query.limits = list(self._limitations)
        return self.query

    def formula_hash(self, terms: Sequence) -> str:
        """The SHA-256 of the SMT-LIB rendering of a set of constraints."""
        solver = z3.Solver()
        if terms:
            solver.add(*terms)
        return hashlib.sha256(solver.to_smt2().encode("utf-8")).hexdigest()

    @property
    def limitations(self) -> tuple:
        """The limitations of the encoding, in the order they appeared."""
        return tuple(self._limitations)

    @property
    def cross_clause_actors(self) -> dict:
        """The concepts that more than one clause of the query binds.

        The case model has one actor per concept, so a concept that two
        clauses bind is an actor whose identity the model cannot decide.
        """
        return dict(self._cross_clause)

    def bound_objects(self, rules: Sequence[Rule]) -> set:
        """The objects the rules bind, the way the encoder resolves them.

        The identity of an object is the concept its binder ranges over
        together with the position of the binder among the binders of
        that concept.  A binder that declares no concept is named by
        the position heuristic, and that name depends on the name of
        the variable: two sides that bind their objects under different
        names bind different objects, and the comparison of such two
        sides would be a comparison of two different situations.
        """
        out: set = set()
        for rule in rules:
            names: set = set()
            for expr in rule.all_exprs():
                self._collect_entity_variables(expr, names)
            with self._as_rule(rule):
                for name in sorted(names):
                    out.add(self._case_role(name))
        return out

    def undetermined_objects(self, rules: Sequence[Rule]) -> list:
        """The objects whose identity is an open question.

        Two situations leave the identity of an object open: the
        referent of the object is not determined by the text, and the
        business role of the object was declared but the shared library
        does not know it.  A comparison that depends on such an object
        is not decided, and the pairs (rule id, binder) are reported so
        that the caller can say which object it is.
        """
        out: list = []
        for rule in rules:
            for binder in undetermined_binders(rule):
                out.append((rule.rule_id, binder.name))
            for binder in rule.binders:
                if not binder.role:
                    continue
                if binder.type.kind is not ExprTypeKind.ENTITY_TYPE:
                    continue
                if self.snapshot.concept(binder.role) is None:
                    out.append((rule.rule_id, binder.name))
                    self._limit(
                        "the business role "
                        + binder.role
                        + " of the object bound by "
                        + binder.name
                        + " of the rule "
                        + rule.rule_id
                        + " is not a concept of the shared library, so the "
                        + "identity of that object stays an open question and "
                        + "it is not shared with the objects of its type"
                    )
        return out

    def denotation_counts(self, rules: Sequence[Rule]) -> dict:
        """How the entity binders of the rules denote their objects."""
        counts: dict = {}
        for rule in rules:
            for binder in rule.binders:
                if binder.type.kind is not ExprTypeKind.ENTITY_TYPE:
                    continue
                counts[binder.quantification] = (
                    counts.get(binder.quantification, 0) + 1
                )
        return counts

    def case_model_audit(self) -> str:
        """What the single case model merges, in the words of a reviewer.

        A concept that more than one clause binds denotes one actor of
        the case in every clause that binds it.  The model says so and
        every conclusion that uses it is scoped to the case; the audit
        makes the merge visible instead of leaving it to be found.
        """
        clauses = sorted({c for values in self._cross_clause.values() for c in values})
        counts = self.denotation_counts(self.rules)
        audit = ""
        if self._cross_clause:
            audit = (
                str(len(self._cross_clause))
                + " of the objects of the case are bound by more than one clause ("
                + ", ".join(clauses[:10])
                + "): under the single case model they denote one actor of this case"
            )
        if counts:
            audit = (
                audit
                + "; the objects are denoted as "
                + ", ".join(
                    name + ": " + str(value)
                    for name, value in sorted(counts.items())
                )
            )
        return audit

    def _admit_rule(self, rule: Rule) -> None:
        """Whether the case model may carry this rule.

        One situation makes the identity of an object undecidable, and
        it is reported instead of being decided by the solver: two
        binders of the same concept that play the same role.  The
        formula does not say which of them is the first one, so the
        order of the names would decide it, and an alpha renaming would
        change the meaning of the rule.

        A rule that is not admitted is left out of the domain and the
        reason is recorded; it never produces a weaker verdict.
        """
        ambiguous = interchangeable_binders(rule)
        if ambiguous:
            raise UnsupportedFragment(
                "the rule binds an object that the roles cannot tell apart",
                "the binders "
                + ", ".join(ambiguous)
                + " of the rule "
                + rule.rule_id
                + " are interchangeable, so the rule has no binding identity",
            )
        existential = [
            binder
            for binder in rule.binders
            if binder.quantification == "existential"
            and binder.type.kind is ExprTypeKind.ENTITY_TYPE
        ]
        if existential:
            # The existence of an object is a different requirement from
            # the requirement of an arbitrary participant: a single case
            # model holds one actor and cannot say whether some other
            # object would satisfy it.  The rule leaves the domain and
            # the reason is recorded, so that the conclusion is not
            # drawn over a model that cannot carry it.
            raise UnsupportedFragment(
                "the rule requires the existence of an object",
                "the binders "
                + ", ".join(binder.name for binder in existential)
                + " of the rule "
                + rule.rule_id
                + " require the existence of such an object, which the single "
                + "case model of the run cannot decide",
            )
        several = multiple_binders(rule)
        if several:
            # The clause speaks of more than one object of the type.  The
            # single case model has one actor per concept and cannot
            # carry them, so the rule is left out of the domain and the
            # reason is recorded.  It never produces a weaker verdict.
            raise UnsupportedFragment(
                "the rule binds more than one object of a concept",
                "the binders "
                + ", ".join(binder.name for binder in several)
                + " of the rule "
                + rule.rule_id
                + " speak of more than one object, which the single case "
                + "model of the run cannot express",
            )
        open_objects = undetermined_binders(rule)
        if open_objects:
            self._limit(
                "the referent of "
                + ", ".join(binder.name for binder in open_objects)
                + " of the rule "
                + rule.rule_id
                + " cannot be determined from the text, so the identity of "
                + "that object stays an open question"
            )

    def rule_constraint(self, rule: Rule) -> Optional[z3.BoolRef]:
        """The state constraint of one rule.

        A permission contributes nothing; every other modality contributes
        the constraint that ties the guard of the formula to its body.
        The guard and the body are read from the formula, so a revision
        of the formula really changes the constraint.
        """
        if rule.kind is not RuleKind.NORM:
            return None
        if rule.modality is Modality.PERMISSION:
            return None
        guard, consequent = self._projection(rule)
        with self._as_rule(rule):
            activation = self.encode(guard)
            body = self.encode(consequent)
            if rule.modality is Modality.PROHIBITION:
                return z3.Implies(activation, z3.Not(body))
            return z3.Implies(activation, body)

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
            left_term = self.encode(expr.args[0])
            right_term = self.encode(expr.args[1])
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

    def actor_keys(self, rule: Rule) -> dict:
        """The identity of every object a rule binds.

        The key is the one the encoder binds the case variable by: the
        concept the binder ranges over, the position of the binder
        among the binders of that concept and the business role the
        shared library knows.  Two rules that bind the same object bind
        the same key, and two rules that do not never do.
        """
        out: dict = {}
        for binder in rule.binders:
            out[binder.name] = case_key(
                rule, binder.name, self._canonical_role(binder)
            )
        return out

    def rule_expr(self, rule: Rule, expr: Expr) -> z3.ExprRef:
        """Encode an expression of a rule in the context of its binders."""
        with self._as_rule(rule):
            return self.encode(expr)

    # -- the rule sets --------------------------------------------------

    def rule_set_constraints(self, rules: Sequence[Rule]) -> EncodedRuleSet:
        """The constraints of a rule set, by the semantics of each rule.

        Every rule of the set is encoded by its own semantics: a norm
        rule by its modality, a definition by its declared direction, a
        fact as an assertion and a relation as the relation itself.
        Nothing is filtered by kind: a rule that only one side produced
        never disappears.
        """
        out = EncodedRuleSet()
        for rule in rules:
            try:
                self._encode_rule(rule, out)
            except UnsupportedFragment as exc:
                out.omitted.append(
                    (rule.rule_id, (exc.reason + " " + exc.detail).strip())
                )
        return out

    def domain_constraints(
        self, rules: Sequence[Rule], *, side: str = "internal"
    ) -> EncodedRuleSet:
        """The constraints of one system (I or E).

        A definition or a fact that is already part of the shared
        background is not encoded twice.  A definition that the shared
        knowledge base has not validated stays out of the internal
        domain: a proposal is not an axiom, and an external definition
        never becomes an internal fact.
        """
        background_definitions = {
            definition.id for definition in self._validated_definitions()
        }
        known_definitions = {
            "def:" + definition.id for definition in self.snapshot.definitions
        }
        background_facts = {fact.id for fact in self.snapshot.b_facts}
        out = EncodedRuleSet()
        for rule in rules:
            if rule.kind is RuleKind.DEFINITION:
                definition_id = "def:" + rule.rule_id
                if definition_id in background_definitions:
                    # the definition is already an axiom of the background
                    continue
                if definition_id in known_definitions and side == "internal":
                    # the definition exists but was never validated
                    out.omitted.append(
                        (
                            rule.rule_id,
                            "the definition is not validated and is therefore not an axiom",
                        )
                    )
                    continue
            if rule.kind is RuleKind.FACT and "fact:" + rule.rule_id in background_facts:
                # the fact is already part of the background
                continue
            try:
                self._encode_rule(rule, out)
            except UnsupportedFragment as exc:
                out.omitted.append(
                    (rule.rule_id, (exc.reason + " " + exc.detail).strip())
                )
        return out

    def _encode_rule(self, rule: Rule, out: EncodedRuleSet) -> None:
        self._admit_rule(rule)
        if rule.kind is RuleKind.NORM:
            if rule.modality is Modality.PERMISSION:
                guard, consequent = self._projection(rule)
                with self._as_rule(rule):
                    out.permissions.append(
                        (rule.rule_id, self.encode(guard), self.encode(consequent))
                    )
                return
            constraint = self.rule_constraint(rule)
            if constraint is not None:
                out.constraints.append(("rule:" + rule.rule_id, constraint))
            return
        if rule.kind is RuleKind.DEFINITION:
            out.constraints.append(
                ("definition:" + rule.rule_id, self.definition_rule_constraint(rule))
            )
            return
        if rule.kind is RuleKind.FACT:
            out.constraints.append(
                ("fact:" + rule.rule_id, self.rule_expr(rule, rule.formula))
            )
            return
        if rule.kind is RuleKind.RELATION:
            out.constraints.append(
                ("relation:" + rule.rule_id, self.rule_expr(rule, rule.formula))
            )
            return
        raise UnsupportedFragment("the unknown rule kind " + repr(rule.kind))

    # -- the background -------------------------------------------------

    def background_constraints(self, *, exclude_items: Sequence[str] = ()) -> tuple:
        """The constraints of the shared background theory B.

        Only shared knowledge enters B: a background fact, a validated
        global definition and a validated relation.  A definition that the
        shared knowledge base has not validated, a relation that is still
        pending and every element that belongs to an item under
        comparison stay out of B: the comparison must not justify itself
        with the very rules it compares.

        The second element of the result carries the reason of every
        element that was left out, so that nothing disappears silently.
        """
        excluded = set(exclude_items)
        constraints: list = []
        omitted: list = []
        for fact in self.snapshot.b_facts:
            if fact.status not in ("validated", "proposed"):
                omitted.append(
                    (fact.id, "the fact has the status " + repr(fact.status), "pending")
                )
                continue
            if excluded & _fact_items(fact):
                omitted.append(
                    (
                        fact.id,
                        "the fact belongs to an item that is under comparison",
                        "pending",
                    )
                )
                continue
            try:
                constraints.append(("fact:" + fact.id, self.fact_constraint(fact)))
            except UnsupportedFragment as exc:
                omitted.append(
                    (fact.id, (exc.reason + " " + exc.detail).strip(), "unsupported")
                )
        for definition in self.snapshot.definitions:
            if definition.status != "validated":
                omitted.append(
                    (
                        definition.id,
                        "the definition is not validated and is not an axiom",
                        "pending",
                    )
                )
                continue
            if definition.scope.strip():
                omitted.append(
                    (
                        definition.id,
                        "the definition is scoped and its scope cannot be encoded as an axiom",
                        "pending",
                    )
                )
                continue
            if _definition_side(self.snapshot, definition) == "external":
                omitted.append(
                    (
                        definition.id,
                        "the definition comes from the external side and is not a shared fact",
                        "pending",
                    )
                )
                continue
            if excluded & _definition_items(self.snapshot, definition):
                omitted.append(
                    (
                        definition.id,
                        "the definition belongs to an item that is under comparison",
                        "pending",
                    )
                )
                continue
            try:
                constraints.append(
                    ("definition:" + definition.id, self.definition_constraint(definition))
                )
            except UnsupportedFragment as exc:
                omitted.append(
                    (definition.id, (exc.reason + " " + exc.detail).strip(), "unsupported")
                )
        for relation in self.snapshot.validated_relations():
            try:
                constraints.append(
                    ("relation:" + relation.id, self.relation_constraint(relation))
                )
            except UnsupportedFragment as exc:
                omitted.append(
                    (relation.id, (exc.reason + " " + exc.detail).strip(), "unsupported")
                )
        for relation in self.snapshot.relations:
            if relation.status == "validated":
                continue
            omitted.append(
                (
                    relation.id,
                    "the relation has the status " + repr(relation.status),
                    "pending",
                )
            )
        return constraints, omitted

    def _validated_definitions(self) -> list:
        return [
            definition
            for definition in self.snapshot.definitions
            if definition.status == "validated" and not definition.scope.strip()
        ]

    def fact_constraint(self, fact: Fact) -> z3.ExprRef:
        """The assertion of one background fact."""
        return self.encode(fact.expr)

    def definition_constraint(self, definition: Definition) -> z3.ExprRef:
        """The axiom of one definition, by its declared direction."""
        left, right, symmetric = self._definition_sides(
            definition.symbol_id, definition.formula
        )
        return self._definition_axiom(
            left, right, definition.direction, symmetric, definition.symbol_id
        )

    def definition_rule_constraint(self, rule: Rule) -> z3.ExprRef:
        """The axiom of one definition rule, by its declared direction."""
        symbol_id = rule.defined_symbol
        if not symbol_id:
            raise UnsupportedFragment(
                "the definition rule "
                + rule.rule_id
                + " does not declare the symbol it defines"
            )
        left, right, symmetric = self._definition_sides(symbol_id, rule.formula)
        with self._as_rule(rule):
            return self._definition_axiom(
                left, right, rule.definition_direction, symmetric, symbol_id
            )

    def _definition_sides(self, symbol_id: str, formula: Expr) -> tuple:
        """The two sides of a definition.

        A definition is an equality or an implication; anything else
        cannot be read as a definition and is reported as unsupported.

        The intermediate representation has no operator for a two way
        implication, and a definition that states one is written as the
        conjunction of the two implications.  That is the encoding the
        formalisation is told to produce, so the encoder reads it: a
        definition that is written this way is an equivalence of the two
        sides and not a fragment that nothing can read.
        """
        if formula.op in ("eq", "implies") and len(formula.args) == 2:
            return formula.args[0], formula.args[1], formula.op == "eq"
        biconditional = _biconditional_sides(formula)
        if biconditional is not None:
            return biconditional[0], biconditional[1], True
        raise UnsupportedFragment(
            "a definition must be an equality or an implication, not " + repr(formula.op)
        )

    def _definition_axiom(
        self,
        left: Expr,
        right: Expr,
        direction: str,
        symmetric: bool,
        symbol_id: str,
    ) -> z3.ExprRef:
        """The axiom of a definition, by its direction."""
        if (
            left.type.kind is not ExprTypeKind.BOOL
            or right.type.kind is not ExprTypeKind.BOOL
        ):
            if direction != "equivalent":
                raise UnsupportedFragment(
                    "the definition direction " + repr(direction) + " needs two Boolean sides"
                )
            return self.encode(left) == self.encode(right)
        if direction == "equivalent":
            return z3.And(
                z3.Implies(self.encode(left), self.encode(right)),
                z3.Implies(self.encode(right), self.encode(left)),
            )
        if direction == "implies":
            if symmetric and symbol_id:
                # an equality has no direction of its own: the symbol
                # that is defined is the sufficient side of the inclusion
                if not _mentions(left, symbol_id) and _mentions(right, symbol_id):
                    left, right = right, left
            return z3.Implies(self.encode(left), self.encode(right))
        if direction == "disjoint":
            return z3.Not(z3.And(self.encode(left), self.encode(right)))
        raise UnsupportedFragment("the unknown definition direction " + repr(direction))

    def relation_constraint(self, relation: Relation) -> z3.ExprRef:
        """The axiom of one relation, with its guard and its argument mapping."""
        lhs, rhs = self._relation_terms(relation)
        kind = relation.kind
        if kind is RelationKind.EQUIVALENT:
            axiom = lhs == rhs
        elif kind in (RelationKind.IMPLIES, RelationKind.SUBCLASS):
            axiom = z3.Implies(lhs, rhs)
        elif kind is RelationKind.DISJOINT:
            axiom = z3.Not(z3.And(lhs, rhs))
        else:
            raise UnsupportedFragment("the relation kind " + kind.value + " is not an axiom")
        if relation.guard is not None:
            # a relation that only holds under a guard is not an
            # unconditional fact
            return z3.Implies(self._relation_guard(relation), axiom)
        return axiom

    def _relation_guard(self, relation) -> z3.ExprRef:
        """The guard of a relation, on the objects of the relation.

        The variables of the guard have to be the objects of the
        relation: a guard that speaks about another object is a
        different statement.
        """
        overrides = self._case_role_overrides
        self._case_role_overrides = self._relation_guard_roles(relation)
        try:
            return self.encode(relation.guard)
        finally:
            self._case_role_overrides = overrides

    def _relation_guard_roles(self, relation) -> dict:
        """The identity of every object the guard of a relation mentions."""
        names: set = set()
        for expr in relation.guard.all_exprs():
            self._collect_entity_variables(expr, names)
        out: dict = {}
        for name in sorted(names):
            roles: set = set()
            for rule in self.rules:
                for expr in rule.all_exprs():
                    used: set = set()
                    self._collect_entity_variables(expr, used)
                    if name in used:
                        roles.add(self._case_role_in(rule, name))
            if len(roles) != 1:
                raise UnsupportedFragment(
                    "the object of the guard of the relation is undetermined",
                    "the rules do not agree on one identity for the variable "
                    + name
                    + " that the guard of the relation "
                    + relation.id
                    + " mentions",
                )
            out[name] = next(iter(roles))
        return out

    def _relation_constraint(self, relation) -> z3.ExprRef:
        """The axiom of one relation (kept for the callers of the module)."""
        return self.relation_constraint(relation)

    def _relation_terms(self, relation) -> tuple:
        """The two sides of a relation, on the same objects.

        The argument mapping of the relation decides which argument of
        the right hand side belongs to which argument of the left hand
        side; without it the arguments are applied in the declared order.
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
            role = self._relation_case_role(relation.lhs, index)
            if role is None:
                role = self._relation_case_role(relation.rhs, index)
            if role is None:
                # Neither side of the relation is mentioned by the rules.
                # The relation is then about the object the rules talk
                # about, so that a chain of relations stays a chain and
                # a contradiction between them is really a contradiction.
                role = self._only_rule_role()
            if role is None:
                # The object of the relation cannot be decided.  The
                # relation is then left out of the theory with the
                # reason, instead of being bound to an object that the
                # rules never talk about: a relation that constrains an
                # unrelated constant changes nothing and says nothing.
                raise UnsupportedFragment(
                    "the object of the relation at position " + str(index) + " is undetermined",
                    "the rules do not bind one object at that position of the relation "
                    + relation.id
                    + ", so the relation cannot be bound to the objects of the case",
                )
            key = "case:" + role
            term = self.query.entity_constants.get(key)
            if term is None:
                term = z3.Int(_safe_name("C", key))
                self.query.entity_constants[key] = term
            args.append(term)
        lhs_args = list(args)
        rhs_args = self._reorder_arguments(relation, lhs_args)
        lhs_function = self._function(relation.lhs, None)
        rhs_function = self._function(relation.rhs, None)
        if not lhs_args:
            return lhs_function(), rhs_function()
        return lhs_function(*lhs_args), rhs_function(*rhs_args)

    def _reorder_arguments(self, relation, args: list) -> list:
        """Apply the argument mapping of a relation to the arguments.

        The mapping names the parameter of the left hand side and the
        parameter of the right hand side that stand for the same object.
        """
        mapping = relation.argument_mapping or {}
        if not mapping:
            return list(args)
        lhs_concept = self.snapshot.concept(relation.lhs)
        rhs_concept = self.snapshot.concept(relation.rhs)
        if lhs_concept is None or rhs_concept is None:
            raise UnsupportedFragment("the relation " + relation.id + " has no signature")
        lhs_params = [param.name for param in lhs_concept.signature.params]
        rhs_params = [param.name for param in rhs_concept.signature.params]
        reordered: list = [None] * len(args)
        for source_index, lhs_name in enumerate(lhs_params):
            target_name = mapping.get(lhs_name)
            if target_name is None:
                raise UnsupportedFragment(
                    "the argument mapping of the relation "
                    + relation.id
                    + " does not cover the parameter "
                    + lhs_name
                )
            if target_name not in rhs_params:
                raise UnsupportedFragment(
                    "the argument mapping of the relation "
                    + relation.id
                    + " names the unknown parameter "
                    + target_name
                )
            reordered[rhs_params.index(target_name)] = args[source_index]
        if any(arg is None for arg in reordered):
            raise UnsupportedFragment(
                "the argument mapping of the relation " + relation.id + " is not total"
            )
        return reordered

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

    def _case_role_in(self, rule: Rule, name: str) -> str:
        """The identity of an object of a rule, the way the rule uses it.

        The identity is read in the context of the rule that owns the
        binder, so that it is the same identity the rule itself is
        encoded with.
        """
        with self._as_rule(rule):
            return self._case_role(name)

    def _only_rule_role(self) -> Optional[str]:
        """The identity of the only object the rules talk about.

        A chain of relations mentions symbols that no rule mentions.
        The link of the chain is then the object the rules do talk
        about, and it is undetermined when the rules talk about more
        than one object.
        """
        roles: set = set()
        for rule in self.rules:
            for expr in rule.all_exprs():
                names: set = set()
                self._collect_entity_variables(expr, names)
                for name in names:
                    roles.add(self._case_role_in(rule, name))
        if len(roles) == 1:
            return next(iter(roles))
        return None

    def _relation_case_role(self, symbol_id: str, index: int) -> Optional[str]:
        """The object of a position of a symbol, as the rules use it.

        A relation has to speak about the objects that the rules speak
        about, otherwise it constrains a constant that nothing else
        mentions and the mathematical consequence of the relation is
        empty.  The object is therefore the identity that the rules
        give to the binder at that position, and it is undetermined
        when the rules do not agree on one identity there.
        """
        roles: set = set()
        for rule in self.rules:
            for expr in rule.all_exprs():
                names: set = set()
                self._collect_variable_at(expr, symbol_id, index, names)
                for name in names:
                    roles.add(self._case_role_in(rule, name))
        if len(roles) == 1:
            return next(iter(roles))
        return None

    def _collect_variable_at(self, expr, symbol_id: str, index: int, out: set) -> None:
        if expr.op == "apply" and expr.symbol_id == symbol_id and index < len(expr.args):
            argument = expr.args[index]
            if argument.op == "var":
                out.add(argument.name)
        for argument in expr.args:
            self._collect_variable_at(argument, symbol_id, index, out)

    # -- internals ------------------------------------------------------

    def _projection(self, rule: Rule) -> tuple:
        """The guard and the consequent of a norm rule, read off its formula."""
        try:
            return norm_projection(rule)
        except ValueError as exc:
            raise UnsupportedFragment(
                "the rule " + rule.rule_id + " has no implication formula", str(exc)
            ) from exc

    class _RuleContext:
        """The binder context of one rule while it is encoded."""

        def __init__(self, encoder: "Encoder", rule: Optional[Rule]) -> None:
            self.encoder = encoder
            self.rule = rule
            self.previous = None

        def __enter__(self) -> "Encoder":
            self.previous = self.encoder._current_rule
            self.encoder._current_rule = self.rule
            return self.encoder

        def __exit__(self, *exc_info) -> None:
            self.encoder._current_rule = self.previous

    def _as_rule(self, rule: Optional[Rule]):
        return Encoder._RuleContext(self, rule)

    def _limit(self, message: str) -> None:
        if message in self._limitation_keys:
            return
        self._limitation_keys.add(message)
        self._limitations.append(message)
        self.query.limits.append(message)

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
        raise UnsupportedFragment("cannot encode a literal of type " + kind.value)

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

    def _case_variable(self, name: str, expr: Optional[Expr] = None) -> z3.ExprRef:
        """The case variable of an entity typed binder.

        The variable is shared by every binder that ranges over the same
        concept.  A binder without a concept falls back to the position
        heuristic, and the fallback is recorded in the limitations of the
        query.
        """
        role = self._case_role(name)
        key = "case:" + role
        term = self.query.entity_constants.get(key)
        if term is None:
            self._limit(CASE_MODEL_LIMITATION)
            term = z3.Int(_safe_name("C", key))
            self.query.entity_constants[key] = term
        return term

    def _case_role(self, name: str) -> str:
        """The role of a binder: its concept when it declares one."""
        override = self._case_role_overrides.get(name)
        if override is not None:
            return override
        rule = self._current_rule
        if rule is not None:
            for binder in rule.binders:
                if binder.name != name:
                    continue
                if binder.concept_id:
                    # The concept alone is not an identity: two binders of
                    # the same concept in the same rule are two different
                    # objects.  The binding identity tells them apart and
                    # keeps the same object shared across the rules.
                    return case_key(rule, name, self._canonical_role(binder))
                self._limit(
                    "the binder "
                    + name
                    + " of the rule "
                    + rule.rule_id
                    + " has no concept, so its case variable is bound by the "
                    + "position heuristic and not by the concept"
                )
                break
        role = self._binder_roles.get(name)
        if role is None:
            role = self._role_of(name)
            self._binder_roles[name] = role
        return role

    def _canonical_role(self, binder) -> str:
        """The business role of the object, when the shared library knows it.

        The role is a concept of the knowledge base.  A role that the
        shared library does not contain does not fall back to the
        concept: two objects of one type that play different roles are
        two actors of the case, and sharing them because the role is
        still unknown is exactly the mistake the case model was
        changed for.  The identity of such an object stays open.
        """
        if not binder.role:
            return ""
        if self.snapshot.concept(binder.role) is not None:
            return binder.role
        return ""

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
        concept, so that a comparison of two numbers stays a comparison
        of two numbers and a predicate stays Boolean.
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
                "the symbol "
                + symbol_id
                + " has the unsupported return type "
                + returns.kind.value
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
