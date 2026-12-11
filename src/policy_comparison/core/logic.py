"""V2 typed logic: the AST, the rules and the semantic version.

Migrated from the V1 policy_comparison.schemas AST (baseline commit
2030a922b20db3970686a6a176162a719386a08e).  The AST itself is unchanged so
that the V1 type checker, the V1 unit conversion and the V1 Z3 encoding can
be reused; what is new is Rule, which replaces the V1 Norm as the single
semantic carrier and makes the modality part of the rule itself rather than
a side field.

The AST is deliberately small: a rule is a formula over symbols, binders and
exact numbers.  Conditions, obligations, behaviours and exceptions live
inside the formula; there is no separate natural-language slot layer.
"""
from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .types import (
    BOOL_TYPE,
    Binder,
    EvidenceRef,
    Modality,
    RelationKind,
    RuleKind,
    Side,
    SourceRef,
    ValueType,
)

#: Semantic version of the logic contract.  Bumped whenever the AST or the
#: rule structure changes in a way that invalidates stored artefacts.
LOGIC_VERSION = "pc-logic/2.1"


class ExprBase(BaseModel):
    """Common base of every expression node: a declared type and provenance."""

    model_config = ConfigDict(frozen=True)

    type: ValueType
    evidence: tuple[EvidenceRef, ...] = ()

    @property
    def has_evidence(self) -> bool:
        return bool(self.evidence)


class LiteralExpr(ExprBase):
    """A constant.

    value is a bool, an int, or a string.  A string carries either an enum
    value, a time point, or an exact rational written as "n/d".  unit
    records the dimension of a numeric literal so that amounts stay
    comparable across the corpus.
    """

    op: Literal["literal"] = "literal"
    value: Union[bool, int, str]
    unit: Optional[str] = None
    args: tuple["Expr", ...] = ()


class VarExpr(ExprBase):
    """A bound variable."""

    op: Literal["var"] = "var"
    name: str
    args: tuple["Expr", ...] = ()


class ApplyExpr(ExprBase):
    """Application of a symbol to arguments."""

    op: Literal["apply"] = "apply"
    symbol_id: str
    args: tuple["Expr", ...] = ()


class NotExpr(ExprBase):
    op: Literal["not"] = "not"
    args: tuple["Expr", ...]


class AndExpr(ExprBase):
    op: Literal["and"] = "and"
    args: tuple["Expr", ...]


class OrExpr(ExprBase):
    op: Literal["or"] = "or"
    args: tuple["Expr", ...]


class ImpliesExpr(ExprBase):
    op: Literal["implies"] = "implies"
    args: tuple["Expr", ...]


class CmpExpr(ExprBase):
    """Comparison; op selects the relation.

    One class covers the five relations, so the operator has a default
    that makes the node constructible; the compiler always states the
    relation explicitly.
    """

    op: Literal["eq", "lt", "le", "gt", "ge"] = "eq"
    args: tuple["Expr", ...]


class AddExpr(ExprBase):
    op: Literal["add"] = "add"
    args: tuple["Expr", ...]


class SubExpr(ExprBase):
    op: Literal["sub"] = "sub"
    args: tuple["Expr", ...]


class MulConstExpr(ExprBase):
    """Multiplication by an integer literal constant (keeps arithmetic linear)."""

    op: Literal["mul_const"] = "mul_const"
    args: tuple["Expr", ...]


Expr = Annotated[
    Union[
        LiteralExpr,
        VarExpr,
        ApplyExpr,
        NotExpr,
        AndExpr,
        OrExpr,
        ImpliesExpr,
        CmpExpr,
        AddExpr,
        SubExpr,
        MulConstExpr,
    ],
    Field(discriminator="op"),
]


class Rule(BaseModel):
    """One formalised rule.

    A rule is a formula, not a slot bag.  formula holds the whole
    normative content: the scope, the condition, the obligation, the
    exception and the threshold all live inside it.  modality says how the
    formula is read by verify.encode:

    * O -- the consequent must hold whenever the activation holds;
    * F -- the consequent must not hold whenever the activation holds;
    * P -- the consequent may hold; it constrains nothing;
    * C -- constitutive: the formula is the definition.

    For a norm rule the activation is scope and condition, and the
    consequent is the norm content.  Both are stored inside formula as an
    implication, so that exception logic stays explicit and the solver
    never has to guess how the parts combine.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str
    kind: RuleKind
    modality: Modality
    side: Side
    item_ids: tuple[str, ...] = ()
    binders: tuple[Binder, ...] = ()
    formula: Expr
    activation: Optional[Expr] = None
    scope: Optional[Expr] = None
    condition: Optional[Expr] = None
    consequent: Optional[Expr] = None
    exceptions: tuple[Expr, ...] = ()
    #: the free-text scope of the rule, when the model stated it in words
    scope_text: str = ""
    validity: str = ""
    unresolved: tuple[str, ...] = ()
    source_refs: tuple[SourceRef, ...] = ()
    revision: int = 0
    #: The symbol a definition rule defines.  It is stated by the model
    #: and never guessed from the shape of the formula: a composite
    #: definition ("Major(x) <-> Procurement(x) and Amount(x) > 1M")
    #: mentions more than one symbol and would be lost by a heuristic.
    defined_symbol: Optional[str] = None
    #: The direction of a definition rule: equivalent, implies or
    #: disjoint.  A definition that states only a one way inclusion is
    #: not an equivalence and must not be read as one.
    definition_direction: str = "equivalent"

    @model_validator(mode="after")
    def _check(self) -> "Rule":
        if not self.rule_id:
            raise ValueError("rule must have an id")
        names = [b.name for b in self.binders]
        if len(set(names)) != len(names):
            raise ValueError("rule " + self.rule_id + ": duplicate binder names")
        if self.kind is not RuleKind.NORM and self.activation is not None:
            raise ValueError(
                "rule " + self.rule_id + ": only a norm rule may declare an activation"
            )
        return self

    def all_exprs(self) -> list:
        """Every expression contained in this rule (for type checking)."""
        out = [self.formula]
        for expr in (self.activation, self.scope, self.condition, self.consequent):
            if expr is not None:
                out.append(expr)
        out.extend(self.exceptions)
        return out


def norm_projection(rule: Rule) -> tuple:
    """The activation and the consequent of a norm rule, read off its formula.

    The formula is the single source of the semantic content of a rule.
    The activation and the consequent are projections of it, so that a
    revision of the formula can never leave the internal representation
    behind.  The compiler, the validator and the patch transaction all
    go through this function.

    A prohibition is stored with the prohibited action as its
    consequent: the negation lives in the formula, so that the solver
    reads the prohibition from the formula and the report reads the
    banned action from the consequent.
    """
    formula = rule.formula
    if formula.op != "implies" or len(formula.args) != 2:
        raise ValueError("rule " + rule.rule_id + ": a norm rule must be an implication")
    guard, body = formula.args
    if rule.modality is Modality.PROHIBITION:
        consequent = body.args[0] if (body.op == "not" and len(body.args) == 1) else body
    else:
        consequent = body
    return guard, consequent


def rebuild_rule_fields(rule: Rule) -> Rule:
    """The rule whose internal fields agree with its formula.

    The formula is the single source of the semantic content.  When a
    revision changes the formula, the activation and the consequent
    have to follow, otherwise the solver would still read the old
    fields while the report shows the new formula.  This function is
    the one deterministic path that keeps them together.
    """
    if rule.kind is not RuleKind.NORM:
        return rule
    try:
        guard, consequent = norm_projection(rule)
    except ValueError:
        return rule
    return rule.model_copy(
        update={
            "activation": guard,
            "consequent": consequent,
            "revision": rule.revision + 1,
        }
    )


class Definition(BaseModel):
    """A definition of a canonical symbol.

    formula is the defining condition.  It is not automatically an axiom of
    the background theory: only a definition whose source is applicable to
    the whole domain enters B.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    symbol_id: str
    formula: Expr
    scope: str = ""
    source_refs: tuple[SourceRef, ...] = ()
    status: str = "proposed"
    #: The direction of the definition: equivalent, implies or disjoint.
    direction: str = "equivalent"
    #: The bound variables of the definition, with their types.
    binders: tuple[Binder, ...] = ()
    #: The clause the definition comes from.
    item_id: str = ""


class Relation(BaseModel):
    """A logical relation between two canonical symbols."""

    model_config = ConfigDict(frozen=True)

    id: str
    kind: RelationKind
    lhs: str
    rhs: str
    guard: Optional[Expr] = None
    argument_mapping: Optional[dict] = None
    evidence: tuple[SourceRef, ...] = ()
    scope: str = ""
    status: str = "proposed"

    @model_validator(mode="after")
    def _check(self) -> "Relation":
        if self.lhs == self.rhs and self.kind in (
            RelationKind.SUBCLASS,
            RelationKind.DISJOINT,
        ):
            raise ValueError("relation " + self.id + ": a symbol cannot be its own kind")
        return self


class Fact(BaseModel):
    """A background fact about the enterprise.

    Absence of evidence is never evidence of absence: a fact must carry a
    source that is not the external target itself.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    expr: Expr
    source_refs: tuple[SourceRef, ...] = ()
    scope: str = ""
    status: str = "proposed"


class ExprAdapter:
    """Rebuild helper that keeps the discriminated union typing."""

    _MAPPING = {
        "literal": "LiteralExpr",
        "var": "VarExpr",
        "apply": "ApplyExpr",
        "not": "NotExpr",
        "and": "AndExpr",
        "or": "OrExpr",
        "implies": "ImpliesExpr",
        "eq": "CmpExpr",
        "lt": "CmpExpr",
        "le": "CmpExpr",
        "gt": "CmpExpr",
        "ge": "CmpExpr",
        "add": "AddExpr",
        "sub": "SubExpr",
        "mul_const": "MulConstExpr",
    }

    _CLASSES = {
        "LiteralExpr": LiteralExpr,
        "VarExpr": VarExpr,
        "ApplyExpr": ApplyExpr,
        "NotExpr": NotExpr,
        "AndExpr": AndExpr,
        "OrExpr": OrExpr,
        "ImpliesExpr": ImpliesExpr,
        "CmpExpr": CmpExpr,
        "AddExpr": AddExpr,
        "SubExpr": SubExpr,
        "MulConstExpr": MulConstExpr,
    }

    @classmethod
    def rebuild(cls, data: dict) -> Expr:
        op = data.get("op")
        name = cls._MAPPING.get(op)
        if name is None:
            raise ValueError("the unknown operator " + repr(op))
        return cls._CLASSES[name].model_validate(data)
