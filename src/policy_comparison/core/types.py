"""V2 shared type contract (Doc/V2-Architecture.md section 3).

Everything the four modules exchange is described here.  The module has no
dependency on any business module: core must stay at the bottom of the
dependency graph.

Migrated from the V1 policy_comparison.schemas module (baseline commit
2030a922b20db3970686a6a176162a719386a08e).  The differences are deliberate:

* ValueType / Signature / Binder keep the V1 semantics but no longer carry
  a "must be in the global registry" gate -- a local symbol may exist before
  M2 has normalised it.
* LiteralExpr gained "unit" so that an exact rational amount keeps its
  dimension instead of being flattened into a float.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Side(str, Enum):
    """Which body of rules a rule belongs to."""

    EXTERNAL = "external"
    INTERNAL = "internal"

    @classmethod
    def from_manifest(cls, raw: str) -> "Side":
        """Map the extraction manifest's upper/lower to a side."""
        value = (raw or "").strip().lower()
        if value in ("upper", "external"):
            return cls.EXTERNAL
        if value in ("lower", "internal"):
            return cls.INTERNAL
        raise ValueError("unknown side " + repr(raw))


class Modality(str, Enum):
    """Normative modality of a rule.

    O = obligation, F = prohibition, P = permission, C = constitutive
    (definitional) rule.  A permission is never an obligation: the two are
    encoded differently by verify.encode.
    """

    OBLIGATION = "O"
    PROHIBITION = "F"
    PERMISSION = "P"
    CONSTITUTIVE = "C"


class RuleKind(str, Enum):
    """What a rule is (Doc/V2-Architecture.md section 3.3)."""

    NORM = "norm"
    DEFINITION = "definition"
    RELATION = "relation"
    FACT = "fact"


class ConceptKind(str, Enum):
    """The kind of a local or canonical concept."""

    ENTITY_TYPE = "entity_type"
    ENTITY = "entity"
    PREDICATE = "predicate"
    ACTION = "action"
    ATTRIBUTE = "attribute"
    EVENT = "event"
    ENUM = "enum"


class RelationKind(str, Enum):
    """The logical relation between two canonical symbols."""

    EQUIVALENT = "equivalent"
    SUBCLASS = "subclass"
    IMPLIES = "implies"
    DISJOINT = "disjoint"
    RELATED = "related"
    UNKNOWN = "unknown"


class ExprTypeKind(str, Enum):
    """Type families of the typed AST."""

    BOOL = "bool"
    ENTITY_TYPE = "entity_type"
    INT = "int"
    RATIONAL = "rational"
    ENUM = "enum"
    TIME_POINT = "time_point"
    DURATION = "duration"
    UNKNOWN = "unknown"


class ValueType(BaseModel):
    """Type of an expression node."""

    model_config = ConfigDict(frozen=True)

    kind: ExprTypeKind
    unit: Optional[str] = None
    domain: Optional[tuple[str, ...]] = None

    @model_validator(mode="after")
    def _check(self) -> "ValueType":
        if self.kind is ExprTypeKind.ENUM:
            if not self.domain:
                raise ValueError("enum type requires a non-empty finite domain")
            if len(set(self.domain)) != len(self.domain):
                raise ValueError("enum domain contains duplicates")
        elif self.domain is not None:
            raise ValueError("domain only allowed for enum types")
        # A numeric type without a unit is a number whose dimension
        # is known but whose unit is not stated yet: the unit is fixed
        # by the other side of the comparison.  It is not the same as an
        # unknown type.
        if self.kind not in (
            ExprTypeKind.RATIONAL,
            ExprTypeKind.DURATION,
            ExprTypeKind.TIME_POINT,
        ) and self.unit:
            raise ValueError("unit only allowed for rational/duration/time_point")
        return self

    def compatible_with(self, other: "ValueType") -> bool:
        if self.kind is not other.kind:
            return False
        if self.kind in (
            ExprTypeKind.RATIONAL,
            ExprTypeKind.DURATION,
            ExprTypeKind.TIME_POINT,
        ):
            # a unit that is not stated yet does not conflict with a
            # unit that is stated: the stated one wins
            if self.unit is None or other.unit is None:
                return True
            return self.unit == other.unit
        if self.kind is ExprTypeKind.ENUM:
            return set(self.domain or ()) == set(other.domain or ())
        return True

    def describe(self) -> str:
        """The type as a message names it.

        The unit belongs to the name of a numeric type: a rational in
        fen and a rational in percent are not the same type, and a
        message that says only "rational" hides the difference that
        the comparison of the two would refuse.
        """
        if self.kind is ExprTypeKind.ENUM:
            return "enum[" + ",".join(self.domain or ()) + "]"
        if self.unit:
            return self.kind.value + "[" + self.unit + "]"
        return self.kind.value


BOOL_TYPE = ValueType(kind=ExprTypeKind.BOOL)
UNKNOWN_TYPE = ValueType(kind=ExprTypeKind.UNKNOWN)


class ParamSpec(BaseModel):
    """One named parameter of a signature."""

    model_config = ConfigDict(frozen=True)

    name: str
    type: ValueType

    @model_validator(mode="after")
    def _check(self) -> "ParamSpec":
        if not self.name.strip():
            raise ValueError("parameter name must not be empty")
        return self


class Signature(BaseModel):
    """Ordered, named parameter list plus the return type."""

    model_config = ConfigDict(frozen=True)

    params: tuple[ParamSpec, ...] = ()
    returns: ValueType = BOOL_TYPE

    @model_validator(mode="after")
    def _check(self) -> "Signature":
        names = [p.name for p in self.params]
        if len(set(names)) != len(names):
            raise ValueError("duplicate parameter names in signature")
        return self

    @property
    def arity(self) -> int:
        return len(self.params)

    def param_names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.params)


class SourceSpan(BaseModel):
    """Half-open Unicode codepoint range into the original text."""

    model_config = ConfigDict(frozen=True)

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    basis: str = "codepoint"
    paragraph: Optional[int] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check(self) -> "SourceSpan":
        if self.end < self.start:
            raise ValueError("span end must be >= start")
        return self

    def contains(self, offset: int) -> bool:
        return self.start <= offset < self.end


class SourceRef(BaseModel):
    """Provenance of a semantic object.

    quote is the exact substring of the source text; span is the verified
    range of that quote inside the item's original text.  A source ref
    without a verified quote is a claim, not evidence, and the validator
    rejects it.
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str
    doc_version: str = ""
    item_id: str
    article_path: tuple[str, ...] = ()
    span: Optional[SourceSpan] = None
    quote: str = ""
    basis: str = "item_text"

    @model_validator(mode="after")
    def _check(self) -> "SourceRef":
        if not self.item_id:
            raise ValueError("source ref must carry an item id")
        if not self.quote.strip():
            raise ValueError("source ref must carry the quoted original text")
        return self


class EvidenceRef(BaseModel):
    """Provenance attached to a logical node."""

    model_config = ConfigDict(frozen=True)

    item_id: Optional[str] = None
    quote: str = ""
    span: Optional[SourceSpan] = None
    note: str = ""

    @model_validator(mode="after")
    def _check(self) -> "EvidenceRef":
        if self.item_id is None and not self.quote and not self.note:
            raise ValueError("evidence must carry item_id, quote or an explicit note")
        return self


class ScopedSymbol(BaseModel):
    """A symbol together with the scope it lives in.

    A scoped symbol is the atom of the knowledge base: M1 creates local
    ones, M2 turns them into canonical ones.  scope describes the
    situations the symbol is defined in; two symbols with different scopes
    are never merged without an explicit, evidenced mapping.
    """

    model_config = ConfigDict(frozen=True)

    local_id: str
    name: str
    kind: ConceptKind
    definition: str = ""
    signature: Optional[Signature] = None
    scope: str = ""
    validity: str = ""
    aliases: tuple[str, ...] = ()
    source_refs: tuple[SourceRef, ...] = ()
    unresolved: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> "ScopedSymbol":
        if not self.name.strip():
            raise ValueError("symbol " + self.local_id + " has no name")
        return self


#: How a binder denotes its objects.  The formalisation of the
#: clause states it, and the case model reads it: the identity of an
#: object, the admission of the rule and the verdict of a comparison all
#: depend on it.  It is never inferred from the name of the variable.
#:
#: * arbitrary -- the clause speaks of an arbitrary participant of the
#:   type.  Two binders of the same concept in the same business role
#:   denote the same actor of the case.
#: * definite -- the clause speaks of one particular object.  The object
#:   is named by the referent, so that two particular objects of one
#:   concept do not collapse into one actor.
#: * existential -- the clause is about the existence of such an object.
#: * multiple -- the clause speaks of more than one object of the type.
#:   The single case model has one actor per concept and cannot carry
#:   them, so the rule is not admitted.
#: * undetermined -- the referent or the condition of instantiation
#:   cannot be determined from the text.  The identity of the object is
#:   an open question and the comparison that depends on it stays open.
QUANTIFICATIONS = (
    "arbitrary",
    "definite",
    "existential",
    "multiple",
    "undetermined",
)


class Binder(BaseModel):
    """A bound variable of a rule with its type and optional finite domain."""

    model_config = ConfigDict(frozen=True)

    name: str
    type: ValueType
    domain: Optional[tuple[str, ...]] = None
    concept_id: Optional[str] = None
    evidence: tuple[EvidenceRef, ...] = ()
    #: How the binder denotes its objects.  Stated by the formalisation
    #: of the clause, never guessed.
    quantification: str = "arbitrary"
    #: The particular object a definite binder denotes.
    referent: str = ""
    #: The concept that denotes the business role of the object, for
    #: example the winning supplier of the current procurement.  The
    #: concept type and the business role are two layers: two objects of
    #: one type that play different roles are two actors of the case.
    role: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "Binder":
        if self.domain is not None and self.type.kind is not ExprTypeKind.ENUM:
            raise ValueError("binder domain only allowed for enum-typed binders")
        if self.quantification not in QUANTIFICATIONS:
            raise ValueError(
                "the quantification " + repr(self.quantification) + " is not one of "
                + ", ".join(QUANTIFICATIONS)
            )
        if self.quantification == "definite" and not self.referent.strip():
            raise ValueError("a definite binder must name the object it denotes")
        return self


class ArgumentMapping(BaseModel):
    """Parameter mapping between two symbols."""

    model_config = ConfigDict(frozen=True)

    lhs_params: tuple[str, ...] = ()
    rhs_params: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return dict(zip(self.lhs_params, self.rhs_params))


class LocalID(str):
    """(item_id, role, ordinal) identity of a local symbol."""

    __slots__ = ()


class CanonicalID(str):
    """Stable identity of a canonical symbol."""

    __slots__ = ()
