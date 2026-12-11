"""Unified typed schemas for the Policy-Comparison regulation compiler.

This module is the single shared contract (Issue #1 / M0). Every other module
(M1 ontology, M2 compiler, M3 index, M4 solver, M5 evaluation) reads and writes
these types only -- no module may define its own rule format.

Contract source: Doc/02-formal-contract.md (types, Expr AST, Norm, CheckResult)
and Doc/01-ontology.md (Concept / Mention / Relation).
"""
from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Side(str, Enum):
    """Which body of rules a rule belongs to."""

    EXTERNAL = "external"
    INTERNAL = "internal"


class Modality(str, Enum):
    """Norm modality: obligation | prohibition | permission | constitutive."""

    OBLIGATION = "obligation"
    PROHIBITION = "prohibition"
    PERMISSION = "permission"
    CONSTITUTIVE = "constitutive"


class InterpretationStatus(str, Enum):
    """Lifecycle of a Norm / Relation / Mention."""

    CANDIDATE = "candidate"
    VALIDATED = "validated"
    REJECTED = "rejected"
    UNRESOLVED = "unresolved"
    DEPRECATED = "deprecated"


class ConceptKind(str, Enum):
    """Doc/01 concept kinds."""

    ENTITY_TYPE = "entity_type"
    ROLE = "role"
    OBJECT_TYPE = "object_type"
    ACTION = "action"
    EVENT = "event"
    PREDICATE = "predicate"
    ATTRIBUTE = "attribute"
    RELATION = "relation"
    INDIVIDUAL = "individual"


class RelationType(str, Enum):
    """Doc/01 logical relation taxonomy."""

    EQUIVALENT = "equivalent"
    SUBCLASS = "subclass"
    IMPLIES = "implies"
    DISJOINT = "disjoint"
    RELATED = "related"
    UNKNOWN = "unknown"


class ExprTypeKind(str, Enum):
    """Supported expression types (Doc/02)."""

    BOOL = "bool"
    ENTITY_TYPE = "entity_type"
    INT = "int"
    RATIONAL = "rational"
    ENUM = "enum"
    TIME_POINT = "time_point"
    DURATION = "duration"
    UNKNOWN = "unknown"


class Disposition(str, Enum):
    """Doc/02 final disposition vocabulary. Not a binary classification."""

    COVERED_IN_MODEL = "covered_in_model"
    MODEL_GAP = "model_gap"
    EXPLICIT_CONFLICT_CANDIDATE = "explicit_conflict_candidate"
    OMISSION_CANDIDATE = "omission_candidate"
    STRENGTHENED_IN_MODEL = "strengthened_in_model"
    NOT_APPLICABLE = "not_applicable"
    INCONSISTENT = "inconsistent"
    UNKNOWN = "unknown"
    UNSUPPORTED = "unsupported"


class SolverStatus(str, Enum):
    """Outcome of one solver query."""

    SAT = "sat"
    UNSAT = "unsat"
    UNKNOWN = "unknown"
    UNSUPPORTED = "unsupported"
    TIMEOUT = "timeout"
    ERROR = "error"


class ValueType(BaseModel):
    """Type of an expression node.

    kind selects the family. unit carries the dimension for rational /
    duration values (money prefers the minimal currency unit, e.g. fen).
    domain enumerates the finite domain for enum types.
    """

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
        else:
            if self.domain is not None:
                raise ValueError(f"domain only allowed for enum types, not {self.kind}")
        if self.kind in (
            ExprTypeKind.RATIONAL,
            ExprTypeKind.DURATION,
            ExprTypeKind.TIME_POINT,
        ) and not self.unit:
            raise ValueError(f"{self.kind} type requires a unit")
        if self.kind not in (
            ExprTypeKind.RATIONAL,
            ExprTypeKind.DURATION,
            ExprTypeKind.TIME_POINT,
        ) and self.unit:
            raise ValueError(
                f"unit only allowed for rational/duration/time_point, not {self.kind}"
            )
        return self

    def compatible_with(self, other: "ValueType") -> bool:
        """Structural compatibility used by the type checker."""
        if self.kind is not other.kind:
            return False
        if self.kind in (
            ExprTypeKind.RATIONAL,
            ExprTypeKind.DURATION,
            ExprTypeKind.TIME_POINT,
        ):
            return self.unit == other.unit
        if self.kind is ExprTypeKind.ENUM:
            return set(self.domain or ()) == set(other.domain or ())
        return True


BOOL_TYPE = ValueType(kind=ExprTypeKind.BOOL)
UNKNOWN_TYPE = ValueType(kind=ExprTypeKind.UNKNOWN)


class SourceSpan(BaseModel):
    """Anchor into the original text.

    basis=codepoint uses a half-open Unicode codepoint interval into the
    source text. basis=paragraph points at an explicit paragraph coordinate.
    Either way the anchor must resolve back to text.
    """

    model_config = ConfigDict(frozen=True)

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    basis: Literal["codepoint", "paragraph"] = "codepoint"
    paragraph: Optional[int] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check(self) -> "SourceSpan":
        if self.basis == "codepoint":
            if self.end < self.start:
                raise ValueError("span end must be >= start")
            if self.paragraph is not None:
                raise ValueError("paragraph coordinate not allowed for codepoint spans")
        else:
            if self.paragraph is None:
                raise ValueError("paragraph basis requires a paragraph index")
        return self

    def contains(self, offset: int) -> bool:
        return self.start <= offset < self.end

    def slice_of(self, text: str) -> str:
        """Return the anchored substring; raises if the span does not fit."""
        if self.basis != "codepoint":
            raise ValueError("cannot slice a paragraph-anchored span")
        if self.end > len(text):
            raise ValueError(f"span [{self.start},{self.end}) exceeds text length {len(text)}")
        return text[self.start : self.end]


class EvidenceRef(BaseModel):
    """Provenance attached to a logical node.

    Doc/02: every logical node carries provenance (item_id + span, or explicit
    background evidence).
    """

    model_config = ConfigDict(frozen=True)

    item_id: Optional[str] = None
    span: Optional[SourceSpan] = None
    context: Optional[str] = None
    note: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "EvidenceRef":
        if self.item_id is None and not self.context and not self.note:
            raise ValueError("evidence must carry item_id, context quote or explicit note")
        return self


class ExprBase(BaseModel):
    """Common base for every expression node: a declared type and provenance."""

    model_config = ConfigDict(frozen=True)

    type: ValueType
    evidence: tuple[EvidenceRef, ...] = ()

    @property
    def has_evidence(self) -> bool:
        return bool(self.evidence)


class LiteralExpr(ExprBase):
    op: Literal["literal"] = "literal"
    value: Union[bool, int, str]


class VarExpr(ExprBase):
    op: Literal["var"] = "var"
    name: str


class ApplyExpr(ExprBase):
    op: Literal["apply"] = "apply"
    symbol_id: str
    args: tuple["Expr", ...]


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
    """Equality / ordering comparison; op selects the relation."""

    op: Literal["eq", "lt", "le", "gt", "ge"]
    args: tuple["Expr", ...]


class AddExpr(ExprBase):
    op: Literal["add"] = "add"
    args: tuple["Expr", ...]


class SubExpr(ExprBase):
    op: Literal["sub"] = "sub"
    args: tuple["Expr", ...]


class MulConstExpr(ExprBase):
    """Multiplication by a literal constant only (keeps arithmetic linear)."""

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


def _squash(text: str) -> str:
    """Whitespace-insensitive form used for backlink comparison."""
    return "".join(text.split())


def _strip_markup(text: str) -> str:
    """Drop markdown headings and page markers from an excerpt."""
    kept = []
    for line in text.split("\n"):
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("<!--"):
            continue
        kept.append(line)
    return "\n".join(kept)


class DocumentRef(BaseModel):
    """Reference to a source document version."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    doc_version: str


class Item(BaseModel):
    """An atomic item of a regulation (Doc/02 input contract).

    An Item may carry several norms; atomisation must not lose AND/OR,
    qualifiers, co-reference or exceptions.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    side: Side
    doc_id: str
    doc_version: str
    article_path: tuple[str, ...] = ()
    text: str
    source_span: SourceSpan
    context: str = ""
    references: tuple[str, ...] = ()
    effective_from: Optional[str] = None
    effective_to: Optional[str] = None
    # Enforcement authority: a single body or several of them.
    authority: Optional[str] = None
    authorities: tuple[str, ...] = ()
    # The scope may be free text, several scope facets, or both.
    scope_hint: Optional[str] = None
    scope_facets: tuple[str, ...] = ()
    content_hash: str

    @model_validator(mode="after")
    def _check(self) -> "Item":
        if not self.text.strip():
            raise ValueError(f"item {self.id} has empty text")
        return self

    def verify_backlink(self, document_text: str) -> tuple[bool, str]:
        """Check that this item resolves back to its source text.

        ``source_span`` locates the item inside the *source document* named by
        (doc_id, doc_version); ``text`` is the excerpt carried by the item.
        The backlink is valid when the anchored region of the document
        contains the item text.

        Returns (ok, detail).
        """
        if self.source_span.basis == "codepoint":
            if self.source_span.end > len(document_text):
                return False, (
                    f"span [{self.source_span.start},{self.source_span.end}) exceeds "
                    f"document length {len(document_text)}"
                )
            anchored = document_text[self.source_span.start : self.source_span.end]
        else:
            return False, "paragraph-anchored spans are not codepoint verifiable"
        paragraphs = [
            _squash(line)
            for line in _strip_markup(self.text).split("\n")
            if _squash(line)
        ]
        if not paragraphs:
            return False, "item text is empty after markup removal"
        squashed_anchor = _squash(anchored)
        missing = [p for p in paragraphs if p not in squashed_anchor]
        if not missing:
            return True, ""
        return (
            False,
            f"{len(missing)} of {len(paragraphs)} item paragraphs are not present in "
            f"the anchored document region",
        )

    @property
    def document(self) -> DocumentRef:
        return DocumentRef(doc_id=self.doc_id, doc_version=self.doc_version)


class ParamSpec(BaseModel):
    """A parameter of a concept signature."""

    model_config = ConfigDict(frozen=True)

    name: str
    type: ValueType


class Signature(BaseModel):
    """Signature of a predicate / attribute / action concept."""

    model_config = ConfigDict(frozen=True)

    params: tuple[ParamSpec, ...] = ()
    returns: ValueType = BOOL_TYPE
    unit: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "Signature":
        names = [p.name for p in self.params]
        if len(set(names)) != len(names):
            raise ValueError("duplicate parameter names in signature")
        return self


class Concept(BaseModel):
    """A shared business concept.

    Identity is not determined by the name: same name with different meaning
    must use different ids.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    kind: ConceptKind
    canonical_name: str
    definition: str = ""
    scope: Optional[str] = None
    signature: Optional[Signature] = None
    aliases: tuple[str, ...] = ()
    evidence: tuple[EvidenceRef, ...] = ()
    status: InterpretationStatus = InterpretationStatus.CANDIDATE
    revision: int = 0
    replaced_by: Optional[str] = None


class Mention(BaseModel):
    """A surface form occurrence in an Item text."""

    model_config = ConfigDict(frozen=True)

    item_id: str
    span: SourceSpan
    surface: str
    context: str = ""
    concept_id: Optional[str] = None
    candidate_ids: tuple[str, ...] = ()
    status: InterpretationStatus = InterpretationStatus.CANDIDATE


class ArgumentMapping(BaseModel):
    """Parameter mapping of a relation between two concepts."""

    model_config = ConfigDict(frozen=True)

    lhs_params: tuple[str, ...] = ()
    rhs_params: tuple[str, ...] = ()


class Relation(BaseModel):
    """A logical relation between two concepts (Doc/01).

    Only validated logical edges may enter the background theory B; related
    only widens candidate recall and never yields an axiom.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    type: RelationType
    lhs: str
    rhs: str
    guard: Optional[Expr] = None
    argument_mapping: Optional[ArgumentMapping] = None
    evidence: tuple[EvidenceRef, ...] = ()
    status: InterpretationStatus = InterpretationStatus.CANDIDATE
    revision: int = 0

    @model_validator(mode="after")
    def _check(self) -> "Relation":
        if self.lhs == self.rhs and self.type in (
            RelationType.SUBCLASS,
            RelationType.DISJOINT,
        ):
            raise ValueError(f"relation {self.id}: a concept cannot be its own {self.type}")
        return self


class Fact(BaseModel):
    """A background fact about the enterprise (Doc/02).

    Absence of evidence is never evidence of absence; the world is not closed
    by default.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    expr: Expr
    evidence: tuple[EvidenceRef, ...] = (),
    status: InterpretationStatus = InterpretationStatus.VALIDATED
    validity: Optional[str] = None


class Binder(BaseModel):
    """A bound variable with its type and optional finite domain."""

    model_config = ConfigDict(frozen=True)

    name: str
    type: ValueType
    domain: Optional[tuple[str, ...]] = None
    evidence: tuple[EvidenceRef, ...] = ()
    #: 变量的实体类型概念 id；缺省表示尚未绑定具体概念
    concept_id: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "Binder":
        if self.domain is not None and self.type.kind is not ExprTypeKind.ENUM:
            raise ValueError("binder domain only allowed for enum-typed binders")
        return self


class ExceptionSpec(BaseModel):
    """An exception to a norm: condition, authorisation and covered rules."""

    model_config = ConfigDict(frozen=True)

    id: str
    condition: Expr
    authorization: Optional[Expr] = None
    covers_rule_ids: tuple[str, ...] = (),
    evidence: tuple[EvidenceRef, ...] = ()


class Carrier(BaseModel):
    """Evidence that a specific internal instrument carries an obligation."""

    model_config = ConfigDict(frozen=True)

    concept_id: Optional[str] = None
    item_ids: tuple[str, ...] = ()
    evidence: tuple[EvidenceRef, ...] = ()


class Unresolved(BaseModel):
    """A part of the norm that could not be pinned down.

    Kept explicitly: unresolved semantics must not be silently weakened.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    reason: str
    span: Optional[SourceSpan] = None
    detail: Optional[str] = None


class Norm(BaseModel):
    """A single normative rule in the typed IR (Doc/02 Rule).

    An executable artefact, not a natural-language semantic slot.
    """

    # Unknown fields are rejected: a mistyped field name must never be
    # silently dropped, which would turn a rule into a different rule.
    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str
    item_ids: tuple[str, ...]
    side: Side
    modality: Modality
    binders: tuple[Binder, ...] = ()
    scope: Optional[Expr] = None
    condition: Optional[Expr] = None
    consequent: Expr
    exceptions: tuple[ExceptionSpec, ...] = ()
    priority_refs: tuple[str, ...] = ()
    carrier: Optional[Carrier] = None
    interpretation_status: InterpretationStatus = InterpretationStatus.CANDIDATE
    unresolved: tuple[Unresolved, ...] = ()
    revision: int = 0
    evidence: tuple[EvidenceRef, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> "Norm":
        if not self.item_ids:
            raise ValueError(f"norm {self.rule_id} must reference at least one item")
        names = [b.name for b in self.binders]
        if len(set(names)) != len(names):
            raise ValueError(f"norm {self.rule_id}: duplicate binder names")
        if self.interpretation_status is InterpretationStatus.VALIDATED and self.unresolved:
            raise ValueError(
                f"norm {self.rule_id} cannot be validated while unresolved items remain"
            )
        return self

    def all_exprs(self) -> list["Expr"]:
        """Every expression contained in this norm (for type checking)."""
        out: list["Expr"] = []
        if self.scope is not None:
            out.append(self.scope)
        if self.condition is not None:
            out.append(self.condition)
        out.append(self.consequent)
        for exc in self.exceptions:
            out.append(exc.condition)
            if exc.authorization is not None:
                out.append(exc.authorization)
        return out


class RegistrySnapshot(BaseModel):
    """Frozen view of the concept registry at one revision."""

    model_config = ConfigDict(frozen=True)

    revision: int = 0
    concepts: tuple[Concept, ...] = ()
    mentions: tuple[Mention, ...] = ()
    relations: tuple[Relation, ...] = ()
    facts: tuple[Fact, ...] = ()
    snapshot_hash: str = ""

    def concept_map(self) -> dict[str, Concept]:
        return {c.id: c for c in self.concepts}

    def validated_relations(self) -> list[Relation]:
        """Only validated logical edges may enter the background theory B."""
        return [
            r
            for r in self.relations
            if r.status is InterpretationStatus.VALIDATED
            and r.type
            in (
                RelationType.EQUIVALENT,
                RelationType.SUBCLASS,
                RelationType.IMPLIES,
                RelationType.DISJOINT,
            )
        ]


class ModelBounds(BaseModel):
    """The finite bounds under which a query was decided."""

    model_config = ConfigDict(frozen=True)

    domains: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    numeric_bounds: dict[str, tuple[Optional[int], Optional[int]]] = Field(
        default_factory=dict
    )
    description: str = ""


class Applicability(BaseModel):
    """Whether the target rule actually applies."""

    model_config = ConfigDict(frozen=True)

    status: Literal["applicable", "not_applicable", "unknown"] = "unknown"
    reason: str = ""


class Witness(BaseModel):
    """A model witnessing a satisfiable query."""

    model_config = ConfigDict(frozen=True)

    assignments: dict[str, Any] = Field(default_factory=dict)
    described_facts: tuple[str, ...] = ()
    support_rule_ids: tuple[str, ...] = ()
    provenance: tuple[EvidenceRef, ...] = ()


class CoverageVerdict(BaseModel):
    """Multi-dimensional coverage result for one atomic target."""

    model_config = ConfigDict(frozen=True)

    disposition: Disposition
    supported_by: tuple[str, ...] = ()
    gap_detail: Optional[str] = None


class CheckResult(BaseModel):
    """Result of comparing one external target against internal rules.

    Doc/02 protocol: target_id, snapshot_hash, scope, model_bounds,
    applicability, satisfiable_baseline, coverage, permission_conflict,
    carrier_gap, disposition, solver_status, witness, support_rule_ids,
    unresolved, provenance, proof_ref, timing.
    """

    model_config = ConfigDict(frozen=True)

    target_id: str
    snapshot_hash: str
    scope: Optional[Expr] = None
    model_bounds: ModelBounds = Field(default_factory=ModelBounds)
    applicability: Applicability = Field(default_factory=Applicability)
    satisfiable_baseline: bool = True
    coverage: CoverageVerdict = Field(
        default_factory=lambda: CoverageVerdict(disposition=Disposition.UNKNOWN)
    )
    permission_conflict: Optional[str] = None
    carrier_gap: Optional[str] = None
    disposition: Disposition = Disposition.UNKNOWN
    solver_status: SolverStatus = SolverStatus.UNKNOWN
    witness: Optional[Witness] = None
    support_rule_ids: tuple[str, ...] = ()
    unresolved: tuple[Unresolved, ...] = ()
    provenance: tuple[EvidenceRef, ...] = ()
    proof_ref: Optional[str] = None
    query_hash: str = ""
    ir_version: str = ""
    solver_version: str = ""
    timeout_seconds: float = 0.0
    timing_ms: float = 0.0
    diagnostics: tuple[str, ...] = ()

