"""V2 record contract: the objects that travel between the modules.

Doc/V2-Architecture.md section 3 defines the four shared records:
LocalBundle (M1 output), KnowledgeSnapshot (M2 output, M4 input/output),
CheckResult (M3 output) and DiagnosticIssue/Patch (M3 output, M4 input).

Every record carries a version and a content hash, so that a run can prove
that a stage consumed exactly the output of the previous stage.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from .logic import Definition, Expr, Fact, Relation, Rule
from .types import (
    BOOL_TYPE,
    ArgumentMapping,
    ConceptKind,
    EvidenceRef,
    Modality,
    RelationKind,
    RuleKind,
    ScopedSymbol,
    Side,
    Signature,
    SourceRef,
    ValueType,
)

#: Version of the record contract.
RECORD_VERSION = "pc-records/2.1"

#: Version of the KnowledgeSnapshot structure.
SNAPSHOT_VERSION = "pc-snapshot/2.3"


def canonical_json(obj: Any) -> str:
    """Canonical JSON: sorted keys, no insignificant whitespace, UTF-8 kept."""
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump(mode="json")
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def content_hash(obj: Any) -> str:
    """SHA-256 of the canonical JSON encoding."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def alignment_basis(snapshot: "KnowledgeSnapshot") -> str:
    """Inputs that can invalidate concept bindings independently of norm edits."""
    return content_hash({
        "concepts": [c.model_dump(mode="json", exclude={"revision"}) for c in snapshot.canonical_symbols],
        "mappings": [m.model_dump(mode="json") for m in snapshot.local_to_canonical],
        "definitions": [d.model_dump(mode="json") for d in snapshot.definitions],
        "facts": [f.model_dump(mode="json") for f in snapshot.b_facts],
        "relations": [r.model_dump(mode="json") for r in snapshot.relations],
        "background_rules": [
            rule.model_dump(mode="json")
            for rule in (*snapshot.i_norms, *snapshot.e_norms, *snapshot.independent_norms)
            if rule.kind is not RuleKind.NORM
        ],
    })


def to_jsonable(obj: Any) -> Any:
    """The one serialisation contract of the whole system.

    Every record that leaves a module is a pydantic model, a dataclass
    with a to_dict method, or a plain container of those.  The report,
    the review packet and the artefacts of the run all use this
    function, so that a dataclass can never crash the report and a
    pydantic model is never written twice in two different shapes.

    The contract is explicit: a pydantic model is dumped in JSON mode,
    a dataclass uses its own to_dict, a mapping is copied key by key, a
    sequence becomes a list and everything else is written as its text.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, dict):
        return {str(key): to_jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(value) for value in obj]
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        return to_jsonable(to_dict())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(dataclasses.asdict(obj))
    if isinstance(obj, Enum):
        return obj.value
    return str(obj)


def text_hash(text: str) -> str:
    """SHA-256 of raw text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class LocalConcept(ScopedSymbol):
    """A concept produced by M1 for one item.

    local_id is (item_id, role, ordinal): the identity never depends on the
    name, so two items that use the same word keep separate symbols until
    M2 proves them equivalent.
    """

    model_config = ConfigDict(frozen=True)

    item_id: str = ""
    role: str = "A"
    ordinal: int = 0

    @property
    def key(self) -> str:
        return self.local_id


class LocalBundle(BaseModel):
    """The single structured output of one M1 call.

    Only two semantic objects exist: concepts and rules.  Everything else
    is engineering metadata.  There is no separate natural-language summary
    of conditions, obligations, behaviours or exceptions -- those live in
    the formulas of the rules.
    """

    model_config = ConfigDict(frozen=True)

    item_id: str
    side: Side
    role: str = "A"
    status: str = "complete"
    concepts: tuple[LocalConcept, ...] = ()
    rules: tuple[Rule, ...] = ()
    unresolved: tuple[str, ...] = ()
    source_hash: str = ""
    model: str = ""
    prompt_hash: str = ""
    schema_version: str = RECORD_VERSION
    attempts: int = 1
    error: str = ""
    elapsed_ms: float = 0.0
    usage: dict = Field(default_factory=dict)

    def symbol_ids(self) -> set:
        return {c.local_id for c in self.concepts}

    def concept_by_id(self) -> dict:
        return {c.local_id: c for c in self.concepts}

    def hash(self) -> str:
        payload = {
            "item_id": self.item_id,
            "role": self.role,
            "status": self.status,
            "concepts": [c.model_dump(mode="json") for c in self.concepts],
            "rules": [r.model_dump(mode="json") for r in self.rules],
            "unresolved": list(self.unresolved),
        }
        return content_hash(payload)


class CanonicalConcept(BaseModel):
    """A normalised symbol of the shared knowledge base."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    kind: ConceptKind
    definition: str = ""
    signature: Optional[Signature] = None
    scope: str = ""
    aliases: tuple[str, ...] = ()
    local_ids: tuple[str, ...] = ()
    source_refs: tuple[SourceRef, ...] = ()
    revision: int = 0

    def hash(self) -> str:
        return content_hash(self.model_dump(mode="json"))


class LocalToCanonical(BaseModel):
    """How one local symbol maps into the canonical knowledge base."""

    model_config = ConfigDict(frozen=True)

    local_id: str
    canonical_id: Optional[str] = None
    status: str = "mapped"
    argument_mapping: Optional[ArgumentMapping] = None
    evidence: tuple[SourceRef, ...] = ()
    reason: str = ""
    revision: int = 0


class PendingSemantic(BaseModel):
    """A candidate relation or binding that was not decided.

    A pending semantic is a hypothesis, not an axiom.  It never enters the
    background theory B; it is consumed by the optimiser and by the
    sensitivity analysis.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    kind: str = "relation"
    symbol_ids: tuple[str, ...] = ()
    rule_ids: tuple[str, ...] = ()
    candidate_interpretations: tuple[dict, ...] = ()
    scope: str = ""
    argument_mapping: Optional[ArgumentMapping] = None
    evidence: tuple[SourceRef, ...] = ()
    status: str = "pending"
    depends_on: tuple[str, ...] = ()
    note: str = ""

    def hash(self) -> str:
        return content_hash(self.model_dump(mode="json"))


class KnowledgeSnapshot(BaseModel):
    """An immutable, versioned view of the shared knowledge base.

    revision increases with every accepted change; parent_hash links to the
    previous snapshot so that the history of the knowledge base is
    replayable.  Every stage of the pipeline records the hash of the
    snapshot it consumed.
    """

    model_config = ConfigDict(frozen=True)

    revision: int = 0
    parent_hash: str = ""
    source_manifest_hash: str = ""
    canonical_symbols: tuple[CanonicalConcept, ...] = ()
    local_to_canonical: tuple[LocalToCanonical, ...] = ()
    definitions: tuple[Definition, ...] = ()
    relations: tuple[Relation, ...] = ()
    b_facts: tuple[Fact, ...] = ()
    i_norms: tuple[Rule, ...] = ()
    e_norms: tuple[Rule, ...] = ()
    #: the revisions of the independent formalisation that the optimiser
    #: has accepted.  The independent formalisation itself stays in the
    #: immutable artefacts of the run; a revision of one of its rules is
    #: carried here, in the working knowledge state, and the equivalence
    #: check reads the revised rule instead of the original one.
    independent_norms: tuple[Rule, ...] = ()
    #: The rules that do not type check.  They are kept, so that the
    #: gap stays visible and the report can show it, but they are not
    #: rules of the shared knowledge base: the solver and the
    #: equivalence check must not read them as usable rules.  Each of
    #: them carries the reason in its unresolved entries.
    unsupported_norms: tuple[Rule, ...] = ()
    unresolved: tuple[str, ...] = ()
    pending_semantics: tuple[PendingSemantic, ...] = ()
    provenance: dict = Field(default_factory=dict)
    snapshot_version: str = SNAPSHOT_VERSION

    def hash(self) -> str:
        payload = {
            "revision": self.revision,
            "parent_hash": self.parent_hash,
            "source_manifest_hash": self.source_manifest_hash,
            "canonical_symbols": [c.model_dump(mode="json") for c in self.canonical_symbols],
            "local_to_canonical": [m.model_dump(mode="json") for m in self.local_to_canonical],
            "definitions": [d.model_dump(mode="json") for d in self.definitions],
            "relations": [r.model_dump(mode="json") for r in self.relations],
            "b_facts": [f.model_dump(mode="json") for f in self.b_facts],
            "i_norms": [r.model_dump(mode="json") for r in self.i_norms],
            "e_norms": [r.model_dump(mode="json") for r in self.e_norms],
            "independent_norms": [
                r.model_dump(mode="json") for r in self.independent_norms
            ],
            "unsupported_norms": [
                r.model_dump(mode="json") for r in self.unsupported_norms
            ],
            "pending_semantics": [p.model_dump(mode="json") for p in self.pending_semantics],
        }
        return content_hash(payload)

    def concept(self, canonical_id: str) -> Optional[CanonicalConcept]:
        for c in self.canonical_symbols:
            if c.id == canonical_id:
                return c
        return None

    def mapping_for(self, local_id: str) -> Optional[LocalToCanonical]:
        for m in self.local_to_canonical:
            if m.local_id == local_id:
                return m
        return None

    def pending_by_id(self, pending_id: str) -> Optional[PendingSemantic]:
        for p in self.pending_semantics:
            if p.id == pending_id:
                return p
        return None

    def validated_relations(self) -> list:
        """Only validated logical edges may enter the background theory B."""
        return [
            r
            for r in self.relations
            if r.status == "validated"
            and r.kind
            in (
                RelationKind.EQUIVALENT,
                RelationKind.SUBCLASS,
                RelationKind.IMPLIES,
                RelationKind.DISJOINT,
            )
        ]


class ModelBounds(BaseModel):
    """The finite bounds under which a query was decided."""

    model_config = ConfigDict(frozen=True)

    domains: dict = Field(default_factory=dict)
    numeric_bounds: dict = Field(default_factory=dict)
    description: str = ""


class Witness(BaseModel):
    """A model witnessing a satisfiable query."""

    model_config = ConfigDict(frozen=True)

    assignments: dict = Field(default_factory=dict)
    described_facts: tuple[str, ...] = ()
    support_rule_ids: tuple[str, ...] = ()
    source_refs: tuple[SourceRef, ...] = ()


class CheckResult(BaseModel):
    """The result of one verification query.

    status is sat / unsat / unknown / unsupported / error.  A sat answer is
    a counterexample in the model, not a business conclusion; an unsat
    answer is an implication under the given model, not a proof that the
    business is compliant.
    """

    model_config = ConfigDict(frozen=True)

    query_id: str
    type: str
    snapshot_hash: str
    all_input_rule_ids: tuple[str, ...] = ()
    formula_hash: str = ""
    status: str = "unknown"
    disposition: str = "unknown"
    witness: Optional[Witness] = None
    unsat_core: tuple[str, ...] = ()
    replay_status: str = "not_attempted"
    source_refs: tuple[SourceRef, ...] = ()
    limitations: tuple[str, ...] = ()
    model_bounds: ModelBounds = Field(default_factory=ModelBounds)
    solver_version: str = ""
    solver_calls: int = 0
    timing_ms: float = 0.0
    target_rule_id: str = ""
    target_item_ids: tuple[str, ...] = ()
    smt2_path: str = ""
    phase: str = ""
    note: str = ""


class DiagnosticIssue(BaseModel):
    """A problem found by the verifier and handed to the optimiser.

    The two kinds of counterexample are distinguished: a formalisation
    disagreement (the two independent formalisations differ) and a cross
    policy counterexample (the internal rules do not entail the external
    target).
    """

    model_config = ConfigDict(frozen=True)

    id: str
    kind: str
    phase: str
    snapshot_hash: str
    origin_query: str = ""
    rule_ids: tuple[str, ...] = ()
    symbol_ids: tuple[str, ...] = ()
    witness: Optional[Witness] = None
    evidence: tuple[SourceRef, ...] = ()
    truth_values: dict = Field(default_factory=dict)
    detail: str = ""
    status: str = "open"
    merged_into: str = ""
    root_cause: str = ""


class Patch(BaseModel):
    """A proposed or applied change of the shared knowledge base.

    The operations are restricted to the three optimisation objects of the
    V2 contract: concept normalisation, logical relation completion and
    rule modelling revision.
    """

    model_config = ConfigDict(frozen=True)

    patch_id: str
    base_hash: str
    operations: tuple[dict, ...] = ()
    reason: str = ""
    source_refs: tuple[SourceRef, ...] = ()
    expected_affected_ids: tuple[str, ...] = ()
    regression_check_ids: tuple[str, ...] = ()
    status: str = "proposed"
    issue_ids: tuple[str, ...] = ()
    applied_revision: int = 0
    rejected_reason: str = ""
    evidence_refs: tuple[str, ...] = ()


class OptimizationRound(BaseModel):
    """The record of one optimiser round.

    A round is a progress record and not a shared knowledge object: it
    is written once the round is over, with the reason why the loop
    stopped, so it is not frozen.
    """

    round_index: int
    phase: str
    input_snapshot_hash: str
    output_snapshot_hash: str = ""
    issues_in: int = 0
    issues_handled: int = 0
    patches_proposed: int = 0
    patches_accepted: int = 0
    patches_rejected: int = 0
    rechecks_run: int = 0
    unresolved: int = 0
    elapsed_ms: float = 0.0
    stop_reason: str = ""
    notes: tuple[str, ...] = ()
