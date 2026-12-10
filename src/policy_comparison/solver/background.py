"""Background compiler: validated registry relations become logical axioms.

Issue #4 / R3-01.  Doc/01: only *validated* logical edges may enter the
background theory B; ``related`` only widens candidate recall.  Doc/02: B
is the independent background and definitions, and an external obligation
must never be injected into it.

This module is the single place where the background semantics are defined.
The Z3 backend, the Lean backend, the independent oracle and the evaluation
protocol all consume the BackgroundIR produced here, so they cannot disagree
about what the background says.  Each of them still encodes it with its own
encoder -- the oracle in particular keeps an independent one on purpose.

Relation semantics
------------------
For a validated relation between two *predicate* concepts (boolean
signature) the background axiom is, per argument instance:

  equivalent   A(x)  <->  B(x)
  implies      A(x)  ->   B(x)
  subclass     A(x)  ->   B(x)   (a predicate subclass is a one-way
                                   implication, never an equivalence)
  disjoint     not (A(x) and B(x))

``related`` and ``unknown`` produce no axiom.  A relation whose status is
not validated produces no axiom either.

Type level relations (both endpoints are entity types) are *not* predicate
axioms: a type hierarchy constrains which predicates may be applied to
which binder, not the truth of a proposition.  They are kept in
``type_hierarchy`` and deliberately produce no propositional constraint.

Argument alignment
------------------
Two occurrences of a symbol are the same case only when their arguments are
structurally identical after the relation argument mapping is applied.  That
is what "the same object / the same event" means in the IR: a binder name
denotes one case variable inside a query.  A relation whose two sides never
meet on an aligned instance simply does not apply to this query; that is not
an error.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from policy_comparison.builder import and_, apply, eq, implies, not_
from policy_comparison.hashing import content_hash
from policy_comparison.schemas import (
    BOOL_TYPE,
    Concept,
    EvidenceRef,
    Expr,
    ExprTypeKind,
    Fact,
    InterpretationStatus,
    Norm,
    RegistrySnapshot,
    Relation,
    RelationType,
    Unresolved,
)

from .ir import render_term


#: Relation types that carry logical content.
LOGICAL_RELATIONS = (
    RelationType.EQUIVALENT,
    RelationType.SUBCLASS,
    RelationType.IMPLIES,
    RelationType.DISJOINT,
)

#: Relation types that never become an axiom.
NON_LOGICAL_RELATIONS = (RelationType.RELATED, RelationType.UNKNOWN)


@dataclass(frozen=True)
class BackgroundAxiom:
    """One logical constraint that the background contributes to a query."""

    id: str
    relation_id: str
    kind: str  # equivalence | implication | disjoint
    lhs_symbol: str
    rhs_symbol: str
    expr: Expr
    provenance: Tuple[EvidenceRef, ...] = ()
    instance_count: int = 1

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "relation_id": self.relation_id,
            "kind": self.kind,
            "lhs_symbol": self.lhs_symbol,
            "rhs_symbol": self.rhs_symbol,
            "expr": self.expr.model_dump(mode="json"),
            "provenance": [ref.model_dump(mode="json") for ref in self.provenance],
            "instance_count": self.instance_count,
        }


@dataclass(frozen=True)
class BackgroundIR:
    """The background theory B of one query, as compiled from the registry."""

    axioms: Tuple[BackgroundAxiom, ...] = ()
    unresolved: Tuple[Unresolved, ...] = ()
    #: (subclass, superclass) pairs of the type level hierarchy.
    type_hierarchy: Tuple[Tuple[str, str], ...] = ()
    #: (relation_id, reason) of relations that produce no axiom.
    skipped: Tuple[Tuple[str, str], ...] = ()
    snapshot_revision: int = 0

    @property
    def hash(self) -> str:
        """A stable hash of the compiled background."""
        return content_hash({
            "axioms": [axiom.to_dict() for axiom in self.axioms],
            "type_hierarchy": [list(pair) for pair in self.type_hierarchy],
            "snapshot_revision": self.snapshot_revision,
        })

    def to_dict(self) -> dict:
        return {
            "hash": self.hash,
            "snapshot_revision": self.snapshot_revision,
            "axioms": [axiom.to_dict() for axiom in self.axioms],
            "unresolved": [item.model_dump(mode="json") for item in self.unresolved],
            "type_hierarchy": [list(pair) for pair in self.type_hierarchy],
            "skipped": [list(item) for item in self.skipped],
        }


def canonical_concept_id(snapshot: RegistrySnapshot, concept_id: str) -> str:
    """Resolve a concept id through the redirect chain of merged concepts."""
    by_id = {concept.id: concept for concept in snapshot.concepts}
    seen: set[str] = set()
    current = concept_id
    while current not in seen:
        seen.add(current)
        concept = by_id.get(current)
        if concept is None or not concept.replaced_by:
            return current
        current = concept.replaced_by
    return current


def _is_entity_concept(concept: Concept) -> bool:
    return concept.signature is None and concept.kind.value == "entity_type"


def _concept_by_id(snapshot: RegistrySnapshot) -> dict[str, Concept]:
    return {concept.id: concept for concept in snapshot.concepts}


def _collect_applications(
    norms: Sequence[Norm],
    facts: Sequence[Fact],
) -> dict[str, list[Tuple[Expr, ...]]]:
    """Every application of every symbol, with its argument tuple."""
    found: dict[str, list[Tuple[Expr, ...]]] = {}

    def walk(expr: Optional[Expr]) -> None:
        if expr is None:
            return
        if expr.op == "apply":
            args = tuple(expr.args)
            bucket = found.setdefault(expr.symbol_id, [])
            if args not in bucket:
                bucket.append(args)
        for arg in getattr(expr, "args", ()):
            walk(arg)

    for norm in norms:
        for expr in norm.all_exprs():
            walk(expr)
    for fact in facts:
        walk(fact.expr)
    return found


def _alignment(
    relation: Relation,
    lhs_concept: Concept,
    rhs_concept: Concept,
) -> Tuple[Optional[Tuple[Tuple[int, int], ...]], str]:
    """The parameter alignment of a relation, or a reason why there is none."""
    lhs_sig = lhs_concept.signature
    rhs_sig = rhs_concept.signature
    if lhs_sig is None or rhs_sig is None:
        return None, "the relation endpoints have no parameter signature"
    lhs_names = [param.name for param in lhs_sig.params]
    rhs_names = [param.name for param in rhs_sig.params]
    if len(lhs_names) != len(rhs_names):
        return None, (
            f"the relation endpoints have different arity "
            f"({len(lhs_names)} vs {len(rhs_names)})"
        )
    mapping = relation.argument_mapping
    if mapping is None:
        return tuple((i, i) for i in range(len(lhs_names))), ""
    if len(mapping.lhs_params) != len(mapping.rhs_params):
        return None, "the argument mapping does not pair its parameters"
    pairs: list[Tuple[int, int]] = []
    for lhs_name, rhs_name in zip(mapping.lhs_params, mapping.rhs_params):
        if lhs_name not in lhs_names or rhs_name not in rhs_names:
            return None, "the argument mapping names a parameter the concept does not have"
        pairs.append((lhs_names.index(lhs_name), rhs_names.index(rhs_name)))
    if len(pairs) != len(lhs_names):
        return None, "the argument mapping does not cover every parameter"
    return tuple(pairs), ""


def _instances_align(
    lhs_args: Tuple[Expr, ...],
    rhs_args: Tuple[Expr, ...],
    pairs: Tuple[Tuple[int, int], ...],
) -> bool:
    """True when both sides talk about the same object / the same event."""
    for lhs_pos, rhs_pos in pairs:
        if lhs_pos >= len(lhs_args) or rhs_pos >= len(rhs_args):
            return False
        if render_term(lhs_args[lhs_pos]) != render_term(rhs_args[rhs_pos]):
            return False
    return True


def _axiom_kind(relation_type: RelationType) -> str:
    if relation_type is RelationType.EQUIVALENT:
        return "equivalence"
    if relation_type in (RelationType.SUBCLASS, RelationType.IMPLIES):
        return "implication"
    return "disjoint"


def compile_background(
    snapshot: Optional[RegistrySnapshot],
    facts: Sequence[Fact] = (),
    norms: Sequence[Norm] = (),
    *,
    revision: Optional[int] = None,
) -> BackgroundIR:
    """Compile the background theory B of a query from the registry snapshot.

    ``facts`` are the enterprise background facts; they stay separate named
    assumptions (they are already validated facts, not registry relations).
    ``norms`` are the rules of the query -- the target and the internal rules
    -- and they determine which argument instances a relation can connect.
    """
    if snapshot is None:
        return BackgroundIR(snapshot_revision=revision or 0)

    concepts = _concept_by_id(snapshot)
    applications = _collect_applications(norms, facts)
    axioms: list[BackgroundAxiom] = []
    unresolved: list[Unresolved] = []
    type_hierarchy: list[Tuple[str, str]] = []
    skipped: list[Tuple[str, str]] = []

    for relation in snapshot.relations:
        if relation.status is not InterpretationStatus.VALIDATED:
            skipped.append((relation.id, "status is " + relation.status.value))
            continue
        if relation.type in NON_LOGICAL_RELATIONS:
            skipped.append((relation.id, "no logical content"))
            continue
        if relation.type not in LOGICAL_RELATIONS:
            skipped.append((relation.id, "relation type not supported"))
            continue
        if not relation.evidence:
            unresolved.append(Unresolved(
                id="relation:" + relation.id,
                reason="a logical relation without source evidence may not enter the background",
            ))
            continue

        lhs_id = canonical_concept_id(snapshot, relation.lhs)
        rhs_id = canonical_concept_id(snapshot, relation.rhs)
        lhs_concept = concepts.get(lhs_id)
        rhs_concept = concepts.get(rhs_id)
        if lhs_concept is None or rhs_concept is None:
            missing = lhs_id if lhs_concept is None else rhs_id
            unresolved.append(Unresolved(
                id="relation:" + relation.id,
                reason="the relation endpoint is not in the snapshot: " + missing,
            ))
            continue

        if lhs_concept.id != relation.lhs or rhs_concept.id != relation.rhs:
            skipped.append((relation.id, "the relation was redirected"))

        if _is_entity_concept(lhs_concept) and _is_entity_concept(rhs_concept):
            if relation.type is RelationType.SUBCLASS:
                type_hierarchy.append((lhs_id, rhs_id))
            else:
                unresolved.append(Unresolved(
                    id="relation:" + relation.id,
                    reason="a type level relation has no propositional form in the supported fragment",
                ))
            continue

        pairs, reason = _alignment(relation, lhs_concept, rhs_concept)
        if pairs is None:
            unresolved.append(Unresolved(id="relation:" + relation.id, reason=reason))
            continue
        lhs_signature = lhs_concept.signature
        rhs_signature = rhs_concept.signature
        lhs_bool = (
            lhs_signature is not None
            and lhs_signature.returns.kind is ExprTypeKind.BOOL
        )
        rhs_bool = (
            rhs_signature is not None
            and rhs_signature.returns.kind is ExprTypeKind.BOOL
        )
        if lhs_bool != rhs_bool:
            unresolved.append(Unresolved(
                id="relation:" + relation.id,
                reason="the relation endpoints do not have the same kind of signature",
            ))
            continue
        if not lhs_bool:
            # attribute level: only equality is meaningful, and only when the
            # units agree.
            if relation.type is not RelationType.EQUIVALENT:
                unresolved.append(Unresolved(
                    id="relation:" + relation.id,
                    reason="an attribute level relation has no propositional form in the supported fragment",
                ))
                continue
            lhs_unit = lhs_signature.unit if lhs_signature else None
            rhs_unit = rhs_signature.unit if rhs_signature else None
            if lhs_unit != rhs_unit:
                unresolved.append(Unresolved(
                    id="relation:" + relation.id,
                    reason="the attribute endpoints use different units: "
                    + repr(lhs_unit) + " vs " + repr(rhs_unit),
                ))
                continue

        lhs_instances = applications.get(lhs_id, [])
        rhs_instances = applications.get(rhs_id, [])
        if not lhs_instances or not rhs_instances:
            skipped.append((relation.id, "the relation does not occur in this query"))
            continue

        kind = _axiom_kind(relation.type)
        evidence = relation.evidence
        produced = 0
        # One axiom per *distinct* argument pair: the same pair may be
        # reached from several occurrences of either side.
        aligned: list[Tuple[Tuple[Expr, ...], Tuple[Expr, ...]]] = []
        seen_pairs: set[tuple] = set()
        for lhs_args in lhs_instances:
            for rhs_args in rhs_instances:
                if not _instances_align(lhs_args, rhs_args, pairs):
                    continue
                key = (
                    tuple(render_term(arg) for arg in lhs_args),
                    tuple(render_term(arg) for arg in rhs_args),
                )
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                aligned.append((lhs_args, rhs_args))
        for lhs_args, rhs_args in aligned:
                lhs_term = apply(lhs_id, lhs_args, BOOL_TYPE, evidence)
                rhs_term = apply(rhs_id, rhs_args, BOOL_TYPE, evidence)
                if kind == "equivalence":
                    constraint = eq(lhs_term, rhs_term, evidence)
                elif kind == "implication":
                    constraint = implies(lhs_term, rhs_term, evidence)
                else:
                    constraint = not_(and_(lhs_term, rhs_term, evidence=evidence), evidence)
                if relation.guard is not None:
                    constraint = implies(relation.guard, constraint, evidence)
                produced += 1
                axioms.append(BackgroundAxiom(
                    id="bg:" + relation.id + ":" + str(produced),
                    relation_id=relation.id,
                    kind=kind,
                    lhs_symbol=lhs_id,
                    rhs_symbol=rhs_id,
                    expr=constraint,
                    provenance=evidence,
                    instance_count=len(aligned),
                ))
        if produced == 0:
            skipped.append(
                (relation.id, "the relation sides never meet on one argument instance")
            )

    return BackgroundIR(
        axioms=tuple(axioms),
        unresolved=tuple(unresolved),
        type_hierarchy=tuple(type_hierarchy),
        skipped=tuple(skipped),
        snapshot_revision=revision if revision is not None else snapshot.revision,
    )


def background_assumptions(query) -> dict[str, Expr]:
    """The named background assumptions of a solver query.

    The ids are stable, so an unsat core can name the exact relation that
    produced the contradiction.
    """
    background = getattr(query, "background", None)
    if background is None:
        background = compile_background(
            query.snapshot, query.facts, (query.target, *query.rules)
        )
    return {axiom.id: axiom.expr for axiom in background.axioms}
