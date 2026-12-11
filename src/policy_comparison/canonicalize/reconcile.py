"""V2 M2: the safe reconciliation of the candidate relations.

Only an unconditional, evidenced equivalence between two compatible
symbols becomes a merge.  Everything else stays a pending semantic: a
subclass, a one way implication, a disjointness, a relation with a guard
and any relation whose evidence could not be verified.

The safety rules are the ones of the V1 reconcile module
(Archive/v1/src/policy_comparison/ontology/reconcile.py, baseline commit
2030a922b20db3970686a6a176162a719386a08e), with one addition: the whole
cluster is checked, not only the adjacent pairs.  If A is equivalent to B
and B is equivalent to C but A and C are disjoint, the merge of A and C
is refused.

A relation between two symbols that both carry a formal definition is not
decided by the model alone: it is computed with the solver.  The solver is
injected, so this module does not depend on the verification backend.

The relation checker is a callable (or an object with a "check" method)
that receives two definition specs and returns a verdict:

    check(left: DefinitionSpec, right: DefinitionSpec) -> RelationVerdict

A plain tuple is accepted as well: (kind, detail) or (kind, direction,
detail).  The kinds are equivalent / implies / disjoint / related /
unknown.  Only a *proven* verdict may become a fact; an unknown verdict
never becomes a merge and never becomes a fact.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from ..core.logic import Relation
from ..core.records import LocalConcept, LocalToCanonical, PendingSemantic
from ..core.types import (
    ArgumentMapping,
    RelationKind,
    Signature,
    SourceRef,
    ValueType,
)
from .candidates import kind_compatible
from .definitions import spec_of
from .relations import (
    DISJOINT,
    EQUIVALENT,
    LHS_TO_RHS,
    NA,
    RHS_TO_LHS,
    SYMMETRIC,
    UNKNOWN,
    DefinitionSpec,
    RelationVerdict,
)
from .text import normalise

#: The result of a computed relation between two definitional formulas.
RelationVerdictTuple = tuple

#: The relation kinds of the contract, as the solver understands them.
_RELATION_KINDS = {
    "equivalent": "equivalent",
    "subclass": "subclass",
    "implies": "implies",
    "disjoint": "disjoint",
    "related": "related",
    "unknown": "unknown",
}


def signature_compatible(
    left: Optional[Signature],
    right: Optional[Signature],
    argument_mapping: Optional[dict] = None,
) -> bool:
    """True when two symbols may be the same symbol.

    The arity and the type of every parameter have to agree, and so does
    the type the symbol returns: a symbol that returns an object and a
    symbol that returns a truth value are not the same symbol.  A symbol
    that is not declared at all never blocks a merge.

    The parameters are compared in the order the judgement mapped them,
    but only when the mapping is a complete bijection between the two
    parameter lists.  A partial mapping would compare a parameter with
    the wrong one and a guess would change the meaning of a rule, so an
    incomplete mapping falls back to the order of the two signatures.
    """
    if left is None or right is None:
        return True
    if left.arity != right.arity:
        return False
    order = _mapped_positions(left, right, argument_mapping)
    for index, param in enumerate(left.params):
        other = right.params[index if order is None else order[index]]
        if not param.type.compatible_with(other.type):
            return False
    return _returns_compatible(left.returns, right.returns)


def _mapped_positions(
    left: Signature, right: Signature, argument_mapping: Optional[dict]
) -> Optional[list]:
    """The positions of the right parameters in the order of the left ones.

    The mapping is applied only when it is a complete bijection between
    the two parameter lists.  A partial mapping compares a parameter with
    the wrong one, so the comparison falls back to the order of the two
    signatures.
    """
    if not argument_mapping:
        return None
    left_names = [param.name for param in left.params]
    right_names = [param.name for param in right.params]
    if len(argument_mapping) != len(left_names):
        return None
    if set(argument_mapping.keys()) != set(left_names):
        return None
    if set(argument_mapping.values()) != set(right_names):
        return None
    return [right_names.index(argument_mapping[name]) for name in left_names]


def _returns_compatible(left: ValueType, right: ValueType) -> bool:
    """True when two symbols may return their values alike.

    An entity type and an entity belong to the same family: the concept
    kinds are compared with that rule, so the return types are compared
    with it too.  Every other family has to agree exactly.
    """
    if left.kind is right.kind:
        return left.compatible_with(right)
    if left.kind.value in ("entity_type", "entity") and right.kind.value in (
        "entity_type",
        "entity",
    ):
        return True
    return False


def scope_conflict(left, right) -> bool:
    """True when two symbols live in different scopes.

    A scope difference is a real difference, not a formality.  Two
    scopes conflict when both are stated and they are not the same: the
    overlap of two scopes is not a global equivalence, so a symbol of
    one scope is never the same symbol as a symbol of another scope,
    whatever their names are.  An empty scope never blocks a merge.
    """
    a = normalise(getattr(left, "scope", "") or "")
    b = normalise(getattr(right, "scope", "") or "")
    if not a or not b:
        return False
    return a != b


class UnionFind:
    """The disjoint set of the symbols, with the cluster level check."""

    def __init__(self) -> None:
        self.parent: dict = {}
        self.rank: dict = {}

    def add(self, item: str) -> None:
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0

    def find(self, item: str) -> str:
        self.add(item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, left: str, right: str) -> str:
        a = self.find(left)
        b = self.find(right)
        if a == b:
            return a
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1
        return a

    def groups(self) -> dict:
        out: dict = {}
        for item in self.parent:
            out.setdefault(self.find(item), []).append(item)
        for members in out.values():
            members.sort()
        return out


@dataclass
class MergeRecord:
    """One accepted merge."""

    canonical_id: str
    members: list
    judgements: list = field(default_factory=list)
    argument_mappings: dict = field(default_factory=dict)
    definition: str = ""
    name: str = ""
    source_refs: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "canonical_id": self.canonical_id,
            "members": list(self.members),
            "judgements": list(self.judgements),
            "argument_mappings": dict(self.argument_mappings),
            "definition": self.definition,
            "name": self.name,
            "source_refs": [r.model_dump(mode="json") for r in self.source_refs],
        }


@dataclass
class Reconciliation:
    """The result of the reconciliation."""

    merges: list = field(default_factory=list)
    pending: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    local_to_canonical: list = field(default_factory=list)
    relations: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    #: the verdicts of the solver: the evidence of every computed relation
    verdicts: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "merges": [m.to_dict() for m in self.merges],
            "pending": [p.model_dump(mode="json") for p in self.pending],
            "rejected": list(self.rejected),
            "local_to_canonical": [m.model_dump(mode="json") for m in self.local_to_canonical],
            "relations": [r.model_dump(mode="json") for r in self.relations],
            "verdicts": [dict(v) for v in self.verdicts],
            "stats": dict(self.stats),
        }


class Reconciler:
    """Merges the symbols that are provably the same and keeps the rest."""

    def __init__(
        self,
        *,
        relation_checker: Optional[Callable] = None,
        store: object = None,
    ) -> None:
        #: relation_checker(left_definition, right_definition) -> verdict
        self.relation_checker = relation_checker
        self.store = store
        #: the explicit definitions of the run: local symbol id -> spec
        self._definitions: dict = {}
        #: the snapshot of the run, used to find a definitional formula
        self._snapshot: object = None
        #: the verdicts of the solver: (local id, local id) -> verdict
        self._verdicts: dict = {}

    # -- public ---------------------------------------------------------

    def reconcile(
        self,
        judgements: Sequence,
        concepts: dict,
        *,
        definitions: Optional[dict] = None,
        snapshot: object = None,
        prefix: str = "K",
    ) -> Reconciliation:
        """Reconcile the judged relations into merges, relations and pending.

        definitions maps a local symbol id to the DefinitionSpec of its
        explicit formal definition.  A pair whose two sides both carry
        one is decided by the relation checker, not by the model.

        snapshot is the canonical snapshot of the run; it is the second
        place where a definitional formula is looked up, when a concept
        does not carry one itself.
        """
        result = Reconciliation()
        self._definitions = dict(definitions or {})
        self._snapshot = snapshot
        self._verdicts = {}
        union = UnionFind()
        for local_id in concepts:
            union.add(local_id)
        equivalences: dict = {}
        for judgement in judgements:
            a = judgement.a
            b = judgement.b
            if a not in concepts or b not in concepts:
                continue
            left = concepts[a]
            right = concepts[b]
            if judgement.relation == "equivalent":
                verdict = self._computed_relation(left, right)
                problem = self._merge_problem(left, right, judgement, verdict)
                if problem:
                    result.rejected.append(
                        {
                            "a": a,
                            "b": b,
                            "relation": judgement.relation,
                            "reason": problem,
                        }
                    )
                    result.pending.append(
                        self._pending(
                            left, right, judgement, "equivalent", problem, verdict
                        )
                    )
                    if verdict is not None and verdict.proven and verdict.kind != EQUIVALENT:
                        result.relations.append(
                            self._relation(left, right, judgement, verdict)
                        )
                    continue
                union.union(a, b)
                equivalences[(a, b)] = judgement
                equivalences[(b, a)] = judgement
                continue
            # everything else is a candidate relation, not a merge
            verdict = self._computed_relation(left, right)
            result.pending.append(
                self._pending(
                    left, right, judgement, judgement.relation, judgement.reason, verdict
                )
            )
            result.relations.append(
                self._relation(left, right, judgement, verdict)
            )
        groups = union.groups()
        # the cluster level conflict check: a cluster that contains a
        # contradiction is not merged at all.  Every symbol of it keeps
        # its own identity and the conflict stays a pending semantic.
        refused: dict = {}
        for root, members in sorted(groups.items()):
            if len(members) < 2:
                continue
            conflict = self._cluster_conflict(members, concepts, judgements)
            if conflict:
                refused[root] = conflict
                result.rejected.append(
                    {"cluster": members, "relation": "equivalent", "reason": conflict}
                )
                for member in members:
                    others = [m for m in members if m != member]
                    for other in others:
                        result.pending.append(
                            PendingSemantic(
                                id="pend:" + member + ":" + other,
                                kind="cluster_conflict",
                                symbol_ids=(member, other),
                                candidate_interpretations=(
                                    {
                                        "interpretation": "separate",
                                        "reason": conflict,
                                    },
                                ),
                                evidence=tuple(
                                    ref
                                    for symbol in (concepts[member], concepts[other])
                                    for ref in symbol.source_refs
                                ),
                                status="pending",
                                note="the cluster contains a conflict; the merge was refused",
                            )
                        )
        # the final clusters: a refused cluster is split, so that every
        # symbol of it keeps its own identity
        clusters: list = []
        for root, members in sorted(groups.items()):
            if root in refused:
                for member in members:
                    clusters.append((member, [member], "unresolved", refused[root]))
            elif len(members) > 1:
                clusters.append((root, members, "merged", ""))
            else:
                clusters.append((root, members, "canonical", ""))
        merged_count = 0
        for root, members, status, reason in clusters:
            canonical_id = prefix + ":" + root
            judgements_of_cluster = []
            mappings: dict = {}
            for member in members:
                for other in members:
                    judgement = equivalences.get((member, other))
                    if judgement is not None and judgement not in judgements_of_cluster:
                        judgements_of_cluster.append(judgement)
                        for source, target in judgement.argument_mapping.items():
                            mappings.setdefault(member, {})[source] = target
            representative = concepts[members[0]]
            name = representative.name
            definition = representative.definition
            for member in members:
                if len(concepts[member].definition) > len(definition):
                    definition = concepts[member].definition
                    name = concepts[member].name
            refs = []
            for member in members:
                refs.extend(concepts[member].source_refs)
            result.merges.append(
                MergeRecord(
                    canonical_id=canonical_id,
                    members=members,
                    judgements=judgements_of_cluster,
                    argument_mappings=mappings,
                    definition=definition,
                    name=name,
                    source_refs=refs,
                )
            )
            if status == "merged":
                merged_count += len(members)
            for member in members:
                if status == "merged":
                    member_status = "merged"
                    member_reason = "an unconditional equivalence was judged and verified"
                elif status == "unresolved":
                    member_status = "unresolved"
                    member_reason = (
                        "the cluster contains a conflict, so the merge was refused: " + reason
                    )
                else:
                    member_status = "canonical"
                    member_reason = (
                        "no unconditional equivalence was established, so the symbol "
                        "keeps its own identity"
                    )
                result.local_to_canonical.append(
                    LocalToCanonical(
                        local_id=member,
                        canonical_id=canonical_id,
                        status=member_status,
                        argument_mapping=_argument_mapping(mappings.get(member)),
                        evidence=tuple(concepts[member].source_refs),
                        reason=member_reason,
                    )
                )
        result.stats = {
            "symbols": len(concepts),
            "clusters": len(groups),
            "canonical_symbols": len(clusters),
            "merged_symbols": merged_count,
            "unresolved_symbols": sum(
                1 for m in result.local_to_canonical if m.status == "unresolved"
            ),
            "pending": len(result.pending),
            "rejected": len(result.rejected),
            "relations": len(result.relations),
            "validated_relations": sum(
                1 for r in result.relations if r.status == "validated"
            ),
            "definitions": len(self._definitions),
            "computed_relations": len(self._verdicts),
        }
        result.verdicts = [
            dict({"lhs": lhs, "rhs": rhs}, **verdict.to_dict())
            for (lhs, rhs), verdict in sorted(self._verdicts.items())
        ]
        return result

    # -- internals ------------------------------------------------------

    def _merge_problem(
        self,
        left: LocalConcept,
        right: LocalConcept,
        judgement,
        verdict: Optional[RelationVerdict] = None,
    ) -> str:
        """The reasons why two symbols must not be merged."""
        if not judgement.evidence_verified:
            return "the evidence quote of the judgement could not be verified"
        if judgement.guard:
            return "the equivalence is conditional on a guard"
        if judgement.direction not in ("symmetric", "na", ""):
            return "the equivalence is directed"
        if not kind_compatible(left.kind.value, right.kind.value):
            return "the concept kinds are not comparable"
        if not self._signature_compatible(
            left.signature, right.signature, judgement.argument_mapping
        ):
            return "the signatures are not compatible"
        if self._scope_conflict(left, right):
            return "the scopes of the two symbols differ"
        if verdict is None:
            verdict = self._computed_relation(left, right)
        if verdict is not None and verdict.kind != EQUIVALENT:
            if verdict.consulted or verdict.proven:
                # the checker was asked and could not prove an
                # equivalence: the pair stays a candidate
                return (
                    "the definitions of the two symbols are not equivalent ("
                    + verdict.kind
                    + ": "
                    + verdict.detail[:160]
                    + ")"
                )
            # the question was never put to the checker, because one of
            # the two symbols has no definitional formula at all
        return ""

    @staticmethod
    def _signature_compatible(
        left: Optional[Signature],
        right: Optional[Signature],
        argument_mapping: Optional[dict] = None,
    ) -> bool:
        return signature_compatible(left, right, argument_mapping)

    @staticmethod
    def _scope_conflict(left: LocalConcept, right: LocalConcept) -> bool:
        return scope_conflict(left, right)

    def _computed_relation(
        self, left: LocalConcept, right: LocalConcept
    ) -> Optional[RelationVerdict]:
        """Ask the solver whether the two definitions really are equivalent.

        The checker is only asked when both symbols carry an explicit
        definition: a relation between two defined symbols is a
        mathematical question and not a matter of opinion.  When the
        checker cannot decide, the answer is an explicit "unknown", never
        a silent "yes".
        """
        if self.relation_checker is None:
            return None
        key = (left.local_id, right.local_id)
        cached = self._verdicts.get(key)
        if cached is not None:
            # the pair was already computed; the solver is not run twice
            return cached
        left_spec = spec_of(left, self._definitions, self._snapshot)
        right_spec = spec_of(right, self._definitions, self._snapshot)
        if left_spec is None or right_spec is None:
            missing = []
            if left_spec is None:
                missing.append(left.local_id)
            if right_spec is None:
                missing.append(right.local_id)
            # The question cannot be put to the checker.  The answer is
            # an explicit unknown with the reason; it is never a silent
            # equivalence.
            verdict = RelationVerdict(
                UNKNOWN,
                detail=(
                    "no definitional formula for "
                    + ", ".join(missing)
                    + "; the relation was not computed"
                ),
                consulted=False,
            )
            self._verdicts[key] = verdict
            return verdict
        try:
            raw = self._call_checker(left_spec, right_spec)
        except Exception as exc:  # noqa: BLE001 - a solver failure is a refusal
            verdict = RelationVerdict(
                UNKNOWN,
                detail="the solver could not decide: " + str(exc)[:160],
            )
        else:
            verdict = self._verdict_of(raw)
        if verdict is None:
            return None
        self._verdicts[key] = verdict
        return verdict

    def _call_checker(self, left_spec, right_spec):
        """Ask the checker about the two definitions.

        A checker with a "check" method receives the two definition
        specs; a plain callable receives the two definitional formulas,
        which is the protocol of the verification backend.
        """
        checker = self.relation_checker
        if hasattr(checker, "check"):
            return checker.check(left_spec, right_spec)
        return checker(left_spec.formula, right_spec.formula)

    @staticmethod
    def _verdict_of(raw) -> Optional[RelationVerdict]:
        """Read the answer of the checker, whatever shape it has."""
        if raw is None:
            return None
        if isinstance(raw, RelationVerdict):
            return raw
        if isinstance(raw, str):
            kind = raw
            if kind not in (
                EQUIVALENT,
                "implies",
                "subclass",
                DISJOINT,
                "related",
                UNKNOWN,
            ):
                kind = UNKNOWN
            return RelationVerdict(
                kind,
                direction=SYMMETRIC if kind == EQUIVALENT else NA,
                detail="",
                proven=kind != UNKNOWN,
            )
        if hasattr(raw, "kind"):
            kind = str(getattr(raw, "kind"))
            if kind not in (
                EQUIVALENT,
                "implies",
                "subclass",
                DISJOINT,
                "related",
                UNKNOWN,
            ):
                kind = UNKNOWN
            return RelationVerdict(
                kind,
                direction=str(getattr(raw, "direction", NA) or NA),
                detail=str(getattr(raw, "detail", "") or ""),
                proven=bool(getattr(raw, "proven", kind != UNKNOWN)),
            )
        if isinstance(raw, (tuple, list)):
            kind = str(raw[0]) if len(raw) > 0 else UNKNOWN
            if len(raw) >= 3:
                direction = str(raw[1])
                detail = str(raw[2])
            else:
                direction = SYMMETRIC if kind == EQUIVALENT else NA
                detail = str(raw[1]) if len(raw) > 1 else ""
            if kind not in (
                EQUIVALENT,
                "implies",
                "subclass",
                DISJOINT,
                "related",
                UNKNOWN,
            ):
                kind = UNKNOWN
            return RelationVerdict(
                kind,
                direction=direction,
                detail=detail,
                proven=kind != UNKNOWN,
            )
        return RelationVerdict(UNKNOWN, detail="the checker returned no verdict")

    def _relation(
        self,
        left: LocalConcept,
        right: LocalConcept,
        judgement,
        verdict: Optional[RelationVerdict],
    ) -> Relation:
        """The relation record of a judged pair.

        A relation is only "validated" when the solver proved it *and*
        the evidence of the judgement was verified.  Everything else
        stays "pending" and never enters the background theory B.
        """
        kind = judgement.relation
        status = "pending"
        lhs = left.local_id
        rhs = right.local_id
        if verdict is not None and verdict.proven and judgement.evidence_verified:
            kind = verdict.kind
            status = "validated"
            if verdict.direction == RHS_TO_LHS:
                lhs, rhs = rhs, lhs
        try:
            relation_kind = RelationKind(kind)
        except ValueError:
            relation_kind = RelationKind.UNKNOWN
        return Relation(
            id="rel:" + lhs + ":" + rhs,
            kind=relation_kind,
            lhs=lhs,
            rhs=rhs,
            guard=None,
            argument_mapping=dict(judgement.argument_mapping) or None,
            evidence=tuple(left.source_refs) + tuple(right.source_refs),
            scope=left.scope,
            status=status,
        )

    def _cluster_conflict(self, members: Sequence, concepts: dict, judgements) -> str:
        """Check the whole cluster, not only the adjacent pairs."""
        by_pair: dict = {}
        for judgement in judgements:
            by_pair[(judgement.a, judgement.b)] = judgement
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                judgement = by_pair.get((a, b)) or by_pair.get((b, a))
                if judgement is None:
                    continue
                if judgement.relation == "disjoint":
                    return (
                        "the cluster contains a disjoint pair ("
                        + a
                        + ", "
                        + b
                        + "); the merge was refused"
                    )
                if judgement.relation == "equivalent":
                    verdict = self._computed_relation(concepts[a], concepts[b])
                    if verdict is not None and verdict.kind == DISJOINT:
                        return (
                            "the definitions of "
                            + a
                            + " and "
                            + b
                            + " are disjoint although the judgement says equivalent"
                        )
        return ""

    def _pending(
        self,
        left: LocalConcept,
        right: LocalConcept,
        judgement,
        relation: str,
        reason: str,
        verdict: Optional[RelationVerdict] = None,
    ) -> PendingSemantic:
        interpretation = {
            "interpretation": relation,
            "kind": _RELATION_KINDS.get(relation, relation),
            "lhs": left.local_id,
            "rhs": right.local_id,
            "direction": judgement.direction,
            "guard": judgement.guard,
            "argument_mapping": dict(judgement.argument_mapping),
            "reason": judgement.reason,
        }
        if verdict is not None:
            interpretation["proved"] = verdict.kind
            interpretation["proved_direction"] = verdict.direction
            interpretation["proved_detail"] = verdict.detail[:300]
            interpretation["solver"] = verdict.to_dict()
        return PendingSemantic(
            id="pend:" + left.local_id + ":" + right.local_id,
            kind=relation,
            symbol_ids=(left.local_id, right.local_id),
            candidate_interpretations=(interpretation,),
            scope=left.scope,
            argument_mapping=ArgumentMapping(
                lhs_params=tuple(judgement.argument_mapping.keys()),
                rhs_params=tuple(judgement.argument_mapping.values()),
            )
            if judgement.argument_mapping
            else None,
            evidence=tuple(left.source_refs) + tuple(right.source_refs),
            status="pending",
            note=reason,
        )


def _argument_mapping(mapping) -> Optional[ArgumentMapping]:
    if not mapping:
        return None
    return ArgumentMapping(
        lhs_params=tuple(mapping.keys()),
        rhs_params=tuple(mapping.values()),
    )
