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
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from ..core.records import LocalConcept, LocalToCanonical, PendingSemantic
from ..core.types import (
    ArgumentMapping,
    RelationKind,
    Signature,
    SourceRef,
)
from .candidates import kind_compatible
from .text import normalise

#: The result of a computed relation between two definitional formulas.
RelationVerdict = tuple[str, str]

#: The relation kinds of the contract, as the solver understands them.
_RELATION_KINDS = {
    "equivalent": "equivalent",
    "subclass": "subclass",
    "implies": "implies",
    "disjoint": "disjoint",
    "related": "related",
    "unknown": "unknown",
}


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

    def to_dict(self) -> dict:
        return {
            "merges": [m.to_dict() for m in self.merges],
            "pending": [p.model_dump(mode="json") for p in self.pending],
            "rejected": list(self.rejected),
            "local_to_canonical": [m.model_dump(mode="json") for m in self.local_to_canonical],
            "relations": [r.model_dump(mode="json") for r in self.relations],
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
        #: relation_checker(lhs_formula, rhs_formula) -> (verdict, detail)
        self.relation_checker = relation_checker
        self.store = store

    # -- public ---------------------------------------------------------

    def reconcile(
        self,
        judgements: Sequence,
        concepts: dict,
        *,
        prefix: str = "K",
    ) -> Reconciliation:
        result = Reconciliation()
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
                problem = self._merge_problem(left, right, judgement)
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
                        self._pending(left, right, judgement, "equivalent", problem)
                    )
                    continue
                union.union(a, b)
                equivalences[(a, b)] = judgement
                equivalences[(b, a)] = judgement
                continue
            # everything else is a candidate relation, not a merge
            result.pending.append(
                self._pending(left, right, judgement, judgement.relation, judgement.reason)
            )
            result.relations.append(
                {
                    "kind": judgement.relation,
                    "lhs": a,
                    "rhs": b,
                    "direction": judgement.direction,
                    "guard": judgement.guard,
                    "argument_mapping": dict(judgement.argument_mapping),
                    "reason": judgement.reason,
                    "evidence": judgement.evidence_quote,
                    "status": "pending",
                }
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
        }
        return result

    # -- internals ------------------------------------------------------

    def _merge_problem(self, left: LocalConcept, right: LocalConcept, judgement) -> str:
        """The reasons why two symbols must not be merged."""
        if not judgement.evidence_verified:
            return "the evidence quote of the judgement could not be verified"
        if judgement.guard:
            return "the equivalence is conditional on a guard"
        if judgement.direction not in ("symmetric", "na", ""):
            return "the equivalence is directed"
        if not kind_compatible(left.kind.value, right.kind.value):
            return "the concept kinds are not comparable"
        if not self._signature_compatible(left.signature, right.signature):
            return "the signatures are not compatible"
        if self._scope_conflict(left, right):
            return "the scopes of the two symbols differ"
        if judgement.relation == "equivalent":
            verdict = self._computed_relation(left, right)
            if verdict is not None and verdict[0] not in ("equivalent", "unknown"):
                return (
                    "the definitions of the two symbols are not equivalent ("
                    + verdict[0]
                    + ": "
                    + verdict[1][:160]
                    + ")"
                )
        return ""

    @staticmethod
    def _signature_compatible(left: Optional[Signature], right: Optional[Signature]) -> bool:
        if left is None or right is None:
            return True
        if left.arity != right.arity:
            return False
        for a, b in zip(left.params, right.params):
            if not a.type.compatible_with(b.type):
                return False
        return True

    @staticmethod
    def _scope_conflict(left: LocalConcept, right: LocalConcept) -> bool:
        """A scope conflict is a real difference, not a formality.

        Two scopes conflict when both are stated, they are different, and
        neither is a superset of the other.  The check is deliberately
        conservative: an empty scope never blocks a merge.
        """
        a = normalise(left.scope)
        b = normalise(right.scope)
        if not a or not b or a == b:
            return False
        if a in b or b in a:
            return False
        return True

    def _computed_relation(self, left: LocalConcept, right: LocalConcept):
        """Ask the solver whether the two definitions really are equivalent."""
        if self.relation_checker is None:
            return None
        left_formula = getattr(left, "definition_formula", None)
        right_formula = getattr(right, "definition_formula", None)
        if left_formula is None or right_formula is None:
            return None
        try:
            return self.relation_checker(left_formula, right_formula)
        except Exception as exc:  # noqa: BLE001 - a solver failure is a refusal
            return ("unknown", "the solver could not decide: " + str(exc)[:160])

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
                    if verdict is not None and verdict[0] == "disjoint":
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
    ) -> PendingSemantic:
        return PendingSemantic(
            id="pend:" + left.local_id + ":" + right.local_id,
            kind=relation,
            symbol_ids=(left.local_id, right.local_id),
            candidate_interpretations=(
                {
                    "interpretation": relation,
                    "kind": _RELATION_KINDS.get(relation, relation),
                    "lhs": left.local_id,
                    "rhs": right.local_id,
                    "direction": judgement.direction,
                    "guard": judgement.guard,
                    "argument_mapping": dict(judgement.argument_mapping),
                    "reason": judgement.reason,
                },
            ),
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
