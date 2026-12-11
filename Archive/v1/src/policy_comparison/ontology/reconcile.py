"""reconcile: cluster level repair of the concept registry (Issue #2 / M1).

Doc/01: union-find runs over *validated* equivalent edges only; before two
clusters are merged the merge is refused when the clusters contain a disjoint
edge, a signature conflict or a polysemy (same surface, different meaning).
Subclass cycles, implication cycles, mutual-exclusion contradictions, orphans
and duplicate aliases are checked *separately* and reported separately.

The result is reproducible and independent of the input order: edges are
processed in a canonical order and the surviving representative is chosen by
a quality key, never by arrival order.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence

from ..schemas import (
    Concept,
    InterpretationStatus,
    Mention,
    Relation,
    RelationType,
    RegistrySnapshot,
)
from .classify import (
    scope_conflict,
    signature_conflict,
)
from .text import normalise
from .types import (
    GlobalIssue,
    MergeRecord,
    RelationProposal,
    RegistryDelta,
)


class UnionFind:
    """Union-find with an explicit member list per cluster."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}
        self._members: dict[str, set[str]] = {}

    def add(self, item: str) -> None:
        if item not in self._parent:
            self._parent[item] = item
            self._members[item] = {item}

    def find(self, item: str) -> str:
        self.add(item)
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:
            self._parent[item], item = root, self._parent[item]
        return root

    def members(self, item: str) -> set[str]:
        return set(self._members[self.find(item)])

    def union(self, a: str, b: str) -> tuple[str, str]:
        """Merge two clusters; returns the two roots that were merged."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra, rb
        keep, drop = (ra, rb) if ra <= rb else (rb, ra)
        self._parent[drop] = keep
        self._members[keep] |= self._members.pop(drop)
        return keep, drop

    def clusters(self) -> list[set[str]]:
        out: dict[str, set[str]] = {}
        for item in sorted(self._parent):
            root = self.find(item)
            out.setdefault(root, set()).update(self._members[root])
        return [out[k] for k in sorted(out)]


@dataclass
class _ConceptInfo:
    """Quality information used to pick the surviving representative."""

    evidence: int = 0
    definition_len: int = 0
    mentions: int = 0

    @property
    def key(self) -> tuple:
        # more evidence first, then a longer definition, then more mentions;
        # the id breaks the tie so the choice is order independent
        return (-self.evidence, -self.definition_len, -self.mentions)


def _quality_map(snapshot: RegistrySnapshot) -> dict[str, _ConceptInfo]:
    mention_count: dict[str, int] = defaultdict(int)
    for mention in snapshot.mentions:
        if mention.concept_id:
            mention_count[mention.concept_id] += 1
    out: dict[str, _ConceptInfo] = {}
    for concept in snapshot.concepts:
        out[concept.id] = _ConceptInfo(
            evidence=len(concept.evidence),
            definition_len=len(concept.definition),
            mentions=mention_count.get(concept.id, 0),
        )
    return out


def _polysemy(a: Concept, b: Concept) -> Optional[str]:
    """Same surface, different meaning."""
    if normalise(a.canonical_name) != normalise(b.canonical_name):
        return None
    if a.definition and b.definition and normalise(a.definition) != normalise(b.definition):
        return (
            "same surface "
            + a.canonical_name
            + " with different definitions (polysemy)"
        )
    return None


def _clusters_conflict(
    left: Sequence[str],
    right: Sequence[str],
    concepts: dict[str, Concept],
    disjoint_pairs: set[tuple[str, str]],
) -> Optional[str]:
    """Return a reason when two clusters must not be merged."""
    for x in left:
        for y in right:
            pair = (x, y) if x <= y else (y, x)
            if pair in disjoint_pairs:
                return "disjoint edge between " + x + " and " + y
            cx, cy = concepts.get(x), concepts.get(y)
            if cx is None or cy is None:
                continue
            if cx.kind is not cy.kind:
                return f"kind conflict between {x} and {y}"
            reason = signature_conflict(cx, cy)
            if reason:
                return "signature conflict between " + x + " and " + y + ": " + reason
            reason = scope_conflict(cx, cy)
            if reason:
                return "scope conflict between " + x + " and " + y + ": " + reason
            reason = _polysemy(cx, cy)
            if reason:
                return reason
    return None


def _detect_subclass_cycles(
    relations: Iterable[Relation],
) -> list[tuple[str, ...]]:
    """Every cycle of the subclass graph, reported separately."""
    graph: dict[str, set[str]] = defaultdict(set)
    for rel in relations:
        if rel.type is RelationType.SUBCLASS:
            graph[rel.lhs].add(rel.rhs)
    cycles: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    colour: dict[str, int] = {}

    def visit(node: str, stack: list[str]) -> None:
        colour[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            state = colour.get(nxt, 0)
            if state == 0:
                visit(nxt, stack)
            elif state == 1:
                if nxt in stack:
                    cycle = stack[stack.index(nxt) :]
                    key = tuple(sorted(cycle))
                    if key not in seen:
                        seen.add(key)
                        cycles.append(tuple(cycle))
        stack.pop()
        colour[node] = 2

    for node in sorted(graph):
        if colour.get(node, 0) == 0:
            visit(node, [])
    return cycles


def _detect_implication_cycles(
    relations: Iterable[Relation],
) -> list[tuple[str, ...]]:
    """Every cycle of the implication graph, reported separately."""
    graph: dict[str, set[str]] = defaultdict(set)
    for rel in relations:
        if rel.type is RelationType.IMPLIES:
            graph[rel.lhs].add(rel.rhs)
    cycles: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    colour: dict[str, int] = {}

    def visit(node: str, stack: list[str]) -> None:
        colour[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            state = colour.get(nxt, 0)
            if state == 0:
                visit(nxt, stack)
            elif state == 1:
                if nxt in stack:
                    cycle = stack[stack.index(nxt) :]
                    key = tuple(sorted(cycle))
                    if key not in seen:
                        seen.add(key)
                        cycles.append(tuple(cycle))
        stack.pop()
        colour[node] = 2

    for node in sorted(graph):
        if colour.get(node, 0) == 0:
            visit(node, [])
    return cycles


def _detect_exclusion_contradictions(
    relations: Iterable[Relation],
    equivalent_groups: dict[str, str],
) -> list[tuple[str, str]]:
    """Pairs that are both equivalent and disjoint."""
    out: list[tuple[str, str]] = []
    for rel in relations:
        if rel.type is not RelationType.DISJOINT:
            continue
        a = equivalent_groups.get(rel.lhs, rel.lhs)
        b = equivalent_groups.get(rel.rhs, rel.rhs)
        if a == b:
            out.append((rel.lhs, rel.rhs))
    return sorted(set(out))


def _detect_duplicate_aliases(
    concepts: Iterable[Concept],
) -> list[tuple[str, ...]]:
    """Aliases that point at more than one concept."""
    owners: dict[str, set[str]] = defaultdict(set)
    for concept in concepts:
        for alias in concept.aliases:
            owners[normalise(alias)].add(concept.id)
        owners[normalise(concept.canonical_name)].add(concept.id)
    out: list[tuple[str, ...]] = []
    for alias, ids in sorted(owners.items()):
        if len(ids) > 1:
            out.append(tuple(sorted(ids)))
    return out


def _detect_orphans(
    snapshot: RegistrySnapshot, concepts: Iterable[Concept]
) -> list[str]:
    """Concepts that no mention and no relation refers to."""
    mentioned = {m.concept_id for m in snapshot.mentions if m.concept_id}
    linked: set[str] = set()
    for rel in snapshot.relations:
        linked.add(rel.lhs)
        linked.add(rel.rhs)
    out = []
    for concept in concepts:
        if concept.id in mentioned or concept.id in linked:
            continue
        out.append(concept.id)
    return sorted(out)


def reconcile(
    proposals: Sequence[RelationProposal],
    snapshot: RegistrySnapshot,
    *,
    new_concepts: Sequence[Concept] = (),
    new_mentions: Sequence[Mention] = (),
    revision: Optional[int] = None,
    validate: bool = True,
    merge: bool = True,
    pre_clusters: Optional[Mapping[str, str]] = None,
) -> RegistryDelta:
    """Merge validated equivalent edges and repair the graph globally.

    *proposals* are the judged relations.  Only proposals whose status is
    VALIDATED and whose type is EQUIVALENT take part in the union-find; every
    other proposal is kept as a pending relation and never becomes an axiom.

    *merge* switches the global repair off.  With ``merge=False`` the
    equivalent edges are *not* unioned: the caller has already applied them
    one by one (the pairwise arm C), and the result then depends on the order
    in which the edges were seen.  With ``merge=True`` the union-find runs
    with the cluster conflict checks and the result does not depend on the
    order.

    *pre_clusters* carries the clusters that the caller already established
    (the pairwise merges); they are applied to the relation endpoints and to
    the mentions.
    """
    concepts: dict[str, Concept] = {c.id: c for c in snapshot.concepts}
    for concept in new_concepts:
        concepts[concept.id] = concept
    quality = _quality_map(snapshot)
    for concept in new_concepts:
        info = quality.setdefault(concept.id, _ConceptInfo())
        info.evidence = max(info.evidence, len(concept.evidence))
        info.definition_len = max(info.definition_len, len(concept.definition))

    issues: list[GlobalIssue] = []
    pending: list[RelationProposal] = []
    equivalent_edges: list[RelationProposal] = []

    admissible = {
        p.id for p in proposals
        if p.status is InterpretationStatus.VALIDATED
        and p.lhs in concepts and p.rhs in concepts
        and any(ev.item_id and ev.span for ev in p.evidence)
    }
    for proposal in proposals:
        if (
            proposal.type is RelationType.EQUIVALENT
            and merge
            and proposal.id in admissible
            and proposal.guard is None
        ):
            equivalent_edges.append(proposal)
        else:
            pending.append(proposal)

    # disjoint pairs block a merge
    disjoint_pairs: set[tuple[str, str]] = set()
    for relation in snapshot.validated_relations():
        if relation.type is RelationType.DISJOINT:
            disjoint_pairs.add(tuple(sorted((relation.lhs, relation.rhs))))
    for proposal in proposals:
        if proposal.type is RelationType.DISJOINT and proposal.id in admissible:
            a, b = proposal.lhs, proposal.rhs
            disjoint_pairs.add((a, b) if a <= b else (b, a))

    uf = UnionFind()
    for concept_id in concepts:
        uf.add(concept_id)

    # deterministic edge order
    edges = sorted(
        equivalent_edges,
        key=lambda p: (min(p.lhs, p.rhs), max(p.lhs, p.rhs), p.id),
    )

    merges: list[MergeRecord] = []
    blocked: list[RelationProposal] = []
    for edge in edges:
        left = sorted(uf.members(edge.lhs))
        right = sorted(uf.members(edge.rhs))
        if uf.find(edge.lhs) == uf.find(edge.rhs):
            continue
        reason = _clusters_conflict(left, right, concepts, disjoint_pairs)
        if reason:
            blocked.append(edge)
            issues.append(
                GlobalIssue(
                    kind="merge_blocked",
                    detail=reason + " (edge " + edge.id + ")",
                    ids=tuple(sorted(set(left + right))),
                )
            )
            continue
        keep, drop = uf.union(edge.lhs, edge.rhs)
        # choose the surviving representative by quality, never by arrival order
        keep_members = sorted(uf.members(keep))
        best = min(
            keep_members,
            key=lambda cid: (quality.get(cid, _ConceptInfo()).key, cid),
        )
        merges.append(
            MergeRecord(
                kept_id=best,
                merged_ids=tuple(sorted(set(keep_members) - {best})),
                members=tuple(keep_members),
                reason=edge.grounds or "validated equivalent edge",
            )
        )
    pending.extend(blocked)
    blocked_ids = {edge.id for edge in blocked}

    # representative per final cluster
    cluster_of: dict[str, str] = {}
    representatives: dict[str, str] = {}
    for cluster in uf.clusters():
        best = min(cluster, key=lambda cid: (quality.get(cid, _ConceptInfo()).key, cid))
        representatives[best] = best
        for member in sorted(cluster):
            cluster_of[member] = best
    if pre_clusters:
        # The caller already merged some concepts (the pairwise arm C).  Those
        # clusters are authoritative: they are applied to the relation
        # endpoints and to the mentions and are not re-decided here.
        def _resolve_pre(value: str) -> str:
            seen: set[str] = set()
            while value in pre_clusters and value not in seen:
                seen.add(value)
                value = pre_clusters[value]
            return value

        cluster_of = {cid: _resolve_pre(rep) for cid, rep in cluster_of.items()}

    # ---- build the new concept records --------------------------------
    kept_concepts: dict[str, Concept] = {}
    deprecated: list[str] = []
    redirects: list[tuple[str, str]] = []
    updated: list[Concept] = []
    aliases_by_cluster: dict[str, set[str]] = defaultdict(set)
    evidence_by_cluster: dict[str, list] = defaultdict(list)
    for concept in concepts.values():
        rep = cluster_of.get(concept.id, concept.id)
        aliases_by_cluster[rep].add(concept.canonical_name)
        aliases_by_cluster[rep].update(concept.aliases)
        evidence_by_cluster[rep].extend(concept.evidence)

    for concept_id, concept in concepts.items():
        rep = cluster_of.get(concept.id, concept.id)
        if rep != concept.id:
            deprecated.append(concept.id)
            redirects.append((concept.id, rep))
            updated.append(
                concept.model_copy(
                    update={
                        "status": InterpretationStatus.DEPRECATED,
                        "replaced_by": rep,
                        "revision": concept.revision + 1,
                    }
                )
            )
            continue
        aliases = tuple(sorted(aliases_by_cluster[rep] - {concept.canonical_name}))
        evidence = _dedupe_evidence(evidence_by_cluster[rep])
        if aliases != concept.aliases or len(evidence) != len(concept.evidence):
            updated.append(
                concept.model_copy(
                    update={
                        "aliases": aliases,
                        "evidence": evidence,
                        "revision": concept.revision + 1,
                    }
                )
            )
        else:
            updated.append(concept)

    # ---- relations -----------------------------------------------------
    relation_records: list[Relation] = []
    invalidated: list[str] = []
    for proposal in proposals:
        if proposal.type is RelationType.UNKNOWN:
            # an undecided pair stays in the pending queue and never enters
            # the registry as a relation
            continue
        if proposal.type is RelationType.RELATED:
            status = InterpretationStatus.CANDIDATE
        elif proposal.id in admissible and proposal.id not in blocked_ids:
            status = InterpretationStatus.VALIDATED
        else:
            status = InterpretationStatus.CANDIDATE
        if proposal.type is RelationType.EQUIVALENT:
            # The merge is recorded by the redirect; the edge itself keeps the
            # original ids so that the decision stays auditable and so that a
            # merged pair never turns into a self relation.
            lhs, rhs = proposal.lhs, proposal.rhs
        else:
            lhs = cluster_of.get(proposal.lhs, proposal.lhs)
            rhs = cluster_of.get(proposal.rhs, proposal.rhs)
        if lhs == rhs and proposal.type in (
            RelationType.SUBCLASS,
            RelationType.DISJOINT,
        ):
            invalidated.append(proposal.id)
            issues.append(
                GlobalIssue(
                    kind="self_relation_after_merge",
                    detail=(
                        "relation "
                        + proposal.id
                        + " became a self relation after the merge and was dropped"
                    ),
                    ids=(proposal.id,),
                )
            )
            continue
        relation_records.append(
            Relation(
                id=proposal.id,
                type=proposal.type,
                lhs=lhs,
                rhs=rhs,
                argument_mapping=proposal.argument_mapping,
                guard=proposal.guard,
                evidence=proposal.evidence,
                status=status,
                revision=0,
            )
        )

    # ---- global checks -------------------------------------------------
    for cycle in _detect_subclass_cycles(relation_records):
        issues.append(
            GlobalIssue(
                kind="subclass_cycle",
                detail="subclass cycle: " + " -> ".join(cycle),
                ids=tuple(sorted(cycle)),
            )
        )
    for cycle in _detect_implication_cycles(relation_records):
        issues.append(
            GlobalIssue(
                kind="implication_cycle",
                detail="implication cycle: " + " -> ".join(cycle),
                ids=tuple(sorted(cycle)),
            )
        )
    for lhs, rhs in _detect_exclusion_contradictions(relation_records, cluster_of):
        issues.append(
            GlobalIssue(
                kind="exclusion_contradiction",
                detail=(
                    "concepts "
                    + lhs
                    + " and "
                    + rhs
                    + " are both equivalent and disjoint"
                ),
                ids=(lhs, rhs),
            )
        )
    for alias_ids in _detect_duplicate_aliases(updated):
        issues.append(
            GlobalIssue(
                kind="duplicate_alias",
                detail="the same alias points at several concepts: "
                + ", ".join(alias_ids),
                ids=alias_ids,
            )
        )
    orphans = _detect_orphans(snapshot, updated)
    for concept_id in orphans:
        issues.append(
            GlobalIssue(
                kind="orphan",
                detail="concept " + concept_id + " has no mention and no relation",
                ids=(concept_id,),
            )
        )

    # ---- mentions ------------------------------------------------------
    mention_records: list[Mention] = []
    rebound_mentions: list[Mention] = []
    for mention in list(snapshot.mentions) + list(new_mentions):
        if mention.concept_id and mention.concept_id in cluster_of:
            rep = cluster_of[mention.concept_id]
            if rep != mention.concept_id:
                mention = mention.model_copy(
                    update={"concept_id": rep}
                )
                rebound_mentions.append(mention)
        mention_records.append(mention)

    merged_records = tuple(
        MergeRecord(
            kept_id=record.kept_id,
            merged_ids=record.merged_ids,
            members=record.members,
            reason=record.reason,
        )
        for record in merges
    )
    # keep only the merges that actually removed a concept
    merged_records = tuple(
        record for record in merged_records if record.merged_ids
    )

    log = (
        "validated equivalent edges: "
        + str(len(edges))
        + ", merges performed: "
        + str(len(merged_records))
        + ", merges blocked: "
        + str(len(blocked))
    )

    return RegistryDelta(
        revision=revision if revision is not None else snapshot.revision + 1,
        updated_concepts=tuple(c for c in updated if c != concepts[c.id]),
        merged=merged_records,
        deprecated=tuple(sorted(set(deprecated))),
        redirects=tuple(sorted(set(redirects))),
        new_mentions=tuple(new_mentions),
        rebound_mentions=tuple(rebound_mentions),
        invalidated_relations=tuple(sorted(set(invalidated))),
        new_relations=tuple(relation_records),
        pending=tuple(pending),
        impacted_ids=tuple(sorted(set(cluster_of.keys()))),
        issues=tuple(issues),
        log=(log,),
    )


def _dedupe_evidence(evidence: Iterable) -> tuple:
    """Remove duplicated evidence refs while keeping the order."""
    seen: set[tuple] = set()
    out = []
    for ref in evidence:
        key = (
            ref.item_id,
            ref.span.start if ref.span else None,
            ref.span.end if ref.span else None,
            ref.context,
            ref.note,
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(ref)
    return tuple(out)
