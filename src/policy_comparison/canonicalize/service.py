"""V2 M2: the canonicalisation service.

Two entry points:

* build(bundles) -- the first snapshot K0.  All the local bundles are
  aggregated first, then the candidates are generated, then the clusters
  are judged, then the safe merges are applied and the whole rule base is
  rewritten into the canonical symbol space.
* extend_readonly(snapshot, bundles) -- the alignment view of the
  independent second formalisation.  It never changes the snapshot: the
  new symbols keep their own identity and the unresolved ones are
  registered as pending semantics.

The aggregation happens *after* all the bundles exist.  Merging a concept
as soon as it is extracted is explicitly forbidden by the contract, because
a concept that is seen only once looks unique.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from ..core.records import (
    CanonicalConcept,
    KnowledgeSnapshot,
    LocalBundle,
    LocalConcept,
    LocalToCanonical,
    PendingSemantic,
)
from ..core.rewrite import rewrite_rules
from ..core.types import ConceptKind, RelationKind, RuleKind
from .candidates import CandidateGenerator
from .judge import RelationJudge
from .reconcile import Reconciler, UnionFind


@dataclass
class Alignment:
    """The read-only alignment view of a second set of bundles."""

    snapshot_hash: str = ""
    mapping: dict = field(default_factory=dict)
    new_symbols: list = field(default_factory=list)
    pending: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "snapshot_hash": self.snapshot_hash,
            "mapping": dict(self.mapping),
            "new_symbols": [c.model_dump(mode="json") for c in self.new_symbols],
            "pending": [p.model_dump(mode="json") for p in self.pending],
            "stats": dict(self.stats),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Alignment":
        """Read an alignment view back from its artefact."""
        return cls(
            snapshot_hash=data.get("snapshot_hash", ""),
            mapping=dict(data.get("mapping", {})),
            new_symbols=[
                LocalConcept.model_validate(item)
                for item in data.get("new_symbols", [])
            ],
            pending=[
                PendingSemantic.model_validate(item)
                for item in data.get("pending", [])
            ],
            stats=dict(data.get("stats", {})),
        )


class Canonicalizer:
    """The M2 entry point."""

    def __init__(
        self,
        *,
        generator: CandidateGenerator,
        judge: RelationJudge,
        reconciler: Reconciler,
        store: Any = None,
    ) -> None:
        self.generator = generator
        self.judge = judge
        self.reconciler = reconciler
        self.store = store

    # -- public ---------------------------------------------------------

    def build(
        self,
        bundles: Sequence[LocalBundle],
        *,
        source_manifest_hash: str = "",
        texts: Optional[dict] = None,
    ) -> KnowledgeSnapshot:
        """Build the first knowledge snapshot K0."""
        started = time.perf_counter()
        texts = texts or {}
        symbols: list = []
        for bundle in bundles:
            for concept in bundle.concepts:
                if concept.role != "A":
                    continue
                symbols.append(concept)
        concepts = {c.local_id: c for c in symbols}
        candidates = self.generator.build(symbols)
        clusters = self._clusters(candidates, concepts)
        judgements = self.judge.judge(clusters, concepts, texts)
        reconciliation = self.reconciler.reconcile(judgements, concepts)
        canonical, mapping, argument_maps = self._canonical_symbols(reconciliation, concepts)
        rules_by_side = self._rewrite_rules(bundles, mapping, argument_maps)
        definitions, facts, relations = self._background(reconciliation, rules_by_side)
        pending = list(reconciliation.pending)
        snapshot = KnowledgeSnapshot(
            revision=0,
            parent_hash="",
            source_manifest_hash=source_manifest_hash,
            canonical_symbols=tuple(canonical),
            local_to_canonical=tuple(reconciliation.local_to_canonical),
            definitions=tuple(definitions),
            relations=tuple(relations),
            b_facts=tuple(facts),
            i_norms=tuple(rules_by_side.get("internal", [])),
            e_norms=tuple(rules_by_side.get("external", [])),
            unresolved=tuple(
                sorted(
                    {
                        str(record.get("reason") or record)
                        for record in reconciliation.rejected
                    }
                )
            ),
            pending_semantics=tuple(pending),
            provenance={
                "symbols": len(symbols),
                "candidate_stats": candidates.stats,
                "clusters": len(clusters),
                "judgements": len(judgements),
                "reconciliation": reconciliation.stats,
                "elapsed_s": round(time.perf_counter() - started, 2),
            },
        )
        if self.store is not None:
            self.store.write_artifact("snapshot", "K0.json", snapshot.model_dump(mode="json"))
        return snapshot

    def extend_readonly(
        self,
        snapshot: KnowledgeSnapshot,
        bundles: Sequence[LocalBundle],
        *,
        texts: Optional[dict] = None,
    ) -> Alignment:
        """The alignment view of a second set of bundles.

        The snapshot is never modified: a new symbol keeps its own
        identity, and an unresolved match stays a pending semantic.
        """
        texts = texts or {}
        by_name: dict = {}
        for concept in snapshot.canonical_symbols:
            for name in (concept.name, *concept.aliases):
                by_name.setdefault(_key(name), concept.id)
        alignment = Alignment(snapshot_hash=snapshot.hash())
        mapping: dict = {}
        new_symbols: list = []
        pending: list = []
        for bundle in bundles:
            for concept in bundle.concepts:
                canonical_id = by_name.get(_key(concept.name))
                if canonical_id is not None:
                    mapping[concept.local_id] = canonical_id
                    continue
                candidates = self._similar_candidates(snapshot, concept)
                if candidates:
                    pending.append(
                        PendingSemantic(
                            id="pend:align:" + concept.local_id,
                            kind="binding",
                            symbol_ids=(concept.local_id,) + tuple(candidates),
                            candidate_interpretations=tuple(
                                {
                                    "interpretation": "bind",
                                    "canonical_id": candidate,
                                }
                                for candidate in candidates
                            ),
                            evidence=tuple(concept.source_refs),
                            status="pending",
                            note="the symbol of the second formalisation could not be bound",
                        )
                    )
                new_symbols.append(concept)
                mapping[concept.local_id] = None
        alignment.mapping = mapping
        alignment.new_symbols = new_symbols
        alignment.pending = pending
        alignment.stats = {
            "bundles": len(bundles),
            "bound": sum(1 for v in mapping.values() if v),
            "unbound": sum(1 for v in mapping.values() if not v),
            "pending": len(pending),
        }
        if self.store is not None:
            self.store.write_artifact(
                "alignment", "alignment.json", alignment.to_dict()
            )
        return alignment

    # -- internals ------------------------------------------------------

    def _clusters(self, candidates, concepts: dict) -> list:
        """Group the candidate pairs into the clusters the judge sees."""
        union = UnionFind()
        for local_id in concepts:
            union.add(local_id)
        edges = []
        for local_id, entries in candidates.candidates.items():
            for entry in entries:
                if not entry.kind_compatible:
                    continue
                edges.append((entry.fused(), local_id, entry.target_local_id))
        edges.sort(key=lambda triple: (-triple[0], triple[1], triple[2]))
        for score, left, right in edges:
            if score <= 0.0:
                continue
            union.union(left, right)
        groups = union.groups()
        size = self.generator.top_k * 8
        out: list = []
        for members in groups.values():
            if len(members) < 2:
                continue
            for start in range(0, len(members), size):
                chunk = members[start : start + size]
                if len(chunk) >= 2:
                    out.append(chunk)
        out.sort()
        return out

    @staticmethod
    def _similar_candidates(snapshot: KnowledgeSnapshot, concept: LocalConcept) -> list:
        """The canonical symbols whose name matches the new symbol."""
        key = _key(concept.name)
        hits = []
        for canonical in snapshot.canonical_symbols:
            names = (canonical.name, *canonical.aliases)
            if any(_key(name) == key for name in names):
                hits.append(canonical.id)
        return sorted(hits)

    def _canonical_symbols(self, reconciliation, concepts: dict) -> tuple:
        canonical: list = []
        mapping: dict = {}
        argument_maps: dict = {}
        for merge in reconciliation.merges:
            representative = concepts[merge.members[0]]
            canonical.append(
                CanonicalConcept(
                    id=merge.canonical_id,
                    name=merge.name,
                    kind=representative.kind,
                    definition=merge.definition,
                    signature=representative.signature,
                    scope=representative.scope,
                    aliases=tuple(representative.aliases),
                    local_ids=tuple(merge.members),
                    source_refs=tuple(merge.source_refs),
                    revision=0,
                )
            )
            for member in merge.members:
                mapping[member] = merge.canonical_id
                member_map = merge.argument_mappings.get(member)
                if member_map:
                    argument_maps[member] = member_map
        for local_id in sorted(concepts):
            mapping.setdefault(local_id, None)
        return canonical, mapping, argument_maps

    def _rewrite_rules(
        self,
        bundles: Sequence[LocalBundle],
        mapping: dict,
        argument_maps: dict,
    ) -> dict:
        """Rewrite every rule into the canonical symbol space."""
        out: dict = {"internal": [], "external": []}
        for bundle in bundles:
            for rule in bundle.rules:
                local_map = {}
                for symbol_id in _symbols_of(rule):
                    local_map[symbol_id] = mapping.get(symbol_id)
                rewritten = rewrite_rules([rule], local_map, argument_maps)[0]
                key = "internal" if rewritten.side.value == "internal" else "external"
                out[key].append(rewritten)
        return out

    def _background(self, reconciliation, rules_by_side: dict) -> tuple:
        """Split the rules into definitions, facts and relations.

        A definition only enters the background theory B when it is
        unconditional and comes from the internal side or from a scope
        that applies to the whole domain.  An external definition is kept
        in the snapshot but never changes the internal constraints.
        """
        definitions: list = []
        facts: list = []
        for side, rules in rules_by_side.items():
            for rule in rules:
                if rule.kind is RuleKind.DEFINITION:
                    symbol = _definition_symbol(rule)
                    if symbol is None:
                        continue
                    definitions.append(
                        {
                            "id": "def:" + rule.rule_id,
                            "symbol_id": symbol,
                            "formula": rule.formula.model_dump(mode="json"),
                            "scope": rule.scope_text,
                            "source_refs": [r.model_dump(mode="json") for r in rule.source_refs],
                            "status": (
                                "validated"
                                if side == "internal" and not rule.scope_text
                                else "proposed"
                            ),
                        }
                    )
                elif rule.kind is RuleKind.FACT:
                    if side != "internal":
                        # an external statement is a requirement, not a fact
                        continue
                    facts.append(
                        {
                            "id": "fact:" + rule.rule_id,
                            "expr": rule.formula.model_dump(mode="json"),
                            "source_refs": [r.model_dump(mode="json") for r in rule.source_refs],
                            "scope": rule.scope_text,
                            "status": "validated",
                        }
                    )
        relations: list = []
        for raw in reconciliation.relations:
            relations.append(
                {
                    "id": "rel:" + raw["lhs"] + ":" + raw["rhs"],
                    "kind": raw["kind"],
                    "lhs": raw["lhs"],
                    "rhs": raw["rhs"],
                    "guard": None,
                    "argument_mapping": raw["argument_mapping"],
                    "evidence": (),
                    "scope": "",
                    "status": "pending",
                }
            )
        return definitions, facts, relations


def _key(name: str) -> str:
    return "".join((name or "").split()).lower()


def _symbols_of(rule) -> set:
    from ..core.rewrite import collect_symbols

    out: set = set()
    for expr in rule.all_exprs():
        collect_symbols(expr, out)
    return out


def _definition_symbol(rule) -> Optional[str]:
    from ..core.rewrite import collect_symbols

    symbols: set = set()
    collect_symbols(rule.formula, symbols)
    if len(symbols) == 1:
        return next(iter(symbols))
    return None
