"""Incremental invalidation and recomputation (Issue #4 / M3-04).

When items, concepts, relations, facts or exceptions change, only the rules
that depend on the change have to be recomputed. The dependency direction is
the reverse of the closure: a changed symbol invalidates every rule that uses
it, and every rule reachable from there.

The invariant that matters: for one snapshot, the incremental result and the
full recomputation must agree.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from policy_comparison.schemas import (
    Fact,
    Norm,
    Relation,
    RegistrySnapshot,
)

from .index import DependencyIndex


@dataclass
class ChangeSet:
    """What changed between two snapshots."""

    added_rules: tuple[str, ...] = ()
    removed_rules: tuple[str, ...] = ()
    changed_rules: tuple[str, ...] = ()
    added_items: tuple[str, ...] = ()
    removed_items: tuple[str, ...] = ()
    changed_items: tuple[str, ...] = ()
    merged_concepts: tuple[str, ...] = ()
    split_concepts: tuple[str, ...] = ()
    added_relations: tuple[str, ...] = ()
    removed_relations: tuple[str, ...] = ()
    changed_relations: tuple[str, ...] = ()
    changed_facts: tuple[str, ...] = ()
    removed_facts: tuple[str, ...] = ()
    added_facts: tuple[str, ...] = ()

    def is_empty(self) -> bool:
        return not any(
            (
                self.added_rules,
                self.removed_rules,
                self.changed_rules,
                self.added_items,
                self.removed_items,
                self.changed_items,
                self.merged_concepts,
                self.split_concepts,
                self.added_relations,
                self.removed_relations,
                self.changed_relations,
                self.changed_facts,
                self.removed_facts,
                self.added_facts,
            )
        )

    def to_dict(self) -> dict:
        return {
            "added_rules": list(self.added_rules),
            "removed_rules": list(self.removed_rules),
            "changed_rules": list(self.changed_rules),
            "added_items": list(self.added_items),
            "removed_items": list(self.removed_items),
            "changed_items": list(self.changed_items),
            "merged_concepts": list(self.merged_concepts),
            "split_concepts": list(self.split_concepts),
            "added_relations": list(self.added_relations),
            "removed_relations": list(self.removed_relations),
            "changed_relations": list(self.changed_relations),
            "changed_facts": list(self.changed_facts),
            "removed_facts": list(self.removed_facts),
            "added_facts": list(self.added_facts),
        }


@dataclass
class InvalidationResult:
    """Which rules and targets have to be recomputed."""

    impacted_rules: tuple[str, ...] = ()
    impacted_targets: tuple[str, ...] = ()
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    timing_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "impacted_rules": list(self.impacted_rules),
            "impacted_targets": list(self.impacted_targets),
            "reasons": {k: list(v) for k, v in self.reasons.items()},
            "timing_ms": round(self.timing_ms, 3),
        }


def compute_impact(
    index: DependencyIndex,
    changes: ChangeSet,
    *,
    targets: Sequence[str] = (),
) -> InvalidationResult:
    """Compute the rules and targets invalidated by a change set.

    The reverse dependency closure is taken over the *old* index: a changed
    symbol invalidates every rule that uses it, and the rules that depend on
    those rules.
    """
    started = time.perf_counter()
    reasons: dict[str, set[str]] = {}
    seed_rules: set[str] = set()

    def mark(rule_id: str, reason: str) -> None:
        reasons.setdefault(rule_id, set()).add(reason)

    for rule_id in changes.changed_rules:
        seed_rules.add(rule_id)
        mark(rule_id, "rule changed")
    for rule_id in changes.removed_rules:
        seed_rules.add(rule_id)
        mark(rule_id, "rule removed")
    for rule_id in changes.added_rules:
        seed_rules.add(rule_id)
        mark(rule_id, "rule added")

    # item level changes
    for item_id in changes.changed_items:
        for rule_id in index.item_to_rules.get(item_id, ()):  # pragma: no cover
            seed_rules.add(rule_id)
            mark(rule_id, f"item {item_id} changed")
    for item_id in changes.removed_items:
        for rule_id in index.item_to_rules.get(item_id, ()):  # pragma: no cover
            seed_rules.add(rule_id)
            mark(rule_id, f"item {item_id} removed")
    for item_id in changes.added_items:
        for rule_id in index.item_to_rules.get(item_id, ()):  # pragma: no cover
            seed_rules.add(rule_id)
            mark(rule_id, f"item {item_id} added")

    # concept merges and splits change the symbol identity
    for concept_id in changes.merged_concepts:
        for rule_id in index.rules_for_symbol(concept_id):
            seed_rules.add(rule_id)
            mark(rule_id, f"concept {concept_id} merged")
    for concept_id in changes.split_concepts:
        for rule_id in index.rules_for_symbol(concept_id):
            seed_rules.add(rule_id)
            mark(rule_id, f"concept {concept_id} split")

    # relation changes affect every rule that uses either endpoint
    for relation_id in (
        changes.added_relations
        + changes.removed_relations
        + changes.changed_relations
    ):
        relation = index.relation_by_id.get(relation_id)
        if relation is None:
            continue
        for symbol in (relation.lhs, relation.rhs):
            for rule_id in index.rules_for_symbol(symbol):
                seed_rules.add(rule_id)
                mark(rule_id, f"relation {relation_id} changed")

    # fact changes affect the rules that share their symbols
    for fact_id in changes.changed_facts + changes.removed_facts + changes.added_facts:
        for symbol in index.fact_symbols.get(fact_id, set()):
            for rule_id in index.rules_for_symbol(symbol):
                seed_rules.add(rule_id)
                mark(rule_id, f"fact {fact_id} changed")

    # reverse dependency closure over the seeded rules
    frontier = set(seed_rules)
    seen = set(frontier)
    while frontier:
        current = frontier.pop()
        neighbours: set[str] = set()
        # rules sharing a symbol
        for symbol in index.symbols_of(current):
            neighbours |= index.rules_for_symbol(symbol)
        # rules related by exception, priority, reference or carrier
        neighbours |= index.covered_by_exception.get(current, set())
        neighbours |= index.exception_covers.get(current, set())
        neighbours |= index.priority_links.get(current, set())
        neighbours |= index.rule_references.get(current, set())
        neighbours |= index.referenced_by.get(current, set())
        for concept in index.rules[current].carrier_concepts if current in index.rules else ():
            neighbours |= index.carrier_rules.get(concept, set())
        for other in neighbours:
            if other not in seen:
                seen.add(other)
                frontier.add(other)
                mark(other, f"depends on {current}")

    # a target is impacted when its own rule changed or when a rule in its
    # dependency closure changed
    impacted_targets: set[str] = set()
    for target_id in targets:
        if target_id in seen:
            impacted_targets.add(target_id)
            continue
        # the target depends on the impacted rules through shared symbols
        target_symbols = index.symbols_of(target_id)
        for rule_id in seen:
            if index.symbols_of(rule_id) & target_symbols:
                impacted_targets.add(target_id)
                break

    return InvalidationResult(
        impacted_rules=tuple(sorted(seen)),
        impacted_targets=tuple(sorted(impacted_targets)),
        reasons={k: tuple(sorted(v)) for k, v in reasons.items()},
        timing_ms=(time.perf_counter() - started) * 1000.0,
    )


def diff_snapshots(
    before: RegistrySnapshot,
    after: RegistrySnapshot,
    before_norms: Sequence[Norm],
    after_norms: Sequence[Norm],
) -> ChangeSet:
    """Derive a change set by comparing two snapshots and their rule sets."""
    before_rules = {n.rule_id: n for n in before_norms}
    after_rules = {n.rule_id: n for n in after_norms}
    added = tuple(sorted(set(after_rules) - set(before_rules)))
    removed = tuple(sorted(set(before_rules) - set(after_rules)))
    changed = tuple(
        sorted(
            rule_id
            for rule_id in set(before_rules) & set(after_rules)
            if before_rules[rule_id] != after_rules[rule_id]
        )
    )

    before_concepts = {c.id for c in before.concepts}
    after_concepts = {c.id for c in after.concepts}
    before_relations = {r.id: r for r in before.relations}
    after_relations = {r.id: r for r in after.relations}
    before_facts = {f.id: f for f in before.facts}
    after_facts = {f.id: f for f in after.facts}

    return ChangeSet(
        added_rules=added,
        removed_rules=removed,
        changed_rules=changed,
        added_items=tuple(sorted(set(after.concepts) - set(before.concepts))),
        removed_items=tuple(sorted(set(before.concepts) - set(after.concepts))),
        merged_concepts=tuple(sorted(set(before_concepts) & set(after_concepts))),
        added_relations=tuple(sorted(set(after_relations) - set(before_relations))),
        removed_relations=tuple(sorted(set(before_relations) - set(after_relations))),
        changed_relations=tuple(
            sorted(
                rid
                for rid in set(before_relations) & set(after_relations)
                if before_relations[rid] != after_relations[rid]
            )
        ),
        added_facts=tuple(sorted(set(after_facts) - set(before_facts))),
        removed_facts=tuple(sorted(set(before_facts) - set(after_facts))),
        changed_facts=tuple(
            sorted(
                fid
                for fid in set(before_facts) & set(after_facts)
                if before_facts[fid] != after_facts[fid]
            )
        ),
    )
