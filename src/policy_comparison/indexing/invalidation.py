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
from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

from policy_comparison.schemas import (
    Norm,
    RegistrySnapshot,
)

from .index import DependencyIndex
from .slice import get_slice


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
    changed_concepts: tuple[str, ...] = ()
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
                self.changed_concepts,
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
            "changed_concepts": list(self.changed_concepts),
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

    The reverse dependency closure is taken over the supplied index: a changed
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

    for concept_id in changes.changed_concepts:
        for rule_id in index.rules_for_symbol(concept_id):
            seed_rules.add(rule_id)
            mark(rule_id, f"concept {concept_id} changed")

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
    frontier = deque(sorted(seed_rules))
    seen = set(seed_rules)
    while frontier:
        current = frontier.popleft()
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
        for other in sorted(neighbours):
            if other not in seen:
                seen.add(other)
                frontier.append(other)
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


def _fact_changes(
    before: DependencyIndex,
    after: DependencyIndex,
    changes: ChangeSet,
) -> set[str]:
    """事实变化的并集: 变更集里声明的 + 两个索引自身事实集合的差异。

    事实既可以放进快照, 也可以作为参数单独传给 DependencyIndex.build。
    只看变更集的话, 事实不进快照时事实变化就完全不可见 —— 那正是失效漏报,
    所以这里同时比较两个索引各自持有的事实。
    """
    out = set(changes.added_facts) | set(changes.changed_facts) | set(changes.removed_facts)
    before_facts = dict(before.facts)
    after_facts = dict(after.facts)
    for fact_id, fact in after_facts.items():
        if fact_id not in before_facts or before_facts[fact_id] != fact:
            out.add(fact_id)
    for fact_id in before_facts:
        if fact_id not in after_facts:
            out.add(fact_id)
    return out


def compute_update_impact(
    before: DependencyIndex,
    after: DependencyIndex,
    changes: ChangeSet,
    targets: Sequence[Norm],
    *,
    previous_targets: Sequence[Norm] = (),
) -> InvalidationResult:
    """Invalidate dependencies reached through either version of the graph."""
    started = time.perf_counter()
    old_impact = compute_impact(before, changes)
    new_impact = compute_impact(after, changes)
    impacted_rules = set(old_impact.impacted_rules) | set(new_impact.impacted_rules)
    reasons: dict[str, set[str]] = {}
    for impact in (old_impact, new_impact):
        for rule_id, causes in impact.reasons.items():
            reasons.setdefault(rule_id, set()).update(causes)

    previous = {target.rule_id: target for target in previous_targets}
    fact_changes = _fact_changes(before, after, changes)
    # 事实变了, 依赖这些事实符号的规则结论也可能变, 必须一并失效
    for fact_id in fact_changes:
        symbols = set(before.fact_symbols.get(fact_id, set())) | set(
            after.fact_symbols.get(fact_id, set())
        )
        for symbol in symbols:
            for rule_id in set(before.rules_for_symbol(symbol)) | set(
                after.rules_for_symbol(symbol)
            ):
                impacted_rules.add(rule_id)
                reasons.setdefault(rule_id, set()).add(f"fact {fact_id} changed")
    impacted_targets = []
    for target in targets:
        old_slice = get_slice(previous.get(target.rule_id, target), before)
        new_slice = get_slice(target, after)
        impacted = {target.rule_id, *old_slice.rule_ids, *new_slice.rule_ids} & impacted_rules
        changed_facts = fact_changes & (set(old_slice.fact_ids) | set(new_slice.fact_ids))
        if impacted or changed_facts or old_slice.rule_ids != new_slice.rule_ids:
            impacted_targets.append(target.rule_id)
            reasons.setdefault(target.rule_id, set()).update(
                f"closure contains {rule_id}" for rule_id in impacted
            )
            reasons[target.rule_id].update(f"fact {fid} changed" for fid in changed_facts)
            if old_slice.rule_ids != new_slice.rule_ids:
                reasons[target.rule_id].add("slice membership changed")

    return InvalidationResult(
        impacted_rules=tuple(sorted(impacted_rules)),
        impacted_targets=tuple(sorted(set(impacted_targets))),
        reasons={key: tuple(sorted(values)) for key, values in sorted(reasons.items())},
        timing_ms=(time.perf_counter() - started) * 1000,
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

    before_concepts = before.concept_map()
    after_concepts = after.concept_map()
    shared_concepts = before_concepts.keys() & after_concepts.keys()
    replaced = {
        concept_id: after_concepts[concept_id].replaced_by
        for concept_id in shared_concepts
        if after_concepts[concept_id].replaced_by
        and after_concepts[concept_id].replaced_by != before_concepts[concept_id].replaced_by
    }
    before_items = {item_id for norm in before_norms for item_id in norm.item_ids}
    after_items = {item_id for norm in after_norms for item_id in norm.item_ids}
    before_relations = {r.id: r for r in before.relations}
    after_relations = {r.id: r for r in after.relations}
    before_facts = {f.id: f for f in before.facts}
    after_facts = {f.id: f for f in after.facts}

    return ChangeSet(
        added_rules=added,
        removed_rules=removed,
        changed_rules=changed,
        added_items=tuple(sorted(after_items - before_items)),
        removed_items=tuple(sorted(before_items - after_items)),
        merged_concepts=tuple(sorted(set(replaced) | set(replaced.values()))),
        changed_concepts=tuple(sorted(
            (before_concepts.keys() ^ after_concepts.keys())
            | {cid for cid in shared_concepts if before_concepts[cid] != after_concepts[cid]}
        )),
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
