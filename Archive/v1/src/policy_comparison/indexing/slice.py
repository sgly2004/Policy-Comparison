"""Dependency closure for one external target (Issue #4 / M3-01).

Doc/03 requires that the rules which can influence a target are collected by a
symbol dependency search to a fixed point, not by a top-k clause ranking.

Rules of the closure:

* start from every symbol of the target, its scope, its trigger and its
  exceptions;
* expand through validated equivalent / subclass / implies / disjoint edges
  and their parameter mappings;
* expand through explicit references, exceptions, priorities and carriers;
* expand through background facts that share symbols;
* a newly added rule contributes its own symbols, and the search continues
  until the symbol set is stable;
* a rule may only be pruned when disjointness is *proven* by a validated
  disjoint edge; an unknown relation is retained;
* a related edge only widens the candidate set and never becomes an axiom,
  so rules reached only through a related edge are reported separately.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from collections import deque
from typing import Optional, Sequence

from policy_comparison.schemas import Norm, RelationType

from .index import DependencyIndex, RuleRecord


@dataclass
class SliceResult:
    """The dependency slice of one target."""

    target_id: str
    rule_ids: tuple[str, ...] = ()
    # rule id -> the dependency path that pulled it in
    paths: dict[str, tuple[str, ...]] = field(default_factory=dict)
    symbols: frozenset[str] = frozenset()
    fact_ids: tuple[str, ...] = ()
    # rules reached only through a related edge: recall only, never an axiom
    related_only_rules: tuple[str, ...] = ()
    # rules excluded because disjointness was proven
    pruned_rules: tuple[str, ...] = ()
    # rules that share no symbol with the target at all
    unrelated_rules: tuple[str, ...] = ()
    # completeness of the slice
    completeness: str = "unknown"
    completeness_reasons: tuple[str, ...] = ()
    unknown_relations: tuple[str, ...] = ()
    unresolved_rules: tuple[str, ...] = ()
    index_size: int = 0
    timing_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "target_id": self.target_id,
            "rule_ids": list(self.rule_ids),
            "paths": {k: list(v) for k, v in self.paths.items()},
            "symbols": sorted(self.symbols),
            "fact_ids": list(self.fact_ids),
            "related_only_rules": list(self.related_only_rules),
            "pruned_rules": list(self.pruned_rules),
            "unrelated_rules": list(self.unrelated_rules),
            "completeness": self.completeness,
            "completeness_reasons": list(self.completeness_reasons),
            "unknown_relations": list(self.unknown_relations),
            "unresolved_rules": list(self.unresolved_rules),
            "index_size": self.index_size,
            "timing_ms": round(self.timing_ms, 3),
        }


def _scope_prefix_overlap(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    """Whether two article paths belong to the same scope.

    The chapter path of a rule is a hierarchy: ``("第二编", "采购管理",
    "第三节")``.  Two paths belong to the same scope when

    * one of them is a prefix of the other -- the shorter path is an
      ancestor scope of the longer one, e.g. a chapter level target and a
      section level rule of the same chapter; or
    * they are siblings -- they share everything but the last component,
      i.e. they are the last level of the same parent, e.g. 第三章 and
      第二节 of the same 采购管理.

    Two different parts, or two different chapters of one part, are *not*
    in the same scope: a rule of another chapter cannot influence the
    target merely because both live in the same document.
    """
    if not a or not b:
        return False
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    # nested scopes: the shorter path is an ancestor of the longer one
    if longer[: len(shorter)] == shorter:
        return True
    # siblings: same parent, different last component
    if len(a) == len(b) and len(a) >= 2 and a[:-1] == b[:-1]:
        return True
    return False


def _record_of(norm, snapshot) -> "RuleRecord":
    """Build an index record for a rule that is not part of the index."""
    from .index import RuleRecord, _is_proposition, expr_symbols, expr_variables

    scope_symbols = expr_symbols(norm.scope)
    condition_symbols = expr_symbols(norm.condition)
    consequent_symbols = expr_symbols(norm.consequent)
    exception_symbols: set[str] = set()
    for exc in norm.exceptions:
        exception_symbols |= expr_symbols(exc.condition)
        if exc.authorization is not None:
            exception_symbols |= expr_symbols(exc.authorization)
    symbols = (
        scope_symbols | condition_symbols | consequent_symbols | exception_symbols
    )
    return RuleRecord(
        rule_id=norm.rule_id,
        side=norm.side.value,
        item_ids=tuple(norm.item_ids),
        scope_symbols=frozenset(scope_symbols),
        constraint_symbols=frozenset(
            condition_symbols | consequent_symbols | exception_symbols
        ),
        proposition_symbols=frozenset(
            s
            for s in (condition_symbols | consequent_symbols | exception_symbols)
            if _is_proposition(snapshot, s)
        ),
        condition_symbols=frozenset(condition_symbols),
        consequent_symbols=frozenset(consequent_symbols),
        exception_symbols=frozenset(exception_symbols),
        symbols=frozenset(symbols),
        variables=frozenset(
            expr_variables(norm.scope)
            | expr_variables(norm.condition)
            | expr_variables(norm.consequent)
        ),
        binders=frozenset(b.name for b in norm.binders),
        article_path=(),
        exception_covers=frozenset(
            rule_id
            for exc in norm.exceptions
            for rule_id in exc.covers_rule_ids
        ),
        priority_refs=frozenset(norm.priority_refs),
        carrier_concepts=frozenset(
            [norm.carrier.concept_id] if norm.carrier and norm.carrier.concept_id else []
        ),
        references=frozenset(),
        revision=norm.revision,
        interpretation_status=norm.interpretation_status.value,
        has_unresolved=bool(norm.unresolved),
    )


def get_slice(
    target: Norm,
    index: DependencyIndex,
    *,
    include_unrelated: bool = False,
    max_rules: Optional[int] = None,
) -> SliceResult:
    """Compute the dependency closure of ``target``.

    Parameters
    ----------
    target:
        The external rule to analyse.
    index:
        The dependency index over all rules and the registry snapshot.
    include_unrelated:
        When true, rules that share no symbol with the target are still
        returned in ``unrelated_rules`` (they are always reported).
 max_rules:
        Optional guard. When the closure would exceed it, the slice is marked
        incomplete instead of silently truncating.
    """
    started = time.perf_counter()
    result = SliceResult(target_id=target.rule_id)

    # The target is usually an external rule that is not part of the internal
    # rule index. Build a local view that includes it, so that the closure can
    # start from the target itself.
    rules = dict(index.rules)
    if target.rule_id not in rules:
        rules[target.rule_id] = _record_of(target, index.snapshot)
    seed_symbols: set[str] = set(rules[target.rule_id].proposition_symbols)
    if not seed_symbols:
        seed_symbols = set(rules[target.rule_id].constraint_symbols)
    if not seed_symbols:
        seed_symbols = set(index.symbols_of(target.rule_id))
    # The scope of the target is a symbol too: a rule whose scope is a
    # subclass of the target scope can still apply.
    result.symbols = frozenset(seed_symbols)

    included: dict[str, tuple[str, ...]] = {target.rule_id: (target.rule_id,)}
    related_only: set[str] = set()
    unknown_relations: set[str] = set()
    pruned: set[str] = set()
    reasons: list[str] = []
    facts: set[str] = set()

    # Symbols reachable through relations, tracked separately so that the
    # axiom-bearing closure and the recall-only closure stay distinguishable.
    axiom_symbols: set[str] = set(seed_symbols)
    recall_symbols: set[str] = set(seed_symbols)

    worklist = deque([(target.rule_id,)])
    expanded_fact_symbols: set[str] = set()
    # The target is usually not part of the index, so its chapter path is
    # resolved from its items; otherwise the scope hierarchy of the closure
    # would never apply to it.
    target_path = index.article_path_of(
        target.rule_id, rules[target.rule_id].item_ids
    )

    while worklist:
        path = worklist.popleft()
        rule_id = path[-1]
        record = rules.get(rule_id)
        if record is None:
            continue

        # 1. rules that constrain the same propositions
        for symbol in sorted(record.proposition_symbols):
            for other in sorted(index.rules_for_symbol(symbol)):
                if other in included:
                    continue
                new_path = path + (other,)
                included[other] = new_path
                worklist.append(new_path)

        # 2. relation partners of the constrained symbols
        for symbol in record.proposition_symbols:
            # 2a. guard symbols: a guarded edge only holds while its guard is
            # satisfied, so the rules that constrain the guard symbols are
            # dependencies of the target and must enter the closure.
            for relation_id in index.symbol_guarded_relations.get(symbol, ()):
                for guard_symbol in index.guard_symbols_of(relation_id):
                    axiom_symbols.add(guard_symbol)
                    recall_symbols.add(guard_symbol)
                    for other_rule in index.rules_for_symbol(guard_symbol):
                        if other_rule not in included:
                            guard_path = path + (f"relation:{relation_id}", other_rule)
                            included[other_rule] = guard_path
                            worklist.append(guard_path)
            partners = index.validated_partner_symbols(symbol)
            for relation_type, others in partners.items():
                if relation_type is RelationType.UNKNOWN:
                    for other in others:
                        unknown_relations.add(f"{symbol}~unknown~{other}")
                    continue
                if relation_type is RelationType.RELATED:
                    # Recall only: these rules are collected but never treated
                    # as logical constraints.
                    for other in others:
                        recall_symbols.add(other)
                        for other_rule in index.rules_for_symbol(other):
                            if other_rule not in included:
                                related_only.add(other_rule)
                                included[other_rule] = path + (other_rule,)
                                worklist.append(included[other_rule])
                    continue
                for other in others:
                    axiom_symbols.add(other)
                    recall_symbols.add(other)
                    for other_rule in index.rules_for_symbol(other):
                        if other_rule not in included:
                            included[other_rule] = path + (other_rule,)
                            worklist.append(included[other_rule])

        # 3. explicit references in both directions
        # The target of a query is usually not part of the index, so the
        # reference edges of the target are computed from the item level
        # links instead of looked up in the rule level map.
        for referenced in index.referenced_rules(rule_id, record.item_ids):
            if referenced not in included:
                included[referenced] = path + (referenced,)
                worklist.append(included[referenced])
        for referencing in index.referenced_by.get(rule_id, ()):
            if referencing not in included:
                included[referencing] = path + (referencing,)
                worklist.append(included[referencing])

        # 4. exceptions: a rule whose exception covers this rule matters, and
        #    so does an exception this rule carries.
        for covering in index.covered_by_exception.get(rule_id, ()):
            if covering not in included:
                included[covering] = path + (covering,)
                worklist.append(included[covering])
        for covered in index.exception_covers.get(rule_id, ()):
            if covered not in included:
                included[covered] = path + (covered,)
                worklist.append(included[covered])

        # 5. priority relations
        for related_rule in index.priority_links.get(rule_id, ()):
            if related_rule not in included:
                included[related_rule] = path + (related_rule,)
                worklist.append(included[related_rule])

        # 5b. priority references that name a concept / instrument rather
        # than a rule: the rules that mention the same referenced concept
        # belong to the closure, because the priority statement cannot be
        # interpreted without them.
        for concept_ref in index.priority_concept_refs.get(rule_id, ()):
            for other_rule in index.rules_for_symbol(concept_ref):
                if other_rule not in included:
                    included[other_rule] = path + (other_rule,)
                    worklist.append(included[other_rule])
            for other_rule in index.rules_by_priority_concept.get(concept_ref, ()):
                if other_rule not in included:
                    included[other_rule] = path + (other_rule,)
                    worklist.append(included[other_rule])

        # 6. carrier rules for the same carrier concept
        for concept in record.carrier_concepts:
            for other_rule in index.carrier_rules.get(concept, ()):
                if other_rule not in included:
                    included[other_rule] = path + (other_rule,)
                    worklist.append(included[other_rule])

        # 7. background facts that share a symbol with this rule, and the
        # symbols those facts relate. Doc/03 requires the closure to expand
        # through background facts: a validated fact such as
        # "eq(A(x), B(x))" links A and B, so a rule that constrains B is
        # relevant to a target about A and must enter the closure.
        fact_frontier = deque((symbol, path) for symbol in sorted(record.symbols))
        while fact_frontier:
            symbol, fact_path = fact_frontier.popleft()
            if symbol in expanded_fact_symbols:
                continue
            expanded_fact_symbols.add(symbol)
            for fact_id in sorted(index.symbol_to_facts.get(symbol, ())):
                if fact_id in facts:
                    continue
                facts.add(fact_id)
                linked_path = fact_path + (f"fact:{fact_id}",)
                for linked in sorted(index.fact_symbols[fact_id] - {symbol}):
                    fact_frontier.append((linked, linked_path))
                    axiom_symbols.add(linked)
                    recall_symbols.add(linked)
                    for other_rule in sorted(index.rules_for_symbol(linked)):
                        if other_rule not in included:
                            included[other_rule] = linked_path + (other_rule,)
                            worklist.append(included[other_rule])

        # 8. scope hierarchy: rules under a shared chapter prefix
        # The target is usually not part of the index, so its path comes
        # from its items; without that the scope hierarchy would never
        # start from the target.
        current_path = index.article_path_of(rule_id, record.item_ids)
        if current_path and target_path and _scope_prefix_overlap(
            current_path, target_path
        ):
            for other_rule, other_record in rules.items():
                if other_rule in included:
                    continue
                other_path = index.scope_path(other_rule)
                if other_path and _scope_prefix_overlap(other_path, target_path):
                    included[other_rule] = path + (other_rule,)
                    worklist.append(included[other_rule])

        # 9. items shared with the target
        for item_id in record.item_ids:
            for other_rule in index.item_to_rules.get(item_id, ()):
                if other_rule not in included:
                    included[other_rule] = path + (other_rule,)
                    worklist.append(included[other_rule])

    # ---- prune provably disjoint rules ----------------------------------
    closure_symbols = axiom_symbols | recall_symbols
    for rule_id in list(included):
        if rule_id == target.rule_id:
            continue
        symbols = index.symbols_of(rule_id)
        if not symbols:
            continue
        constrained = rules[rule_id].proposition_symbols or rules[rule_id].constraint_symbols or symbols
        proven_disjoint = True
        for symbol in constrained:
            if any(not index.is_provably_disjoint(symbol, other) for other in closure_symbols):
                proven_disjoint = False
                break
        if proven_disjoint:
            pruned.add(rule_id)
            included.pop(rule_id, None)

    # ---- report the unrelated rules -------------------------------------
    for rule_id, record in rules.items():
        if rule_id in included:
            continue
        if record.symbols & closure_symbols:
            continue
        # A rule with no symbols at all is still reported: it may carry a
        # constraint that the slice cannot see.
        if not record.symbols:
            pruned.add(rule_id)
            continue

    unrelated = tuple(
        sorted(
            rule_id
            for rule_id, record in rules.items()
            if rule_id not in included
            and record.proposition_symbols
            and not (record.proposition_symbols & closure_symbols)
        )
    )

    if max_rules is not None and len(included) > max_rules:
        reasons.append(
            f"closure reached {len(included)} rules which exceeds the limit of {max_rules}"
        )

    unresolved = tuple(
        sorted(
            rule_id
            for rule_id in included
            if rule_id in rules and rules[rule_id].has_unresolved
        )
    )
    if unresolved:
        reasons.append(
            f"{len(unresolved)} included rules carry unresolved semantics"
        )
    if unknown_relations:
        reasons.append(
            f"{len(unknown_relations)} relation edges have an unknown type and were kept"
        )
    if pruned:
        reasons.append(
            f"{len(pruned)} rules were pruned on proven disjointness"
        )

    if not reasons:
        completeness = "complete"
    elif any("exceeds the limit" in r for r in reasons):
        completeness = "incomplete"
    else:
        completeness = "unknown"

    result.rule_ids = tuple(sorted(included))
    result.paths = {k: v for k, v in included.items()}
    result.symbols = frozenset(closure_symbols)
    result.fact_ids = tuple(sorted(facts))
    result.related_only_rules = tuple(sorted(related_only))
    result.pruned_rules = tuple(sorted(pruned))
    result.unrelated_rules = unrelated
    result.completeness = completeness
    result.completeness_reasons = tuple(reasons)
    result.unknown_relations = tuple(sorted(unknown_relations))
    result.unresolved_rules = unresolved
    result.index_size = len(index.rules)
    result.timing_ms = (time.perf_counter() - started) * 1000.0
    return result
