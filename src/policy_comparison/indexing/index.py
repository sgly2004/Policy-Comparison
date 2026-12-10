"""Bidirectional dependency index over norms and the concept registry.

Issue #4 / M3-01. The index is the substrate for the dependency closure: it
maps symbols to the rules that use them and back, and records the relations,
scope hierarchy, explicit references, exceptions, priorities, carriers,
background facts and source revisions that can make one rule depend on
another.

The index never decides anything by itself; it only records what is known.
Unknown relations are recorded as unknown so that later stages can keep them
instead of pruning them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator, Optional, Sequence

from policy_comparison.schemas import (
    Expr,
    ExprTypeKind,
    Fact,
    InterpretationStatus,
    Norm,
    RegistrySnapshot,
    Relation,
    RelationType,
    Side,
)


def _is_proposition(snapshot: RegistrySnapshot, symbol_id: str) -> bool:
    """Whether a symbol denotes a boolean proposition.

    A symbol that is not in the registry is treated as a proposition, which is
    the conservative choice: it keeps the closure complete.
    """
    concept = snapshot.concept_map().get(symbol_id)
    if concept is None:
        return True
    if concept.signature is None:
        return True
    return concept.signature.returns.kind is ExprTypeKind.BOOL


def walk_expr(expr: Optional[Expr]) -> Iterator[Expr]:
    """Yield every node of an expression tree, parents before children."""
    if expr is None:
        return
    yield expr
    for arg in getattr(expr, "args", ()) or ():
        yield from walk_expr(arg)


def expr_symbols(expr: Optional[Expr]) -> set[str]:
    """Registry symbols applied anywhere in an expression."""
    out: set[str] = set()
    for node in walk_expr(expr):
        if node.op == "apply":
            out.add(node.symbol_id)
    return out


def expr_variables(expr: Optional[Expr]) -> set[str]:
    """Bound variables used anywhere in an expression."""
    out: set[str] = set()
    for node in walk_expr(expr):
        if node.op == "var":
            out.add(node.name)
    return out


@dataclass(frozen=True)
class RuleRecord:
    """The index view of one rule."""

    rule_id: str
    side: str
    item_ids: tuple[str, ...]
    scope_symbols: frozenset[str]
    # The propositions this rule actually constrains. Scope symbols are
    # excluded on purpose: every rule of a domain shares the scope symbol of
    # the entity it applies to, so expanding on it would pull the whole
    # domain into every slice.
    constraint_symbols: frozenset[str]
    # The boolean propositions this rule constrains. Attribute symbols (such as
    # a purchase amount) are not propositions: two rules that read the same
    # quantity do not constrain the same proposition, so they do not become
    # dependencies of each other.
    proposition_symbols: frozenset[str]
    condition_symbols: frozenset[str]
    consequent_symbols: frozenset[str]
    exception_symbols: frozenset[str]
    symbols: frozenset[str]
    variables: frozenset[str]
    binders: frozenset[str]
    article_path: tuple[str, ...]
    exception_covers: frozenset[str]
    priority_refs: frozenset[str]
    carrier_concepts: frozenset[str]
    references: frozenset[str]
    revision: int
    interpretation_status: str
    has_unresolved: bool


@dataclass
class DependencyIndex:
    """Bidirectional indexes over a set of rules and a registry snapshot."""

    snapshot: RegistrySnapshot
    rules: dict[str, RuleRecord] = field(default_factory=dict)

    symbol_to_rules: dict[str, set[str]] = field(default_factory=dict)
    rule_to_symbols: dict[str, set[str]] = field(default_factory=dict)
    rule_to_items: dict[str, set[str]] = field(default_factory=dict)
    item_to_rules: dict[str, set[str]] = field(default_factory=dict)
    variable_to_rules: dict[str, set[str]] = field(default_factory=dict)

    # symbol -> relation type -> partner symbols
    relation_partners: dict[str, dict[RelationType, set[str]]] = field(default_factory=dict)
    # symbol -> the relations that mention it
    symbol_relations: dict[str, list[Relation]] = field(default_factory=dict)
    relation_by_id: dict[str, Relation] = field(default_factory=dict)

    # rule -> rules it references, and the reverse direction
    rule_references: dict[str, set[str]] = field(default_factory=dict)
    referenced_by: dict[str, set[str]] = field(default_factory=dict)

    # rule -> rules its exceptions cover
    exception_covers: dict[str, set[str]] = field(default_factory=dict)
    covered_by_exception: dict[str, set[str]] = field(default_factory=dict)

    # rule -> rules with priority relations to it (只有确实存在的 rule id)
    priority_links: dict[str, set[str]] = field(default_factory=dict)

    # rule -> 被它声明了优先级但并不是规则 id 的引用 (概念/制度 id)。
    # Doc/02 的 priority_refs 既可能指向另一条条款 (rule id), 也可能指向
    # 被引用的制度文件或概念 (concept id)。两者必须分开记, 否则闭包会把
    # 概念 id 当成规则 id 去查 rules[rule_id] 而抛 KeyError。
    priority_concept_refs: dict[str, set[str]] = field(default_factory=dict)

    # concept id -> 声明了以它为优先级引用的规则
    rules_by_priority_concept: dict[str, set[str]] = field(default_factory=dict)

    # carrier concept -> rules that carry it
    carrier_rules: dict[str, set[str]] = field(default_factory=dict)

    # background facts
    facts: dict[str, Fact] = field(default_factory=dict)
    fact_symbols: dict[str, set[str]] = field(default_factory=dict)
    symbol_to_facts: dict[str, set[str]] = field(default_factory=dict)

    # item article paths, for scope hierarchy
    item_article_path: dict[str, tuple[str, ...]] = field(default_factory=dict)
    rule_article_path: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        snapshot: RegistrySnapshot,
        norms: Sequence[Norm],
        facts: Optional[Sequence[Fact]] = None,
    ) -> "DependencyIndex":
        index = cls(snapshot=snapshot)
        index.add_rules(norms)
        index.add_relations(snapshot)
        index.add_facts(facts if facts is not None else list(snapshot.facts))
        return index

    # -- construction ----------------------------------------------------

    def add_rules(self, norms: Iterable[Norm]) -> None:
        norms = list(norms)
        # 优先级引用的语义判定必须与注册顺序无关: 先收集全部 rule id,
        # 再把 priority_refs 分成"规则 id"与"概念/制度 id"两类。
        known_rule_ids = {n.rule_id for n in norms} | set(self.rules)
        for norm in norms:
            scope_symbols = expr_symbols(norm.scope)
            condition_symbols = expr_symbols(norm.condition)
            consequent_symbols = expr_symbols(norm.consequent)
            exception_symbols: set[str] = set()
            for exc in norm.exceptions:
                exception_symbols |= expr_symbols(exc.condition)
                if exc.authorization is not None:
                    exception_symbols |= expr_symbols(exc.authorization)
            symbols = (
                scope_symbols
                | condition_symbols
                | consequent_symbols
                | exception_symbols
            )
            variables = (
                expr_variables(norm.scope)
                | expr_variables(norm.condition)
                | expr_variables(norm.consequent)
            )
            covers = frozenset(
                rule_id
                for exc in norm.exceptions
                for rule_id in exc.covers_rule_ids
            )
            carrier_concepts = frozenset(
                [norm.carrier.concept_id] if norm.carrier and norm.carrier.concept_id else []
            )
            record = RuleRecord(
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
                    if _is_proposition(self.snapshot, s)
                ),
                condition_symbols=frozenset(condition_symbols),
                consequent_symbols=frozenset(consequent_symbols),
                exception_symbols=frozenset(exception_symbols),
                symbols=frozenset(symbols),
                variables=frozenset(variables),
                binders=frozenset(b.name for b in norm.binders),
                article_path=(),
                exception_covers=covers,
                priority_refs=frozenset(norm.priority_refs),
                carrier_concepts=carrier_concepts,
                references=frozenset(),
                revision=norm.revision,
                interpretation_status=norm.interpretation_status.value,
                has_unresolved=bool(norm.unresolved),
            )
            self.rules[norm.rule_id] = record

            self.rule_to_symbols[norm.rule_id] = set(symbols)
            for symbol in symbols:
                self.symbol_to_rules.setdefault(symbol, set()).add(norm.rule_id)

            self.rule_to_items[norm.rule_id] = set(norm.item_ids)
            for item_id in norm.item_ids:
                self.item_to_rules.setdefault(item_id, set()).add(norm.rule_id)

            for var in variables:
                self.variable_to_rules.setdefault(var, set()).add(norm.rule_id)

            for covered in covers:
                self.covered_by_exception.setdefault(covered, set()).add(norm.rule_id)
            if covers:
                self.exception_covers[norm.rule_id] = set(covers)

            if norm.priority_refs:
                rule_refs = {r for r in norm.priority_refs if r in known_rule_ids}
                concept_refs = {r for r in norm.priority_refs if r not in known_rule_ids}
                if rule_refs:
                    self.priority_links.setdefault(norm.rule_id, set()).update(rule_refs)
                    for ref in rule_refs:
                        self.priority_links.setdefault(ref, set()).add(norm.rule_id)
                if concept_refs:
                    self.priority_concept_refs.setdefault(
                        norm.rule_id, set()
                    ).update(concept_refs)
                    for ref in concept_refs:
                        self.rules_by_priority_concept.setdefault(ref, set()).add(
                            norm.rule_id
                        )

            for concept in carrier_concepts:
                self.carrier_rules.setdefault(concept, set()).add(norm.rule_id)

    def add_relations(self, snapshot: RegistrySnapshot) -> None:
        for relation in snapshot.relations:
            self.relation_by_id[relation.id] = relation
            for symbol in (relation.lhs, relation.rhs):
                self.symbol_relations.setdefault(symbol, []).append(relation)
            # Only validated logical edges may act as axioms. A related edge is
            # kept for candidate recall only, and an unknown edge is kept so
            # that it is not pruned away later.
            self.relation_partners.setdefault(relation.lhs, {}).setdefault(
                relation.type, set()
            ).add(relation.rhs)
            self.relation_partners.setdefault(relation.rhs, {}).setdefault(
                relation.type, set()
            ).add(relation.lhs)

    def add_facts(self, facts: Iterable[Fact]) -> None:
        for fact in facts:
            self.facts[fact.id] = fact
            symbols = expr_symbols(fact.expr)
            self.fact_symbols[fact.id] = set(symbols)
            for symbol in symbols:
                self.symbol_to_facts.setdefault(symbol, set()).add(fact.id)

    # -- queries ---------------------------------------------------------

    def rules_for_symbol(self, symbol: str) -> set[str]:
        return set(self.symbol_to_rules.get(symbol, ()))

    def symbols_of(self, rule_id: str) -> set[str]:
        return set(self.rule_to_symbols.get(rule_id, ()))

    def relation_partner_symbols(self, symbol: str, relation_type: RelationType) -> set[str]:
        return set(self.relation_partners.get(symbol, {}).get(relation_type, ()))

    def validated_partner_symbols(self, symbol: str) -> dict[RelationType, set[str]]:
        """Partner symbols per relation type, restricted to validated edges."""
        out: dict[RelationType, set[str]] = {}
        for relation in self.symbol_relations.get(symbol, ()):
            if relation.status is not InterpretationStatus.VALIDATED:
                continue
            other = relation.rhs if relation.lhs == symbol else relation.lhs
            out.setdefault(relation.type, set()).add(other)
        return out

    def is_provably_disjoint(self, a: str, b: str) -> bool:
        """True only when a validated disjoint edge proves a and b disjoint."""
        if a == b:
            return False
        return b in self.validated_partner_symbols(a).get(RelationType.DISJOINT, ())

    def scope_path(self, rule_id: str) -> tuple[str, ...]:
        return self.rule_article_path.get(rule_id, ())

    def stats(self) -> dict[str, int]:
        return {
            "rules": len(self.rules),
            "symbols": len(self.rule_to_symbols),
            "indexed_symbols": len(self.symbol_to_rules),
            "relations": len(self.relation_by_id),
            "facts": len(self.facts),
            "items": len(self.item_to_rules),
        }
