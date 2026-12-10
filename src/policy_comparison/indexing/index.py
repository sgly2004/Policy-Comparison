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
    ArgumentMapping,
    Expr,
    ExprTypeKind,
    Fact,
    InterpretationStatus,
    Item,
    Norm,
    RegistrySnapshot,
    Relation,
    RelationType,
    Side,
)


def _signature_params(concept) -> dict[str, object]:
    """Concept signature parameter name -> parameter type.

    A concept without a signature is treated as having no parameters: any
    mapping that claims one is then inconsistent, which the caller decides.
    """
    signature = getattr(concept, "signature", None)
    if signature is None:
        return {}
    return {param.name: param.type for param in signature.params}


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

    # item id -> the item ids it explicitly references (cross-document links)
    item_to_referenced_items: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # rule id -> the item ids it was compiled from
    rule_item_ids: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # item id -> the rule ids compiled from it
    item_to_rule_ids: dict[str, tuple[str, ...]] = field(default_factory=dict)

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

    # relation id -> the parameter mapping of that relation (Doc/01
    # Relation.argument_mapping). 参数映射说明两个概念之间的参数对应
    # 关系, 闭包必须沿它展开, 否则参数级依赖会被漏掉。
    relation_argument_mappings: dict[str, ArgumentMapping] = field(default_factory=dict)

    # relation id -> why its parameter mapping does not fit the concept
    # signatures. 不一致的映射不能充当公理边, 但必须保留为 unknown。
    relation_parameter_mismatches: dict[str, str] = field(default_factory=dict)

    # 关系端点符号 -> 该关系是否带 guard。关系带 guard 时该边只在 guard
    # 成立时有效, 所以约束端点的规则必须把 guard 里的符号也拉进闭包。
    symbol_guarded_relations: dict[str, list[str]] = field(default_factory=dict)
    # relation id -> the symbols of its guard
    relation_guard_symbols: dict[str, frozenset[str]] = field(default_factory=dict)

    # source revision -> rules of that revision. 版本是双向索引的一维:
    # 既要能从规则查到版本, 也要能从版本查到规则。
    rules_by_revision: dict[int, set[str]] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        snapshot: RegistrySnapshot,
        norms: Sequence[Norm],
        facts: Optional[Sequence[Fact]] = None,
        items: Optional[Sequence[Item]] = None,
    ) -> "DependencyIndex":
        index = cls(snapshot=snapshot)
        index.add_rules(norms, items)
        index.add_relations(snapshot)
        index.add_facts(facts if facts is not None else list(snapshot.facts))
        return index

    # -- construction ----------------------------------------------------

    def add_rules(
        self,
        norms: Iterable[Norm],
        items: Optional[Sequence[Item]] = None,
    ) -> None:
        norms = list(norms)
        # The article paths come from the items, so they have to be known
        # before the records are built.
        self._link_item_article_paths(norms, items)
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
                article_path=self.rule_article_path.get(norm.rule_id, ()),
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

            self.rules_by_revision.setdefault(norm.revision, set()).add(norm.rule_id)

        self._link_item_references(norms, items)

    def _link_item_article_paths(
        self,
        norms: Sequence[Norm],
        items: Optional[Sequence[Item]],
    ) -> None:
        """把条款的章节路径落到规则上。

        Doc/03 要求索引含 scope hierarchy。章节路径是条款的属性而不是
        规范本身的属性, 所以路径只能从 Item 上取: 一条规则继承它引用的
        条款的 article_path。路径为空时不做任何推断。
        """
        if not items:
            return
        for item in items:
            if item.article_path:
                self.item_article_path[item.id] = tuple(item.article_path)
        for norm in norms:
            for item_id in norm.item_ids:
                path = self.item_article_path.get(item_id)
                if path:
                    self.rule_article_path.setdefault(norm.rule_id, path)
                    break


    def _link_item_references(
        self,
        norms: Sequence[Norm],
        items: Optional[Sequence[Item]],
    ) -> None:
        """把条款级引用落成规则级双向索引。

        Doc/03 第 28 行要求索引含 explicit references 双向索引: 一条条款
        引用了另一条条款, 那么被引用条款编译出来的规则必须进入引用方的
        闭包。Item.references 记的是被引用的 **条款 id**, 所以这里先建立
        item -> rules, 再按引用关系连成 rule -> rules。

        引用方与被引用方都没有规则时, 这条引用不产生规则级边, 但被引用
        的条款 id 仍然记录下来, 供上层报告"引用存在但未编译成规则"。
        """
        if not items:
            return
        item_to_referenced = {
            item.id: tuple(item.references) for item in items if item.references
        }
        self.item_to_referenced_items = {
            item_id: refs for item_id, refs in item_to_referenced.items()
        }
        rule_items: dict[str, set[str]] = {}
        for norm in norms:
            rule_items[norm.rule_id] = set(norm.item_ids)
            self.rule_item_ids[norm.rule_id] = tuple(norm.item_ids)
            for item_id in norm.item_ids:
                known = self.item_to_rule_ids.get(item_id, ())
                self.item_to_rule_ids[item_id] = known + (norm.rule_id,)
        for rule_id, item_ids in rule_items.items():
            referenced_rules: set[str] = set()
            for item_id in item_ids:
                for referenced_item in item_to_referenced.get(item_id, ()):
                    for other_rule, other_items in rule_items.items():
                        if referenced_item in other_items and other_rule != rule_id:
                            referenced_rules.add(other_rule)
            if referenced_rules:
                self.rule_references.setdefault(rule_id, set()).update(referenced_rules)
                for other in referenced_rules:
                    self.referenced_by.setdefault(other, set()).add(rule_id)

    def referenced_rules(
        self,
        rule_id: str,
        item_ids: Sequence[str] = (),
    ) -> tuple[str, ...]:
        """The rules this rule explicitly references.

        The target of a query is usually *not* part of the index -- it is
        added locally by the slice -- so the reference edges of the target
        have to be computed from the item level links instead of looked up
        in the rule level map.  ``item_ids`` lets the caller pass the item
        ids of a rule that the index does not know.
        """
        out: set[str] = set()
        ids = tuple(item_ids) or self.rule_item_ids.get(rule_id, ())
        for item_id in ids:
            for referenced_item in self.item_to_referenced_items.get(item_id, ()):
                for other in self.item_to_rule_ids.get(referenced_item, ()):
                    if other != rule_id:
                        out.add(other)
        return tuple(sorted(out))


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
            # 参数映射: 两个概念之间的参数对应关系必须入索引, 否则
            # 参数级的依赖无法在闭包里表达 (Doc/03 第 28 行要求沿参数
            # 映射展开)。
            if relation.argument_mapping is not None:
                self.relation_argument_mappings[relation.id] = relation.argument_mapping
                mismatch = self._parameter_mismatch(relation)
                if mismatch is not None:
                    # 参数映射与概念签名不一致时这条边不能充当公理, 但
                    # Doc/03 要求 unknown 必须保留而不是剪掉, 所以记下来,
                    # 由闭包降级为 unknown 边。
                    self.relation_parameter_mismatches[relation.id] = mismatch
            # guard: 该边只在 guard 成立时有效, guard 里的符号是这条边
            # 的依赖, 闭包必须把它们一起纳入。
            if relation.guard is not None:
                guard_symbols = frozenset(expr_symbols(relation.guard))
                self.relation_guard_symbols[relation.id] = guard_symbols
                for endpoint in (relation.lhs, relation.rhs):
                    self.symbol_guarded_relations.setdefault(endpoint, []).append(
                        relation.id
                    )

    def _parameter_mismatch(self, relation: Relation) -> Optional[str]:
        """检查关系的参数映射是否与两个概念的签名相符。

        Doc/01: 参数映射说明两个概念之间哪个参数对应哪个参数。如果映射里
        提到的参数在概念签名里不存在 (或者两个概念的参数个数根本不同),
        那么这条关系不能被当成"两个概念的某个具体参数等价"来用, 也就
        不能充当公理边。这类不一致必须显式记下来, 而不是静默放行。

        返回不一致的原因; 一致时返回 None。
        """
        mapping = relation.argument_mapping
        if mapping is None:
            return None
        concepts = self.snapshot.concept_map()
        lhs = concepts.get(relation.lhs)
        rhs = concepts.get(relation.rhs)
        if lhs is None or rhs is None:
            return "the relation names a concept that is not in the registry"
        if len(mapping.lhs_params) != len(mapping.rhs_params):
            return (
                "the parameter mapping pairs "
                f"{len(mapping.lhs_params)} left parameters with "
                f"{len(mapping.rhs_params)} right parameters"
            )
        lhs_params = _signature_params(lhs)
        rhs_params = _signature_params(rhs)
        for lhs_name, rhs_name in zip(mapping.lhs_params, mapping.rhs_params):
            if lhs_name not in lhs_params:
                return f"{relation.lhs!r} has no parameter {lhs_name!r}"
            if rhs_name not in rhs_params:
                return f"{relation.rhs!r} has no parameter {rhs_name!r}"
        return None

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

    def article_path_of(
        self,
        rule_id: str,
        item_ids: Sequence[str] = (),
    ) -> tuple[str, ...]:
        """The chapter path of a rule, also for rules outside the index.

        The target of a query is usually not part of the index, so its path
        has to be resolved from its items.  Without it the scope hierarchy
        of the closure would never be applied to the target.
        """
        path = self.rule_article_path.get(rule_id)
        if path:
            return path
        for item_id in item_ids:
            path = self.item_article_path.get(item_id)
            if path:
                return path
        return ()

    def stats(self) -> dict[str, int]:
        return {
            "rules": len(self.rules),
            "symbols": len(self.rule_to_symbols),
            "indexed_symbols": len(self.symbol_to_rules),
            "relations": len(self.relation_by_id),
            "facts": len(self.facts),
            "items": len(self.item_to_rules),
            "rule_references": len(self.rule_references),
            "referenced_by": len(self.referenced_by),
            "argument_mappings": len(self.relation_argument_mappings),
            "guarded_relations": len(self.relation_guard_symbols),
            "revisions": len(self.rules_by_revision),
        }

    def parameter_mappings(self) -> dict[str, dict[str, str]]:
        """参数映射的可读视图: relation id -> {lhs param: rhs param}。

        Doc/01 的 Relation.argument_mapping 记录两个概念之间的参数对应
        关系; 闭包沿它展开, 报告里也要能看出是哪个参数对应哪个参数。
        """
        out: dict[str, dict[str, str]] = {}
        for relation_id, mapping in self.relation_argument_mappings.items():
            pairs = dict(zip(mapping.lhs_params, mapping.rhs_params))
            out[relation_id] = pairs
        return out

    def rules_at_revision(self, revision: int) -> set[str]:
        """某个来源版本上的全部规则 (版本维度的反向索引)。"""
        return set(self.rules_by_revision.get(revision, ()))

    def guard_symbols_of(self, relation_id: str) -> frozenset[str]:
        return self.relation_guard_symbols.get(relation_id, frozenset())
