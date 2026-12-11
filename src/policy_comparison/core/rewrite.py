"""V2 AST rewriting: traversal, alpha-normalisation, symbol substitution.

Doc/V2-Architecture.md section 2 puts the global rewrite in core, so that M2
can replace every symbol reference in every rule without asking a language
model to rewrite the rule base.  The rewrite is purely deterministic: the
same mapping always produces the same rules, and the difference between the
old and the new rule base is recorded as a hash.
"""
from __future__ import annotations

import hashlib
from typing import Callable, Iterable, Optional, Sequence

from pydantic import BaseModel

from .logic import Expr, Rule
from .types import Binder, EvidenceRef, ExprTypeKind, ValueType


def render_term(expr: Expr) -> str:
    """A deterministic structural rendering of an expression.

    The rendering is the identity of a propositional or numeric slot and
    is computed from the IR alone, so two independent encodings of the same
    query use the same symbol names.
    """
    op = expr.op
    if op == "literal":
        unit = expr.unit or ""
        return "lit:" + unit + ":" + repr(expr.value)
    if op == "var":
        return "var:" + expr.name
    if op == "apply":
        inner = ",".join(render_term(a) for a in expr.args)
        return "app:" + expr.symbol_id + "(" + inner + ")"
    return op + "(" + ",".join(render_term(a) for a in expr.args) + ")"


def parse_term(text: str) -> Optional[dict]:
    """The structural form of a rendered term.

    The rendering of render_term is how the diagnosis reads the rules
    of the domain, so a proposal may come back in it.  The rendering
    carries the operator, the symbols and the values of an expression,
    but not its types: the types are resolved by the caller, which
    knows the symbols and the binders of the rule the term belongs to.

    None is returned when the text is not a rendering: a term that
    cannot be read is refused with the reason, never guessed.
    """
    text = str(text or "").strip()
    if not text:
        return None
    try:
        node, index = _parse_term(text, 0)
    except ValueError:
        return None
    if index != len(text):
        return None
    return node


def _parse_term(text: str, index: int) -> tuple:
    """One term of a rendering, and the position behind it."""
    start = index
    while index < len(text) and text[index] not in "(),":
        index += 1
    head = text[start:index]
    if not head:
        raise ValueError("the rendering has an empty operator")
    if head.startswith("var:") or head.startswith("lit:"):
        # a variable and a literal carry no arguments
        return _term_node(head, []), index
    if index >= len(text) or text[index] != "(":
        raise ValueError("the rendering of " + head + " has no arguments")
    index += 1
    args: list = []
    if text[index : index + 1] != ")":
        while True:
            arg, index = _parse_term(text, index)
            args.append(arg)
            if text[index : index + 1] == ",":
                index += 1
                continue
            break
    if text[index : index + 1] != ")":
        raise ValueError("the rendering of " + head + " is not closed")
    index += 1
    return _term_node(head, args), index


def _term_node(head: str, args: list) -> dict:
    """The node of a rendered term."""
    if head.startswith("var:"):
        return {"op": "var", "name": head[4:]}
    if head.startswith("app:"):
        return {"op": "apply", "symbol_id": head[4:], "args": args}
    if head.startswith("lit:"):
        unit, _, value = head[4:].partition(":")
        return {"op": "literal", "unit": unit, "value": _literal_value(value)}
    return {"op": head, "args": args}


def _literal_value(text: str):
    """The value of a rendered literal."""
    import ast

    try:
        return ast.literal_eval(text)
    except Exception:  # noqa: BLE001 - a value that is not a literal is text
        return text


def expr_hash(expr: Expr) -> str:
    """SHA-256 of the structural rendering of an expression."""
    return hashlib.sha256(render_term(expr).encode("utf-8")).hexdigest()


def rule_hash(rule: Rule) -> str:
    """SHA-256 of the structural rendering of a rule."""
    parts = [rule.rule_id, rule.kind.value, rule.modality.value, rule.side.value]
    parts.append(render_term(rule.formula))
    for binder in rule.binders:
        parts.append("bind:" + binder.name + ":" + binder.type.kind.value)
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def walk(expr: Expr, visit: Callable[[Expr], None]) -> None:
    """Pre-order traversal of an expression tree."""
    visit(expr)
    for arg in expr.args:
        walk(arg, visit)


def _rebuild(expr: Expr, transform: Callable[[Expr], Expr]) -> Expr:
    """Rebuild an expression bottom-up, applying transform at every node."""
    if not expr.args:
        return transform(expr)
    new_args = tuple(_rebuild(arg, transform) for arg in expr.args)
    if new_args == expr.args:
        return transform(expr)
    data = expr.model_dump(mode="python")
    data["args"] = new_args
    return type(expr).model_validate(data)


def substitute_symbols(expr: Expr, mapping: dict) -> Expr:
    """Replace every symbol reference according to the mapping.

    A mapping value of None means "keep the local symbol"; that is used
    for symbols whose canonical counterpart does not exist yet.
    """

    def transform(node: Expr) -> Expr:
        if node.op != "apply":
            return node
        if node.symbol_id not in mapping:
            return node
        target = mapping[node.symbol_id]
        if target is None:
            # the symbol keeps its own identity
            return node
        data = node.model_dump(mode="python")
        data["symbol_id"] = target
        return type(node).model_validate(data)

    return _rebuild(expr, transform)


def rename_variables(expr: Expr, renaming: dict) -> Expr:
    """Rename bound variables according to the mapping."""

    def transform(node: Expr) -> Expr:
        if node.op != "var":
            return node
        target = renaming.get(node.name)
        if target is None or target == node.name:
            return node
        data = node.model_dump(mode="python")
        data["name"] = target
        return type(node).model_validate(data)

    return _rebuild(expr, transform)


def variable_order(rule: Rule) -> list:
    """Every variable of a rule, in the order of its first appearance.

    The order is the order of the formula first and then of the other
    expressions, so that it is a pure function of the rule and not of a
    dictionary iteration order.  A declared binder that never occurs is
    appended at the end, so that two rules with the same binder names
    stay comparable.
    """
    out: list = []
    seen: set = set()

    def visit(expr: Optional[Expr]) -> None:
        if expr is None:
            return
        if expr.op == "var" and expr.name not in seen:
            seen.add(expr.name)
            out.append(expr.name)
        for arg in expr.args:
            visit(arg)

    visit(rule.formula)
    for expr in (rule.activation, rule.scope, rule.condition, rule.consequent):
        visit(expr)
    for expr in rule.exceptions:
        visit(expr)
    for binder in rule.binders:
        if binder.name not in seen:
            seen.add(binder.name)
            out.append(binder.name)
    return out


def alpha_normalize(rule: Rule) -> Rule:
    """Rename the binders of a rule to canonical names.

    Two rules that differ only in the names of their binders denote the
    same thing; alpha normalisation makes that visible in the hash so that
    the equivalence check does not report a spurious difference.
    """
    # The variables are renamed by their first appearance in the rule,
    # so that two rules that differ only in the names of their variables
    # become comparable.  A variable that occurs in the formula without
    # being a declared binder still takes part in the identity of the
    # rule.
    renaming = {}
    for name in variable_order(rule):
        renaming[name] = "v" + str(len(renaming))
    data = rule.model_dump(mode="python")
    data["formula"] = rename_variables(rule.formula, renaming)
    for field in ("activation", "scope", "condition", "consequent"):
        value = getattr(rule, field)
        if value is not None:
            data[field] = rename_variables(value, renaming)
    data["exceptions"] = tuple(rename_variables(e, renaming) for e in rule.exceptions)
    data["binders"] = tuple(
        Binder(
            name=renaming.get(b.name, b.name),
            type=b.type,
            domain=b.domain,
            concept_id=b.concept_id,
            evidence=b.evidence,
            quantification=b.quantification,
            referent=b.referent,
            role=b.role,
        )
        for b in rule.binders
    )
    return Rule.model_validate(data)


def apply_argument_mapping(expr: Expr, mapping: dict) -> Expr:
    """Reorder the arguments of an application according to a mapping.

    mapping maps the argument position of the *source* symbol to the
    argument position of the *target* symbol.  It is used when two symbols
    are equivalent but their parameters are declared in a different order.
    """
    if not mapping:
        return expr

    def transform(node: Expr) -> Expr:
        if node.op != "apply":
            return node
        if len(node.args) != len(mapping):
            return node
        new_args = [None] * len(node.args)
        for source_index, target_index in mapping.items():
            new_args[target_index] = node.args[source_index]
        if any(a is None for a in new_args):
            return node
        data = node.model_dump(mode="python")
        data["args"] = tuple(new_args)
        return type(node).model_validate(data)

    return _rebuild(expr, transform)


def rewrite_rule(rule: Rule, symbol_map: dict, argument_maps: Optional[dict] = None) -> Rule:
    """Rewrite one rule into the canonical symbol space.

    symbol_map maps a local symbol id to a canonical symbol id (or to None
    when the symbol stays local).  argument_maps maps a local symbol id to
    an argument permutation.
    """
    def rewrite_expr(expr: Expr) -> Expr:
        if argument_maps:
            expr = _apply_maps(expr, argument_maps)
        return substitute_symbols(expr, symbol_map)

    data = rule.model_dump(mode="python")
    data["formula"] = rewrite_expr(rule.formula)
    for field in ("activation", "scope", "condition", "consequent"):
        value = getattr(rule, field)
        if value is not None:
            data[field] = rewrite_expr(value)
    data["exceptions"] = tuple(rewrite_expr(expr) for expr in rule.exceptions)
    # The binder of a rule carries the concept it ranges over, and a
    # definition carries the symbol it defines: both are symbol
    # references and both have to follow the rewrite.
    data["binders"] = tuple(
        Binder(
            name=binder.name,
            type=binder.type,
            domain=binder.domain,
            concept_id=substituted_symbol(binder.concept_id, symbol_map),
            evidence=binder.evidence,
            quantification=binder.quantification,
            referent=binder.referent,
            role=substituted_symbol(binder.role, symbol_map),
        )
        for binder in rule.binders
    )
    if rule.defined_symbol:
        data["defined_symbol"] = substituted_symbol(rule.defined_symbol, symbol_map)
    return Rule.model_validate(data)


def _apply_maps(expr: Expr, argument_maps: dict) -> Expr:
    def transform(node: Expr) -> Expr:
        if node.op != "apply":
            return node
        mapping = argument_maps.get(node.symbol_id)
        if not mapping:
            return node
        return apply_argument_mapping(node, mapping)

    return _rebuild(expr, transform)


def substituted_symbol(symbol_id: Optional[str], symbol_map: dict) -> Optional[str]:
    """The canonical id of a symbol reference, or the local one.

    A mapping value of None means "this symbol keeps its own identity",
    exactly as in substitute_symbols.
    """
    if not symbol_id:
        return symbol_id
    target = symbol_map.get(symbol_id, symbol_id)
    return symbol_id if target is None else target


def rewrite_rules(rules: Iterable[Rule], symbol_map: dict, argument_maps: Optional[dict] = None) -> list:
    """Rewrite a whole rule base."""
    return [rewrite_rule(rule, symbol_map, argument_maps) for rule in rules]


def collect_symbols(expr: Expr, out: Optional[set] = None) -> set:
    """Every symbol id referenced by an expression."""
    if out is None:
        out = set()
    walk(expr, lambda node: out.add(node.symbol_id) if node.op == "apply" else None)
    return out


def collect_variables(expr: Expr, out: Optional[set] = None) -> set:
    """Every variable name used by an expression."""
    if out is None:
        out = set()
    walk(expr, lambda node: out.add(node.name) if node.op == "var" else None)
    return out


def rule_symbol_refs(rule: Rule) -> set:
    """Every symbol id a rule refers to.

    The symbols of the expressions are not the only references of a
    rule: a binder names the concept it ranges over, and a definition
    names the symbol it defines.  All of them are symbol references, and
    the rewrite has to follow every one of them.  A rule whose binder
    keeps a local concept id would talk about a concept that the shared
    library does not contain, and the two sides of a comparison would
    then talk about different objects.
    """
    out: set = set()
    for expr in rule.all_exprs():
        collect_symbols(expr, out)
    for binder in rule.binders:
        if binder.concept_id:
            out.add(binder.concept_id)
        if binder.role:
            out.add(binder.role)
    if rule.defined_symbol:
        out.add(rule.defined_symbol)
    return out


def _referent_key(referent: str) -> str:
    """The key of a named object: the text without its blanks."""
    return "".join(str(referent).split())


def case_key(
    rule: Rule,
    name: str,
    role: str = "",
) -> str:
    """The identity of the object a binder of a rule is bound to.

    The key is the concept the binder ranges over and the position of
    the binder among the binders of that concept.  Two binders of the
    same concept in the same rule are two objects; the same concept in
    two different rules is the same object.  The encoder and the
    relation probe use this one function, so the two of them can never
    bind the same object differently.

    The concept type and the business role are two layers: two objects
    of one type that play different roles are two actors of the case
    and do not share one object.  The role is part of the identity when
    the shared library knows it.

    A binder that names one particular object is a separate actor from
    the representative of the same type: the text does not say that
    the named object is the representative, so they are not forced to
    be one.  Two bindings that name the same object are one actor, and
    two bindings that name two different objects are two actors.
    """
    for binder in rule.binders:
        if binder.name != name:
            continue
        identity = role or binder.concept_id
        if not identity:
            return "name:" + name
        if binder.quantification == "definite" and binder.referent.strip():
            return "object:" + identity + "#named:" + _referent_key(binder.referent)
        ordinal = binding_ordinals(rule).get(name, 0)
        return "object:" + identity + "#rep:" + str(ordinal)
    return "name:" + name


def undetermined_binders(rule: Rule) -> list:
    """The binders whose referent the text does not determine.

    The identity of such an object is an open question: the comparison
    that depends on it cannot be decided, and it is reported as open
    instead of being decided by the solver.
    """
    return [
        binder
        for binder in rule.binders
        if binder.quantification == "undetermined"
        and binder.type.kind is ExprTypeKind.ENTITY_TYPE
    ]


def multiple_binders(rule: Rule) -> list:
    """The binders that speak of more than one object of their type.

    The single case model has one actor per concept and cannot carry
    them, so the rule that binds them is not admitted.
    """
    return [
        binder
        for binder in rule.binders
        if binder.quantification == "multiple"
        and binder.type.kind is ExprTypeKind.ENTITY_TYPE
    ]


def binder_role_keys(rule: Rule) -> dict:
    """The roles every binder of a rule plays.

    A role is the symbol a binder takes part in and the position it takes
    in it: "app:Send@0" is the first argument of the symbol Send.  A role
    does not depend on the name of the variable, on the order of the
    conjuncts of the formula and not on the id of the rule, so two
    independent formalisations of the same clause agree on the roles of
    the objects they bind.

    The position inside a conjunction is not a role: the order of the
    conjuncts of a formula is not a part of its meaning.  The position
    inside an application is a role, because it tells which argument of
    the symbol the object is.
    """
    roles: dict = {}

    def visit(expr: Optional[Expr], parent: str) -> None:
        if expr is None:
            return
        if expr.op == "var":
            roles.setdefault(expr.name, set()).add(parent)
            return
        for index, arg in enumerate(expr.args):
            if expr.op == "apply":
                atom = "app:" + expr.symbol_id + "@" + str(index)
            elif expr.op in ("and", "or"):
                atom = expr.op
            else:
                atom = expr.op + "@" + str(index)
            visit(arg, atom)

    for expr in rule.all_exprs():
        visit(expr, "root")
    return {name: tuple(sorted(atoms)) for name, atoms in roles.items()}


def binding_ordinals(rule: Rule) -> dict:
    """The binding identity of every binder of a rule.

    A binder that ranges over a concept is bound to an object of that
    concept.  Two binders of the same concept in the same rule are two
    mentions and therefore two referents: they need two different
    objects, and the solver must stay free to give them the same value
    unless the formula requires them to differ.

    The ordinal is the position of the binder among the binders of its
    concept, in the order of the roles the binders play.  The order of
    the conjuncts is not a part of the meaning of a formula, so the
    ordinal does not depend on it: two formalisations that state the
    same rule with the conjuncts in a different order bind the same
    objects to the same ordinals, and the comparison of the two versions
    compares the same objects and not two different ones.  The ordinal
    does not depend on the name of the variable, so an alpha renaming
    does not change it, and it does not depend on the id of the rule, so
    two independent formalisations of the same rule agree on it.  The
    same concept in two different rules keeps the ordinal zero, so the
    same object is shared across the rules.
    """
    roles = binder_role_keys(rule)
    groups: dict = {}
    for binder in rule.binders:
        concept = binder.concept_id or ("name:" + binder.name)
        groups.setdefault(concept, []).append(binder.name)
    out: dict = {}
    for names in groups.values():
        ordered = sorted(
            names,
            key=lambda name: (
                0 if roles.get(name) else 1,
                roles.get(name, ()),
                name,
            ),
        )
        for index, name in enumerate(ordered):
            out[name] = index
    return out


def clause_ids(rule: Rule) -> frozenset:
    """The clauses a rule was formalised from.

    A rule comes from one or more clauses of the source documents.  The
    clause is the unit in which an object is meaningful: the supplier
    of one clause is the supplier of that clause.
    """
    return frozenset(rule.item_ids or ("",))


def entity_identities(rules: Sequence[Rule]) -> dict:
    """The objects the rules bind, by identity.

    The identity of an object is the concept its binder ranges over
    together with the position of the binder among the binders of that
    concept.  Only the entity typed binders are objects of the case: a
    binder over a number or over a point in time is a value, and a value
    is not an object that two rules can share or not share.
    """
    out: dict = {}
    for rule in rules:
        ordinals = binding_ordinals(rule)
        for binder in rule.binders:
            if binder.type.kind is not ExprTypeKind.ENTITY_TYPE:
                continue
            if not binder.concept_id:
                continue
            key = (binder.concept_id, ordinals.get(binder.name, 0))
            out.setdefault(key, set()).add(rule.rule_id)
    return out


def cross_clause_actors(rules: Sequence[Rule]) -> dict:
    """The concepts that more than one clause binds.

    The single case model of the run has one object per concept, and
    two clauses that bind the same concept therefore speak about the
    same object.  The clauses themselves do not say that: the supplier
    of one clause and the supplier of another clause are not
    necessarily the same supplier.  A concept that more than one clause
    binds is an actor whose identity the model cannot decide, and a
    rule that binds it may not be used as a premise of a general
    conclusion.
    """
    clauses: dict = {}
    for rule in rules:
        for binder in rule.binders:
            if binder.type.kind is not ExprTypeKind.ENTITY_TYPE:
                continue
            if not binder.concept_id:
                continue
            clauses.setdefault(binder.concept_id, set()).update(clause_ids(rule))
    return {
        concept: sorted(values)
        for concept, values in clauses.items()
        if len(values) > 1
    }


def interchangeable_binders(rule: Rule) -> list:
    """The binders of a rule that the roles cannot tell apart.

    Two binders of the same concept that play the same role are
    interchangeable: the formula does not say which of them is the
    first one.  Only the order of the names would decide it, and a name
    is not part of the meaning of a rule: an alpha renaming would
    change the object that a binder stands for.  Such a rule has no
    binding identity and may not be compared with another version of
    the same clause.
    """
    roles = binder_role_keys(rule)
    groups: dict = {}
    for binder in rule.binders:
        if not binder.concept_id:
            continue
        groups.setdefault(binder.concept_id, []).append(binder.name)
    out: list = []
    for names in groups.values():
        if len(names) < 2:
            continue
        by_role: dict = {}
        for name in names:
            by_role.setdefault(roles.get(name, ()), []).append(name)
        for same in by_role.values():
            if len(same) > 1:
                out.extend(same)
    return sorted(out)
