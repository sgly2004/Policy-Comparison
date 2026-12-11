"""V2 M2: where the definitional formula of a symbol comes from.

A symbol carries its definitional formula in one of three places:

* on the concept itself, in the attribute "definition_formula";
* in the definition rules of the bundles, keyed by the local symbol id
  (the rule states the symbol it defines in "defined_symbol");
* in the canonical snapshot, in the definitions list, keyed by the
  canonical symbol id.

The lookup never guesses.  When no definitional formula can be found
for a symbol, the caller records an explicit "unknown" with the reason:
the absence of a formula is never read as an equivalence.
"""
from __future__ import annotations

from typing import Optional, Sequence

from ..core.logic import Expr
from .relations import DefinitionSpec


def symbol_id_of(concept) -> str:
    """The id of a symbol, whatever its class.

    A canonical concept carries "id", a local concept carries
    "local_id"; both are the identity of the symbol.
    """
    for attribute in ("id", "local_id"):
        value = getattr(concept, attribute, None)
        if value:
            return str(value)
    return ""


def definition_formula_of(concept, snapshot=None) -> Optional[Expr]:
    """The definitional formula of a concept, if it has one.

    None means "this symbol has no definitional formula".  It never means
    "this symbol is equivalent to another one".
    """
    formula = getattr(concept, "definition_formula", None)
    if formula is not None:
        return formula
    if snapshot is None:
        return None
    symbol_id = symbol_id_of(concept)
    if not symbol_id:
        return None
    for definition in getattr(snapshot, "definitions", ()) or ():
        if getattr(definition, "symbol_id", "") == symbol_id:
            return definition.formula
    return None


def defined_symbol_of(rule) -> Optional[str]:
    """The symbol a definition rule defines.

    The explicit rule.defined_symbol wins: it is what the model stated,
    and a composite definition ("Major(x) <-> Procurement(x) and
    Amount(x) > 1000000") mentions more than one symbol, so it can never
    be recovered from the shape of the formula.

    When the rule does not state it, the symbol is derived from the
    defining side of the formula: the side that mentions exactly one
    symbol, when that symbol does not occur on the other side.  The
    derivation never invents a symbol: when it is not unique, the
    definition is reported as unresolved instead of being dropped.
    """
    if rule.defined_symbol:
        return rule.defined_symbol
    from ..core.rewrite import collect_symbols

    formula = rule.formula
    if formula.op == "implies" and len(formula.args) == 2:
        left, right = formula.args
        left_symbols = collect_symbols(left, set())
        right_symbols = collect_symbols(right, set())
        if len(left_symbols) == 1 and not (left_symbols & right_symbols):
            return next(iter(left_symbols))
        if len(right_symbols) == 1 and not (left_symbols & right_symbols):
            return next(iter(right_symbols))
        return None
    symbols = collect_symbols(formula, set())
    if len(symbols) == 1:
        return next(iter(symbols))
    return None


def definition_specs_of(bundles: Sequence, *, role: str = "") -> dict:
    """The definition specs of the local symbols, from the definition rules."""
    from ..core.types import RuleKind

    specs: dict = {}
    for bundle in bundles:
        if role and bundle.role != role:
            continue
        for rule in bundle.rules:
            if rule.kind is not RuleKind.DEFINITION:
                continue
            symbol = defined_symbol_of(rule)
            if symbol is None or symbol in specs:
                continue
            specs[symbol] = DefinitionSpec(
                symbol_id=symbol,
                formula=rule.formula,
                direction=rule.definition_direction or "equivalent",
                scope=rule.scope_text,
                binders=rule.binders,
                source_refs=rule.source_refs,
                local_id=symbol,
                item_id=rule.item_ids[0] if rule.item_ids else "",
                rule_id=rule.rule_id,
            )
    return specs


def spec_of(
    concept, specs: Optional[dict] = None, snapshot=None
) -> Optional[DefinitionSpec]:
    """The definition spec of a concept, from wherever it can be found.

    The specs of the run come first (they carry the local ids), then the
    attribute of the concept, then the definitions of the snapshot.
    None means "there is no definitional formula"; the caller has to
    record that as an unknown, never as an equivalence.
    """
    symbol_id = symbol_id_of(concept)
    if specs:
        spec = specs.get(symbol_id)
        if spec is not None:
            return spec
    formula = definition_formula_of(concept, snapshot)
    if formula is None:
        return None
    direction = "equivalent"
    binders: tuple = ()
    scope = ""
    source_refs: tuple = ()
    item_id = ""
    if snapshot is not None:
        for definition in getattr(snapshot, "definitions", ()) or ():
            if getattr(definition, "symbol_id", "") == symbol_id:
                direction = getattr(definition, "direction", "equivalent")
                binders = tuple(getattr(definition, "binders", ()) or ())
                scope = getattr(definition, "scope", "")
                source_refs = tuple(getattr(definition, "source_refs", ()) or ())
                item_id = getattr(definition, "item_id", "")
                break
    return DefinitionSpec(
        symbol_id=symbol_id,
        formula=formula,
        direction=direction,
        scope=scope,
        binders=binders,
        source_refs=source_refs,
        local_id=symbol_id,
        item_id=item_id,
    )
