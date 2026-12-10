"""Shared IR utilities for the M4 solver backends.

Both backends must decide *the same* semantics, so everything that
*describes* the semantics lives here and is shared; everything that
*decides* it (the encoding and the decision procedure) is a separate
implementation in z3_backend and lean_backend.

Conventions fixed here (see Doc/实现说明-M4.md for the rationale):

* Slot identity.  Every atomic proposition (apply of a boolean concept)
  and every numeric term (apply of a numeric concept, or a numeric binder)
  is a *slot*.  Two occurrences of the same structural term denote the same
  slot, hence the same proposition.  The structural key is computed from the
  IR alone, never from solver internals, so the two backends and any
  independent re-encoding agree on the naming.
* Case variables.  A binder name denotes one case variable inside a query;
  rules that mention the same binder name therefore talk about the same
  object.  Doc/02 warns that identical names do not *guarantee* identity:
  the compiler is responsible for emitting correct binder names, and the
  assumption is recorded in the implementation notes.
* Enums.  An enum value is its index in the enum domain of its declared
  type.  Both backends use the same mapping, so a comparison of two enum
  values is an integer comparison in both.
* Entity identity.  A comparison of two entity-typed terms is only
  decidable when the two terms are structurally identical (reflexivity);
  anything else is not decidable and is reported as unsupported.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

from policy_comparison.schemas import (
    Expr,
    ExprTypeKind,
    Fact,
    Modality,
    Norm,
    RegistrySnapshot,
    Side,
)
from policy_comparison.validation import validate_norm, validate_snapshot

#: Version of the IR contract the backends were written against.
IR_VERSION = "pc-ir/1"

#: Types that are carried as a numeric slot.
NUMERIC_KINDS = (
    ExprTypeKind.INT,
    ExprTypeKind.RATIONAL,
    ExprTypeKind.DURATION,
    ExprTypeKind.TIME_POINT,
)


class UnsupportedFragment(Exception):
    """Raised when a fragment falls outside the supported solver fragment.

    The backends translate this into SolverStatus.UNSUPPORTED; it must
    never be turned into a weaker verdict.
    """

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


# ---------------------------------------------------------------- rendering


def render_term(expr: Expr) -> str:
    """A deterministic structural rendering of an IR expression.

    Only the IR is used, so the rendering is stable across processes and
    across backends.  It is the identity of a slot.
    """
    op = expr.op
    if op == "literal":
        if expr.type.kind is ExprTypeKind.ENUM:
            return f"lit#enum:{expr.value}"
        if expr.type.kind is ExprTypeKind.TIME_POINT:
            return f"lit#time:{expr.value}"
        return f"lit:{expr.value!r}"
    if op == "var":
        return f"var:{expr.name}"
    if op == "apply":
        inner = ",".join(render_term(a) for a in expr.args)
        return f"app:{expr.symbol_id}({inner})"
    return f"{op}(" + ",".join(render_term(a) for a in expr.args) + ")"


def action_key(norm: Norm, expr: Expr) -> str:
    """Structural key of a norm action with the variables positionalised.

    Two rules talk about the *same* action when their consequents have the
    same concept and the same argument positions, independently of the
    names the individual rules gave to their binders.
    """
    index = {b.name: i for i, b in enumerate(norm.binders)}
    return _render_positional(expr, index)


def _render_positional(expr: Expr, index: dict[str, int]) -> str:
    op = expr.op
    if op == "literal":
        if expr.type.kind is ExprTypeKind.ENUM:
            return f"lit#enum:{expr.value}"
        if expr.type.kind is ExprTypeKind.TIME_POINT:
            return f"lit#time:{expr.value}"
        return f"lit:{expr.value!r}"
    if op == "var":
        return f"v{index.get(expr.name, -1)}"
    if op == "apply":
        inner = ",".join(_render_positional(a, index) for a in expr.args)
        return f"app:{expr.symbol_id}({inner})"
    return f"{op}(" + ",".join(_render_positional(a, index) for a in expr.args) + ")"


def enum_index(domain: Sequence[str], value: str) -> int:
    """Index of a value inside a finite enum domain."""
    try:
        return list(domain).index(value)
    except ValueError as exc:  # pragma: no cover - guarded by the type check
        raise UnsupportedFragment(
            f"enum value {value!r} is not part of its declared domain"
        ) from exc


# ------------------------------------------------------------------- slots


@dataclass(frozen=True)
class SlotTable:
    """The propositional and numeric slots of one query.

    bits and nums are the structural keys in slot order; the index maps
    give the position of a key.  The same table is used by both backends,
    so a model produced by one can be replayed in the other.
    """

    bits: tuple[str, ...] = ()
    nums: tuple[str, ...] = ()
    bit_index: dict[str, int] = field(default_factory=dict)
    num_index: dict[str, int] = field(default_factory=dict)
    #: enum domain of every enum-typed slot (None for plain numerics)
    enum_domains: dict[str, tuple[str, ...]] = field(default_factory=dict)
    rational_slots: frozenset[str] = frozenset()

    @property
    def bit_count(self) -> int:
        return len(self.bits)

    @property
    def num_count(self) -> int:
        return len(self.nums)


def _slot_kind(expr: Expr) -> str:
    if expr.type.kind is ExprTypeKind.BOOL:
        return "bit"
    if expr.type.kind is ExprTypeKind.ENUM:
        return "num"
    if expr.type.kind in NUMERIC_KINDS:
        return "num"
    if expr.type.kind is ExprTypeKind.ENTITY_TYPE:
        return "entity"
    raise UnsupportedFragment(
        f"unsupported expression type {expr.type.kind.value}"
    )


def collect_slots(
    norms: Sequence[Norm],
    facts: Sequence[Fact] = (),
    extra: Sequence[Expr] = (),
) -> SlotTable:
    """Collect the propositional and numeric slots of a query.

    The traversal order is fixed (target first, then rules, then facts,
    then the extra expressions, which carry the background axioms; scope,
    condition, consequent, exceptions inside a norm) so that the slot
    numbering is reproducible.
    """
    bits: list[str] = []
    nums: list[str] = []
    enum_domains: dict[str, tuple[str, ...]] = {}
    seen: dict[str, object] = {}
    rational_slots: set[str] = set()

    def register(expr: Expr) -> None:
        kind = _slot_kind(expr)
        if kind == "entity":
            return
        key = render_term(expr)
        if key in seen:
            if seen[key] != expr.type:
                raise UnsupportedFragment(f"slot {key!r} has conflicting types")
            return
        seen[key] = expr.type
        if kind == "bit":
            bits.append(key)
        else:
            nums.append(key)
            if expr.type.kind is ExprTypeKind.ENUM and expr.type.domain:
                enum_domains[key] = tuple(expr.type.domain)
            if expr.type.kind is ExprTypeKind.RATIONAL:
                rational_slots.add(key)

    def walk(expr: Expr) -> None:
        kind = _slot_kind(expr)
        if kind in ("bit", "num") and expr.op in ("var", "apply"):
            register(expr)
        for arg in getattr(expr, "args", ()):
            walk(arg)

    for norm in norms:
        for expr in norm.all_exprs():
            walk(expr)
    for fact in facts:
        walk(fact.expr)
    for expr in extra:
        walk(expr)

    return SlotTable(
        bits=tuple(bits),
        nums=tuple(nums),
        bit_index={k: i for i, k in enumerate(bits)},
        num_index={k: i for i, k in enumerate(nums)},
        enum_domains=enum_domains,
        rational_slots=frozenset(rational_slots),
    )


def binder_domains(norms: Sequence[Norm]) -> dict[str, tuple[str, ...]]:
    """Enum domain of every enum-typed binder of a query."""
    domains: dict[str, tuple[str, ...]] = {}
    for norm in norms:
        for binder in norm.binders:
            if binder.type.kind is not ExprTypeKind.ENUM:
                continue
            domain = tuple(binder.domain) if binder.domain else tuple(
                binder.type.domain or ()
            )
            if not domain:
                raise UnsupportedFragment(
                    f"enum binder {binder.name!r} has no finite domain"
                )
            previous = domains.get(binder.name)
            if previous is not None and previous != domain:
                raise UnsupportedFragment(
                    f"enum binder {binder.name!r} has conflicting domains"
                )
            domains[binder.name] = domain
    return domains


# -------------------------------------------------------------- type gate


def type_gate(
    norms: Sequence[Norm],
    facts: Sequence[Fact] = (),
    snapshot: Optional[RegistrySnapshot] = None,
) -> Optional[str]:
    """Run the repository type checker; return a reason when it fails.

    Doc/02: encoding happens *after* the type check passes.  A rule that
    does not type check is not silently weakened -- it makes the whole
    query unsupported.
    """
    if snapshot is None:
        return "a registry snapshot is required to type check the query"
    report = validate_snapshot(snapshot)
    if not report.ok:
        codes = ",".join(sorted({i.code.value for i in report.issues}))
        return f"snapshot does not validate ({codes})"
    for norm in norms:
        if norm.consequent.type.kind is not ExprTypeKind.BOOL:
            return f"norm {norm.rule_id} does not have a Boolean consequent"
        report = validate_norm(norm, snapshot)
        if not report.ok:
            codes = ",".join(sorted({i.code.value for i in report.issues}))
            return f"norm {norm.rule_id} does not type check ({codes})"
    binders = {binder.name: binder for norm in norms for binder in norm.binders}
    target_sources = set(norms[0].item_ids)
    for fact in facts:
        evidence = (*fact.evidence, *fact.expr.evidence)
        if any(ref is None for ref in evidence):
            return f"fact {fact.id} has malformed provenance"
        if any(ref.item_id in target_sources for ref in evidence):
            return f"fact {fact.id} relies on the target external item"
        fact_norm = Norm(
            rule_id=fact.id, item_ids=(fact.id,), side=Side.INTERNAL,
            binders=tuple(binders.values()), modality=Modality.OBLIGATION,
            consequent=fact.expr, evidence=evidence,
        )
        report = validate_norm(fact_norm, snapshot)
        if not report.ok:
            codes = ",".join(sorted({i.code.value for i in report.issues}))
            return f"fact {fact.id} does not type check ({codes})"
    return None


def entity_comparisons_are_reflexive(expr: Expr) -> bool:
    """True when every entity comparison in the expression is reflexive."""
    if expr.op in ("eq", "lt", "le", "gt", "ge"):
        if expr.args[0].type.kind is ExprTypeKind.ENTITY_TYPE:
            return render_term(expr.args[0]) == render_term(expr.args[1])
    return all(entity_comparisons_are_reflexive(a) for a in getattr(expr, "args", ()))
