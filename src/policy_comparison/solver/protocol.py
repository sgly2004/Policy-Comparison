"""Backend agnostic implementation of the Doc/02 compare protocol (M4).

This module owns the *semantics*; the backends own the *decisions*.  It
turns one external target plus the relevant internal rules and background
facts into a list of named checks, hands them to a backend, and maps the
answers back onto the multi-dimensional disposition vocabulary of Doc/02.

The five protocol steps of Doc/02 are implemented as named checks:

  background                  SAT(B)
  target_active               SAT(B and A_i)
  internal_consistent         SAT(B and I)
  target_internal_consistent  SAT(B and I and A_i)
  counterexample              SAT(B and I and A_i and not R_i)

plus the explicit conflict and permission checks of step 5 and the scope
checks that distinguish a gap from a strengthening.
"""
from __future__ import annotations

import abc
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

from policy_comparison.builder import and_, implies, lit, not_
from policy_comparison.hashing import content_hash, snapshot_hash
from policy_comparison.schemas import (
    Applicability,
    CheckResult,
    CoverageVerdict,
    Disposition,
    EvidenceRef,
    Expr,
    Fact,
    InterpretationStatus,
    ModelBounds,
    Modality,
    Norm,
    RegistrySnapshot,
    SolverStatus,
    Side,
    Unresolved,
    Witness,
)

from .ir import IR_VERSION, UnsupportedFragment, action_key
from .background import BackgroundIR, compile_background

@dataclass(frozen=True)
class SolverQuery:
    """One external target, the internal rules and the background facts."""

    query_id: str
    target: Norm
    rules: Tuple[Norm, ...] = ()
    facts: Tuple[Fact, ...] = ()
    snapshot: Optional[RegistrySnapshot] = None
    #: finite bounds of the numeric slots, used by the bounded backends
    bounds: ModelBounds = field(default_factory=ModelBounds)
    #: True when the background covers the whole domain of the target.
    #: Doc/02: the world is not closed by default, so an unreachable
    #: activation only yields not_applicable when the background is
    #: declared complete.
    background_complete: bool = False
    #: ids of background facts that are known to be required but absent
    missing_facts: Tuple[str, ...] = ()
    slice_complete: bool = False
    protective_permission: bool = False
    mandatory_transposition: bool = False
    carrier_set_complete: bool = False
    verified_priority_refs: Tuple[str, ...] = ()
    rational_scales: dict[str, int] = field(default_factory=dict)
    aligned_model_slots: Tuple[str, ...] = ()
    #: the compiled background theory B (Issue #4 / R3-01).
    #: when it is None the background is compiled from the snapshot on demand.
    background: Optional[BackgroundIR] = None
    timeout_ms: int = 10000
    ir_version: str = IR_VERSION

    def canonical(self) -> dict:
        """The canonical form used for the query hash."""
        return {
            "query_id": self.query_id,
            "target": self.target.model_dump(mode="json"),
            "rules": [r.model_dump(mode="json") for r in self.rules],
            "facts": [f.model_dump(mode="json") for f in self.facts],
            "bounds": self.bounds.model_dump(mode="json"),
            "background_complete": self.background_complete,
            "missing_facts": list(self.missing_facts),
            "snapshot_hash": snapshot_hash(self.snapshot) if self.snapshot else None,
            "timeout_ms": self.timeout_ms,
            "slice_complete": self.slice_complete,
            "protective_permission": self.protective_permission,
            "mandatory_transposition": self.mandatory_transposition,
            "carrier_set_complete": self.carrier_set_complete,
            "verified_priority_refs": list(self.verified_priority_refs),
            "rational_scales": self.rational_scales,
            "aligned_model_slots": list(self.aligned_model_slots),
            "background_hash": _background_of(self).hash,
            "ir_version": self.ir_version,
        }

    @property
    def query_hash(self) -> str:
        return content_hash(self.canonical())


@dataclass(frozen=True)
class Assumption:
    """One named assumption: a background fact or an internal rule."""

    aid: str
    kind: str
    expr: Expr


@dataclass(frozen=True)
class SubSpec:
    """One concrete satisfiability question of a check."""

    assumptions: Tuple[str, ...]
    goal: Expr


@dataclass(frozen=True)
class CheckSpec:
    """A named check, possibly made of several sub-questions."""

    name: str
    subs: Tuple[SubSpec, ...]
    primary: bool = False


@dataclass
class CheckOutcome:
    """The answer of one check for one backend."""

    name: str
    status: str  # sat | unsat | unknown | unsupported | skipped | error
    reason: str = ""
    witness: Dict[str, object] = field(default_factory=dict)
    core: Tuple[str, ...] = ()
    core_replayed: bool = False
    witness_replayed: bool = False
    timing_ms: float = 0.0
    artifacts: Dict[str, str] = field(default_factory=dict)
    diagnostics: Tuple[str, ...] = ()
    sub_results: Tuple[dict, ...] = ()


@dataclass
class SolverRun:
    """Everything one backend produced for one query."""

    backend: str
    version: str
    checks: Dict[str, CheckOutcome] = field(default_factory=dict)
    timing_ms: float = 0.0
    diagnostics: Tuple[str, ...] = ()


class SolverBackend(abc.ABC):
    """Interface every M4 backend implements."""

    name: str = "abstract"
    version: str = "unknown"

    @abc.abstractmethod
    def run(
        self,
        query: SolverQuery,
        specs: Sequence[CheckSpec],
    ) -> SolverRun:
        """Decide every check of the query."""


# ------------------------------------------------------------- semantics


def _bool_lit(value: bool) -> Expr:
    from policy_comparison.schemas import BOOL_TYPE

    return lit(value, BOOL_TYPE)


TRUE = _bool_lit(True)
FALSE = _bool_lit(False)


def activation_expr(norm: Norm) -> Expr:
    """active = scope and condition and no effective exception.

    Doc/02: an exception is effective when its condition holds; when it
    carries an authorisation, only an authorised exception is effective.
    """
    evidence = norm.evidence
    terms = []
    if norm.scope is not None:
        terms.append(norm.scope)
    if norm.condition is not None:
        terms.append(norm.condition)
    for exc in norm.exceptions:
        if exc.authorization is not None:
            terms.append(not_(and_(exc.condition, exc.authorization), evidence=evidence))
        else:
            terms.append(not_(exc.condition, evidence=evidence))
    if not terms:
        return TRUE
    return and_(*terms, evidence=evidence)


def requirement_expr(norm: Norm) -> Expr:
    """The requirement R of a rule: what the world must satisfy.

    A prohibition requires the negation of its consequent; every other
    modality requires its consequent.
    """
    if norm.modality is Modality.PROHIBITION:
        return not_(norm.consequent, evidence=norm.evidence)
    return norm.consequent


def rule_constraint_expr(norm: Norm) -> Expr:
    """The constraint an internal rule contributes to I.

    A permission does not constrain the world (Doc/02): it is stored
    independently and only participates in the conflict checks.
    """
    if norm.modality is Modality.PERMISSION:
        return TRUE
    activation = activation_expr(norm)
    consequent = norm.consequent
    if norm.modality is Modality.PROHIBITION:
        consequent = not_(consequent, evidence=norm.evidence)
    return implies(activation, consequent, evidence=norm.evidence)


def _modality_class(modality: Modality) -> str:
    if modality in (Modality.OBLIGATION, Modality.CONSTITUTIVE):
        return "require"
    if modality is Modality.PROHIBITION:
        return "forbid"
    return "permit"


def _same_action(norm: Norm, other: Norm) -> bool:
    return action_key(norm, norm.consequent) == action_key(other, other.consequent)

def conjuncts(expr: Expr):
    if expr.op == "and":
        for child in expr.args:
            yield from conjuncts(child)
    else:
        yield expr


def matched_rules(query: SolverQuery) -> list:
    """Internal rules that carry the same action as the target.

    Only rules of the same modality class qualify: an internal obligation
    does not "cover" an external prohibition.
    """
    out = []
    for rule in query.rules:
        if _modality_class(rule.modality) != _modality_class(query.target.modality):
            continue
        if not _same_action(query.target, rule) and not (
            _modality_class(rule.modality) == "require"
            and action_key(query.target, query.target.consequent)
            in {action_key(rule, part) for part in conjuncts(rule.consequent)}
        ):
            continue
        out.append(rule)
    return out


def conflicting_rules(query: SolverQuery) -> list:
    """Internal rules that forbid what the target requires or vice versa."""
    out = []
    for rule in query.rules:
        if not _same_action(query.target, rule):
            continue
        if _modality_class(rule.modality) == _modality_class(query.target.modality):
            continue
        if _modality_class(rule.modality) == "permit":
            continue
        out.append(rule)
    return out


def permission_rules(query: SolverQuery) -> list:
    return [r for r in query.rules if r.modality is Modality.PERMISSION]


def prohibition_rules(query: SolverQuery) -> list:
    return [r for r in query.rules if r.modality is Modality.PROHIBITION]


def build_specs(query: SolverQuery) -> list:
    """Turn one query into the named checks of the Doc/02 protocol."""
    target = query.target
    facts = admitted_facts(query)
    rules = query.rules
    if target.side is not Side.EXTERNAL or any(rule.side is not Side.INTERNAL for rule in rules):
        raise UnsupportedFragment("expected an external target and internal rules")
    if len({r.rule_id for r in (target, *rules)}) != len(rules) + 1:
        raise UnsupportedFragment("duplicate rule id in query")
    if len({f.id for f in query.facts}) != len(query.facts):
        raise UnsupportedFragment("duplicate fact id in query")
    if query.timeout_ms <= 0:
        raise UnsupportedFragment("solver timeout must be positive")

    fact_ids = tuple(f"fact:{f.id}" for f in facts)
    background = _background_of(query)
    background_ids = tuple(axiom.id for axiom in background.axioms)
    # Every question below is asked over B, so the background assumptions (the
    # validated registry relations) belong to every one of them.
    assumption_ids = fact_ids + background_ids
    rule_ids = tuple(f"rule:{r.rule_id}" for r in rules)
    activation = activation_expr(target)
    requirement = requirement_expr(target)
    evidence = target.evidence

    specs = []

    specs.append(CheckSpec("background", (SubSpec(assumption_ids, TRUE),)))
    specs.append(CheckSpec("target_active", (SubSpec(assumption_ids, activation),)))
    specs.append(
        CheckSpec(
            "internal_consistent",
            (SubSpec(assumption_ids + rule_ids, TRUE),),
        )
    )
    specs.append(
        CheckSpec(
            "target_internal_consistent",
            (SubSpec(assumption_ids + rule_ids, activation),),
        )
    )

    is_permission = target.modality is Modality.PERMISSION

    if not is_permission:
        specs.append(
            CheckSpec(
                "counterexample",
                (SubSpec(assumption_ids + rule_ids, and_(activation, not_(requirement), evidence=evidence)),),
                primary=True,
            )
        )
        if target.modality in (Modality.OBLIGATION, Modality.CONSTITUTIVE):
            if requirement.op == "and":
                for index, atom in enumerate(conjuncts(requirement)):
                    goal = and_(activation, not_(atom), evidence=evidence)
                    specs.append(CheckSpec(f"atom_{index}", (SubSpec(assumption_ids + rule_ids, goal),)))

    # step 5: explicit conflicts
    conflict_subs = []
    for rule in (() if is_permission else conflicting_rules(query)):
        goal = and_(
            activation,
            activation_expr(rule),
            not_(requirement),
            evidence=evidence,
        )
        conflict_subs.append(SubSpec(assumption_ids + rule_ids, goal))
    if not conflict_subs:
        conflict_subs.append(SubSpec(assumption_ids + rule_ids, FALSE))
    specs.append(CheckSpec("conflict", tuple(conflict_subs)))

    # step 5: permissions
    permission_subs = []
    for perm in permission_rules(query):
        for proh in prohibition_rules(query):
            if not _same_action(perm, proh):
                continue
            goal = and_(activation_expr(perm), activation_expr(proh), evidence=evidence)
            permission_subs.append(SubSpec(assumption_ids + rule_ids, goal))
    if not is_permission:
        for perm in permission_rules(query):
            if not _same_action(target, perm):
                continue
            goal = and_(
                activation,
                activation_expr(perm),
                perm.consequent,
                not_(requirement),
                evidence=evidence,
            )
            permission_subs.append(SubSpec(assumption_ids + rule_ids, goal))
    if target.modality is Modality.PERMISSION and query.protective_permission:
        for proh in prohibition_rules(query):
            if not _same_action(target, proh):
                continue
            goal = and_(activation, activation_expr(proh), evidence=evidence)
            permission_subs.append(SubSpec(assumption_ids + rule_ids, goal))
    if not permission_subs:
        permission_subs.append(SubSpec(assumption_ids + rule_ids, FALSE))
    specs.append(CheckSpec("permission_conflict", tuple(permission_subs)))

    # scope and strength checks (only well defined for a single match)
    matches = matched_rules(query)
    if not is_permission and len(matches) == 1:
        match = matches[0]
        match_activation = activation_expr(match)
        # what the matched rule demands once it is active: the consequent
        # for an obligation, its negation for a prohibition
        match_requirement = requirement_expr(match)
        entails = and_(
            activation,
            match_activation,
            match_requirement,
            not_(requirement),
            evidence=evidence,
        )
        specs.append(
            CheckSpec(
                "internal_entails_target",
                (SubSpec(assumption_ids + rule_ids, entails),),
            )
        )
        stricter = and_(
            activation,
            match_activation,
            requirement,
            not_(match_requirement),
            evidence=evidence,
        )
        specs.append(
            CheckSpec(
                "content_stricter",
                (SubSpec(assumption_ids, stricter),),
            )
        )
        specs.append(
            CheckSpec(
                "target_scope_subset",
                (SubSpec(assumption_ids + rule_ids, and_(activation, not_(match_activation), evidence=evidence)),),
            )
        )
        specs.append(
            CheckSpec(
                "internal_scope_subset",
                (SubSpec(assumption_ids + rule_ids, and_(match_activation, not_(activation), evidence=evidence)),),
            )
        )

    return specs


# ------------------------------------------------------------ classifying

_STATUS_TO_SOLVER = {
    "sat": SolverStatus.SAT,
    "unsat": SolverStatus.UNSAT,
    "unknown": SolverStatus.UNKNOWN,
    "unsupported": SolverStatus.UNSUPPORTED,
    "timeout": SolverStatus.TIMEOUT,
    "error": SolverStatus.ERROR,
    "skipped": SolverStatus.UNKNOWN,
}

def _background_of(query: SolverQuery) -> BackgroundIR:
    """The background theory B of a query.

    The background is compiled once per query and reused by every backend and
    by the protocol itself, so that the Z3 backend, the Lean backend and the
    independent oracle cannot disagree about what the background says.
    """
    if query.background is not None:
        return query.background
    return compile_background(
        query.snapshot, query.facts, (query.target, *query.rules)
    )


def admitted_facts(query: SolverQuery) -> tuple[Fact, ...]:
    return tuple(fact for fact in query.facts if fact.status is InterpretationStatus.VALIDATED)


def _semantic_unresolved(query: SolverQuery) -> list:
    """Unresolved semantics that stop the result from being a certification."""
    out = []
    participating_names: set[str] = set()
    reused_names: set[str] = set()
    for norm in (query.target,) + tuple(query.rules):
        names = {binder.name for binder in norm.binders}
        reused_names.update(participating_names & names)
        participating_names.update(names)
        for item in norm.unresolved:
            out.append(
                Unresolved(
                    id=f"{norm.rule_id}:{item.id}",
                    reason=item.reason,
                    span=item.span,
                    detail=item.detail,
                )
            )
        if norm.interpretation_status.value in (
            "unresolved",
            "rejected",
            "deprecated",
        ):
            out.append(
                Unresolved(
                    id=f"{norm.rule_id}:status",
                    reason=(
                        f"rule {norm.rule_id} is not validated "
                        f"({norm.interpretation_status.value})"
                    ),
                )
            )
        unresolved_priorities = set(norm.priority_refs).difference(query.verified_priority_refs)
        if unresolved_priorities:
            out.append(Unresolved(
                id=f"{norm.rule_id}:priority",
                reason=f"unverified rule priorities: {', '.join(sorted(unresolved_priorities))}",
            ))
        for exc in norm.exceptions:
            if set(exc.covers_rule_ids).difference({norm.rule_id}):
                out.append(Unresolved(
                    id=f"{norm.rule_id}:{exc.id}:coverage",
                    reason="cross-rule exception has not been normalized into the affected rule",
                ))
    for name in sorted(reused_names.difference(query.aligned_model_slots)):
        out.append(Unresolved(id=f"binding:{name}", reason=f"cross-rule binding {name!r} is unverified"))
    for fact in query.facts:
        if fact.status is not InterpretationStatus.VALIDATED:
            out.append(Unresolved(id=f"fact:{fact.id}", reason="background fact is unvalidated"))
    for item in _background_of(query).unresolved:
        out.append(item)
    for fid in query.missing_facts:
        out.append(
            Unresolved(
                id=f"missing:{fid}",
                reason=f"background fact {fid} is required but absent",
            )
        )
    return out


def _semantic_diagnostics(query: SolverQuery) -> list:
    """Notes about rules that are usable but not yet reviewed.

    A candidate rule is well formed and can be decided; it is only recorded
    so that the caller knows the result is not backed by a reviewed rule.
    """
    notes = []
    for norm in (query.target,) + tuple(query.rules):
        if norm.interpretation_status.value == "candidate":
            notes.append(f"rule {norm.rule_id} is still a candidate")
    return notes


def carrier_gap_of(query: SolverQuery) -> Optional[str]:
    """The carrier the external rule names but no internal rule carries."""
    carrier = query.target.carrier
    if (
        carrier is None or not carrier.concept_id or not carrier.evidence
        or not query.mandatory_transposition or not query.carrier_set_complete
    ):
        return None
    carried = {
        r.carrier.concept_id
        for r in query.rules
        if r.carrier is not None and r.carrier.concept_id
    }
    if carrier.concept_id in carried:
        return None
    return carrier.concept_id


def classify(query: SolverQuery, run: SolverRun) -> dict:
    """Map the check outcomes onto the Doc/02 disposition vocabulary.

    The mapping is deterministic and never compresses the result into a
    binary judgement: a query can be a gap, a conflict, a strengthening,
    an omission candidate and unknown at the same time; the fields below
    keep the dimensions apart.
    """
    checks = run.checks

    def status(name: str) -> str:
        outcome = checks.get(name)
        return outcome.status if outcome is not None else "unknown"

    relevant = [o for o in checks.values() if o.status != "skipped"]
    unsupported = [o for o in relevant if o.status == "unsupported"]
    errors = [o for o in relevant if o.status == "error"]

    disposition = Disposition.UNKNOWN
    applicability = "unknown"
    reason = ""
    diagnostics = list(run.diagnostics) + _semantic_diagnostics(query)

    for outcome in unsupported:
        diagnostics.append(f"unsupported check {outcome.name}: {outcome.reason}")
    for outcome in errors:
        diagnostics.append(f"error check {outcome.name}: {outcome.reason}")

    if unsupported:
        disposition = Disposition.UNSUPPORTED
        reason = "the query contains a fragment outside the supported fragment"
    elif errors:
        disposition = Disposition.UNKNOWN
        reason = "the backend reported an error"
    elif status("background") == "unsat":
        disposition = Disposition.INCONSISTENT
        reason = "the background facts B are not satisfiable"
    elif status("target_active") == "unsat":
        if query.background_complete and not query.missing_facts:
            disposition = Disposition.NOT_APPLICABLE
            applicability = "not_applicable"
            reason = "the activation of the target is unreachable inside a complete background"
        else:
            disposition = Disposition.UNKNOWN
            applicability = "unknown"
            reason = (
                "the activation of the target is unreachable, but the background "
                "is not complete, so not_applicable cannot be concluded"
            )
    elif status("internal_consistent") == "unsat":
        disposition = Disposition.INCONSISTENT
        reason = "the internal rules are not satisfiable among themselves"
    elif any(status(name) not in ("sat", "unsat") for name in
             ("background", "target_active", "internal_consistent", "target_internal_consistent")):
        reason = "at least one prerequisite consistency check is unresolved"
    elif status("target_internal_consistent") == "unsat":
        reason = "the internal rules prevent target activation; coverage would be vacuous"
    elif status("conflict") == "sat":
        disposition = Disposition.EXPLICIT_CONFLICT_CANDIDATE
        reason = "an internal rule and the external target conflict on the same action"
    elif status("permission_conflict") == "sat":
        disposition = Disposition.EXPLICIT_CONFLICT_CANDIDATE
        reason = "an explicit permission contradicts an applicable prohibition"
    else:
        counter = status("counterexample")
        if counter == "unsat":
            disposition = Disposition.COVERED_IN_MODEL
            reason = "the internal rules imply the requirement of the target"
        elif counter == "sat":
            disposition = Disposition.MODEL_GAP
            reason = "there is a model that satisfies the internal rules but violates the target"
        elif counter == "skipped":
            disposition = Disposition.UNKNOWN
            reason = "the target is a permission: it does not assert a coverage requirement"
        else:
            disposition = Disposition.UNKNOWN
            reason = "the backend did not decide the counterexample question"

    # a strengthening is a dimension of its own: the internal rules imply
    # the requirement and ask for more than the external rule does.
    strengthened = (
        status("internal_entails_target") == "unsat"
        and status("target_scope_subset") == "unsat"
        and (
            status("content_stricter") == "sat"
            or status("internal_scope_subset") == "sat"
        )
    )
    if strengthened and disposition is Disposition.COVERED_IN_MODEL:
        disposition = Disposition.STRENGTHENED_IN_MODEL
        reason = (
            "the internal rules imply the requirement, cover every case the "
            "target covers and ask for more than the target does"
        )

    gap = carrier_gap_of(query)
    if gap is not None and disposition in (Disposition.COVERED_IN_MODEL, Disposition.MODEL_GAP):
        disposition = Disposition.OMISSION_CANDIDATE
        reason = (
            "the mandatory carrier named by the external rule is absent from the complete carrier set"
        )

    unresolved = _semantic_unresolved(query)
    if not query.slice_complete:
        unresolved.append(Unresolved(id="slice:completeness", reason="slice completeness is unproven"))
    if unresolved and disposition is not Disposition.UNSUPPORTED:
        diagnostics.append(
            "unresolved semantics prevent a certification of the overall result"
        )
        disposition = Disposition.UNKNOWN
        reason = reason + " (unresolved semantics: the result is conditional)"

    if status("target_active") == "sat" and applicability == "unknown":
        applicability = "applicable"

    return {
        "disposition": disposition,
        "applicability": applicability,
        "reason": reason,
        "carrier_gap": gap,
        "strengthened": strengthened,
        "unresolved": unresolved,
        "diagnostics": tuple(diagnostics),
    }


def _primary_check(specs: Sequence[CheckSpec]) -> Optional[str]:
    for spec in specs:
        if spec.primary:
            return spec.name
    names = {spec.name for spec in specs}
    if "counterexample" in names:
        return "counterexample"
    if "permission_conflict" in names:
        return "permission_conflict"
    return None


def compare(query: SolverQuery, backend: SolverBackend) -> CheckResult:
    """Decide one target with one backend."""
    result, _ = compare_with_run(query, backend)
    return result


def compare_with_run(query: SolverQuery, backend: SolverBackend) -> tuple[CheckResult, SolverRun]:
    """Return the disposition together with every underlying check and artifact."""
    started = time.perf_counter()
    try:
        specs = build_specs(query)
    except UnsupportedFragment as exc:
        result = CheckResult(
            target_id=query.target.rule_id,
            snapshot_hash=snapshot_hash(query.snapshot) if query.snapshot else "",
            scope=query.target.scope,
            model_bounds=query.bounds,
            applicability=Applicability(status="unknown", reason=exc.reason),
            satisfiable_baseline=False,
            coverage=CoverageVerdict(disposition=Disposition.UNSUPPORTED),
            disposition=Disposition.UNSUPPORTED,
            solver_status=SolverStatus.UNSUPPORTED,
            unresolved=_semantic_unresolved(query),
            provenance=query.target.evidence,
            query_hash=query.query_hash,
            ir_version=query.ir_version,
            solver_version=backend.version,
            timeout_seconds=query.timeout_ms / 1000.0,
            timing_ms=(time.perf_counter() - started) * 1000.0,
            diagnostics=(exc.reason,),
        )
        return result, SolverRun(backend=backend.name, version=backend.version, diagnostics=(exc.reason,))

    run = backend.run(query, specs)
    verdict = classify(query, run)

    primary = _primary_check(specs)
    primary_outcome = run.checks.get(primary) if primary else None
    solver_status = _STATUS_TO_SOLVER.get(
        primary_outcome.status if primary_outcome else "unknown",
        SolverStatus.UNKNOWN,
    )

    counter = run.checks.get("counterexample")
    witness = None
    if counter is not None and counter.status == "sat" and counter.witness_replayed:
        witness = Witness(
            assignments=dict(counter.witness),
            described_facts=counter.diagnostics,
            support_rule_ids=tuple(r.rule_id for r in matched_rules(query)),
            provenance=query.target.evidence,
        )

    supported = tuple(
        name.removeprefix("rule:")
        for name in (counter.core if counter and counter.status == "unsat" else ())
        if name.startswith("rule:")
    )
    proof_outcome = primary_outcome
    if verdict["disposition"] is Disposition.INCONSISTENT:
        proof_outcome = next((run.checks.get(name) for name in ("background", "internal_consistent")
                              if run.checks.get(name) and run.checks[name].status == "unsat"), None)
    proof_ref = next(iter(proof_outcome.artifacts.values()), None) if proof_outcome else None

    permission_conflict = None
    perm = run.checks.get("permission_conflict")
    if perm is not None and perm.status == "sat":
        permission_conflict = perm.reason or "an explicit permission conflicts with a prohibition"

    baseline = run.checks.get("internal_consistent")
    result = CheckResult(
        target_id=query.target.rule_id,
        snapshot_hash=snapshot_hash(query.snapshot) if query.snapshot else "",
        scope=query.target.scope,
        model_bounds=query.bounds,
        applicability=Applicability(
            status=verdict["applicability"],
            reason=verdict["reason"],
        ),
        satisfiable_baseline=(baseline is not None and baseline.status == "sat"),
        coverage=CoverageVerdict(
            disposition=verdict["disposition"],
            supported_by=supported,
            gap_detail=None,
        ),
        permission_conflict=permission_conflict,
        carrier_gap=verdict["carrier_gap"],
        disposition=verdict["disposition"],
        solver_status=solver_status,
        witness=witness,
        support_rule_ids=supported,
        unresolved=tuple(verdict["unresolved"]),
        provenance=query.target.evidence,
        proof_ref=proof_ref,
        query_hash=query.query_hash,
        ir_version=query.ir_version,
        solver_version=run.version or backend.version,
        timeout_seconds=query.timeout_ms / 1000.0,
        timing_ms=(time.perf_counter() - started) * 1000.0,
        diagnostics=tuple(verdict["diagnostics"]),
    )
    return result, run
