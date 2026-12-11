"""V2 M3: the verification of the external targets against the whole domain.

For every external target the following is computed with the real solver:

    SAT(B)                      the background theory is consistent
    SAT(B and I)                the internal system is consistent
    SAT(B and I and A_E)        the target is applicable in a non-empty way
    SAT(B and I and A_E and not K_E)   the requirement is not entailed
    SAT(B and I and A_E and K_E)       the requirement is contradicted

The internal constraints are the whole domain, not the rules that look
alike: the target is compared against every internal rule at once.  A
satisfiable violation query is a candidate gap, an unsatisfiable one means
that the requirement is entailed under the given model, and a satisfiable
contradiction query means that the internal system forbids what the
external rule requires -- a conflict, which is a different thing from a
gap.

A violation query that is satisfiable only because the target can never be
activated is not a gap: the applicability query is checked first, and an
empty applicability is reported as such.

Two properties are hard requirements of the contract:

* the requirement of the external target is never assumed.  The external
  rule is the object of the comparison, not an assumption of it; assuming
  it would make every gap disappear and would turn an inactive target
  into a counterexample;
* one rule that the solver fragment does not support never collapses the
  whole domain into a single result.  Every rule is encoded on its own,
  and the ones that cannot be encoded are recorded with their reason and
  reported as a limitation of the results that depend on them.

The reference is the semantic based automated reasoning of Zelkova
(FMCAD 2018): the comparison is a mathematical implication, and the
unknown case is kept.
"""
from __future__ import annotations

from typing import Optional, Sequence

from ..core.logic import Rule
from ..core.records import CheckResult, KnowledgeSnapshot, Witness
from ..core.types import Modality, RuleKind
from .encode import Encoder, UnsupportedFragment
from .solver import (
    STATUS_SAT,
    STATUS_UNSAT,
    STATUS_UNSUPPORTED,
    STATUS_UNKNOWN,
    Z3Solver,
)


def _symbols_of(rule: Rule) -> set:
    from ..core.rewrite import collect_symbols

    out: set = set()
    for expr in rule.all_exprs():
        collect_symbols(expr, out)
    return out


def check_compliance(
    snapshot: KnowledgeSnapshot,
    *,
    solver: Z3Solver,
    artifact_dir=None,
) -> list:
    """Verify every external target against the whole internal domain."""
    internal = [rule for rule in snapshot.i_norms if rule.kind is RuleKind.NORM]
    external = [rule for rule in snapshot.e_norms if rule.kind is RuleKind.NORM]
    results: list = []
    # The encoder carries the rules, so that the entity case variables
    # are shared by the position of the symbol, but it is never built as
    # a whole: one unsupported rule must not collapse the domain.
    encoder = Encoder(snapshot, rules=list(internal) + list(external), name="compliance")
    internal_constraints, omitted_internal = _internal_constraints(internal, encoder)
    background, omitted_background = _background_constraints(snapshot, encoder)
    limitations = _limitations(omitted_internal, omitted_background)
    background_session = solver.session(background, name="compliance-background")
    background_status = background_session.check("compliance:background")
    shared = list(background) + list(internal_constraints)
    session = solver.session(shared, name="compliance")
    internal_status = session.check("compliance:internal")
    internal_terms = _rule_terms(internal, encoder)
    for rule in external:
        results.append(
            _check_target(
                rule,
                snapshot,
                encoder,
                session,
                internal_terms,
                background_status.status,
                internal_status.status,
                solver,
                limitations,
            )
        )
    return results


def _internal_constraints(internal: Sequence, encoder: Encoder) -> tuple:
    """Encode every internal rule; the ones that fail are recorded.

    A rule that cannot be encoded is never silently dropped: it is
    reported with its reason, and the results that depend on the whole
    domain carry the fact as a limitation.
    """
    out = []
    omitted: list = []
    for rule in internal:
        try:
            term = encoder.rule_constraint(rule)
        except UnsupportedFragment as exc:
            omitted.append((rule.rule_id, (exc.reason + " " + exc.detail).strip()))
            continue
        if term is None:
            # a permission constrains nothing
            continue
        out.append(("rule:" + rule.rule_id, term))
    return out, omitted


def _background_constraints(snapshot: KnowledgeSnapshot, encoder: Encoder) -> tuple:
    out = []
    omitted: list = []
    for fact in snapshot.b_facts:
        try:
            out.append(("fact:" + fact.id, encoder.encode(fact.expr)))
        except UnsupportedFragment as exc:
            omitted.append((fact.id, (exc.reason + " " + exc.detail).strip()))
            continue
    for relation in snapshot.validated_relations():
        try:
            out.append(("relation:" + relation.id, encoder._relation_constraint(relation)))
        except UnsupportedFragment as exc:
            omitted.append((relation.id, (exc.reason + " " + exc.detail).strip()))
            continue
    return out, omitted


def _limitations(omitted_internal: Sequence, omitted_background: Sequence) -> tuple:
    out: list = []
    if omitted_internal:
        out.append(
            str(len(omitted_internal))
            + " internal rules could not be encoded and are therefore not part of the "
            + "solver domain: "
            + ", ".join(rule_id for rule_id, _ in omitted_internal[:10])
        )
    if omitted_background:
        out.append(
            str(len(omitted_background))
            + " background facts or relations could not be encoded: "
            + ", ".join(item_id for item_id, _ in omitted_background[:10])
        )
    return tuple(out)


def _rule_terms(rules: Sequence, encoder: Encoder) -> dict:
    terms: dict = {}
    for rule in rules:
        for label, expr in (
            ("activation", rule.activation),
            ("consequent", rule.consequent),
        ):
            if expr is None:
                continue
            try:
                terms[rule.rule_id + ":" + label] = encoder.encode(expr)
            except UnsupportedFragment:
                continue
    return terms


def _check_target(
    rule: Rule,
    snapshot: KnowledgeSnapshot,
    encoder: Encoder,
    session,
    internal_terms: dict,
    background_status: str,
    internal_status: str,
    solver: Z3Solver,
    limitations: tuple = (),
) -> CheckResult:
    query_id = "cov:" + rule.rule_id
    base = {
        "query_id": query_id,
        "type": "coverage",
        "snapshot_hash": snapshot.hash(),
        "target_rule_id": rule.rule_id,
        "target_item_ids": tuple(rule.item_ids),
        "solver_version": solver.version,
        "phase": "compliance",
    }
    if background_status != STATUS_SAT:
        return CheckResult(
            **base,
            status=background_status,
            disposition="inconsistent_background",
            note="the shared background theory is not satisfiable, so no conclusion can be drawn",
            limitations=limitations,
        )
    if internal_status != STATUS_SAT:
        return CheckResult(
            **base,
            status=internal_status,
            disposition="inconsistent_internal",
            note="the internal rule set is not satisfiable; the target cannot be judged against it",
            limitations=limitations,
        )
    try:
        activation = encoder.encode(rule.activation)
        consequent = encoder.encode(rule.consequent)
    except UnsupportedFragment as exc:
        return CheckResult(
            **base,
            status="unsupported",
            disposition="unsupported",
            note=exc.reason + " " + exc.detail,
            limitations=limitations,
        )
    terms = dict(internal_terms)
    terms[rule.rule_id + ":activation"] = activation
    terms[rule.rule_id + ":consequent"] = consequent
    import z3

    # The activation of the target is the only assumption of the queries.
    # The requirement of the target is never asserted: it is the object
    # of the comparison.
    extra = [("activation:" + rule.rule_id, activation)]
    applicability = session.check(
        query_id + ":applicability",
        extra=extra,
        goal=activation,
        terms=terms,
    )
    if applicability.status == STATUS_UNSAT:
        return CheckResult(
            **base,
            status="unsat",
            disposition="not_applicable",
            all_input_rule_ids=(rule.rule_id,),
            witness=Witness(
                assignments=dict(applicability.witness),
                described_facts=("the activation of the target is not satisfiable",),
            ).model_dump(mode="json"),
            replay_status="replayed" if applicability.replayed else "failed",
            solver_calls=1,
            timing_ms=applicability.timing_ms,
            note="the target can never be activated in the model, so it is not applicable",
            limitations=limitations,
        )
    if applicability.status not in (STATUS_SAT,):
        return CheckResult(
            **base,
            status=applicability.status,
            disposition="unknown",
            all_input_rule_ids=(rule.rule_id,),
            solver_calls=1,
            timing_ms=applicability.timing_ms,
            note="the applicability of the target could not be decided: " + applicability.reason,
            limitations=limitations,
        )
    modality = rule.modality
    if modality is Modality.PERMISSION:
        # A permission is not a requirement.  The internal system must
        # not forbid what the external rule permits: the query asks
        # whether the permitted action can still hold in a model of the
        # internal system.  A satisfiable answer means the permission is
        # respected; an unsatisfiable one means that the internal system
        # forbids it, which is a difference of its own kind and never an
        # obligation gap.
        permitted = session.check(
            query_id + ":permitted",
            extra=extra,
            goal=consequent,
            terms=terms,
        )
        if permitted.status == STATUS_SAT:
            return CheckResult(
                **base,
                status="sat",
                disposition="permission_respected",
                all_input_rule_ids=(rule.rule_id,),
                witness=Witness(
                    assignments=dict(permitted.witness),
                    described_facts=(
                        "the permitted action can still hold in a model of the internal system",
                    ),
                ).model_dump(mode="json"),
                replay_status="replayed" if permitted.replayed else "failed",
                solver_calls=2,
                timing_ms=applicability.timing_ms + permitted.timing_ms,
                note="the internal system does not forbid what the external rule permits",
                limitations=limitations,
            )
        if permitted.status == STATUS_UNSAT:
            return CheckResult(
                **base,
                status="unsat",
                disposition="permission_restricted",
                all_input_rule_ids=(rule.rule_id,),
                replay_status="replayed" if permitted.replayed else "failed",
                solver_calls=2,
                timing_ms=applicability.timing_ms + permitted.timing_ms,
                note=(
                    "the internal system forbids what the external rule permits; "
                    "this is a difference of its own kind and not an obligation gap"
                ),
                limitations=limitations,
            )
        return CheckResult(
            **base,
            status=permitted.status,
            disposition="unknown",
            all_input_rule_ids=(rule.rule_id,),
            solver_calls=2,
            timing_ms=applicability.timing_ms + permitted.timing_ms,
            note="the solver could not decide the permission: " + permitted.reason,
            limitations=limitations,
        )
    if modality is Modality.PROHIBITION:
        violation_goal = consequent
        conflict_goal = z3.Not(consequent)
    else:
        violation_goal = z3.Not(consequent)
        conflict_goal = consequent
    # The conflict is decided first: when the internal rules make
    # the requirement of the target impossible, the difference is a
    # conflict and not a missing rule, and the two dispositions must not
    # be confused.
    conflict = session.check(
        query_id + ":conflict",
        extra=extra,
        goal=conflict_goal,
        terms=terms,
    )
    if conflict.status == STATUS_UNSAT:
        return CheckResult(
            **base,
            status="unsat",
            disposition="conflict",
            all_input_rule_ids=(rule.rule_id,),
            unsat_core=tuple(conflict.core),
            replay_status="replayed" if conflict.replayed else "failed",
            solver_calls=2,
            timing_ms=applicability.timing_ms + conflict.timing_ms,
            note="the internal rules make the requirement of the target impossible",
            limitations=limitations,
        )
    if conflict.status != STATUS_SAT:
        return CheckResult(
            **base,
            status=conflict.status,
            disposition="unknown",
            all_input_rule_ids=(rule.rule_id,),
            solver_calls=2,
            timing_ms=applicability.timing_ms + conflict.timing_ms,
            note="the solver could not decide the conflict: " + conflict.reason,
            limitations=limitations,
        )
    violation = session.check(
        query_id + ":violation",
        extra=extra,
        goal=violation_goal,
        terms=terms,
    )
    solver_calls = 3
    timing = applicability.timing_ms + violation.timing_ms + conflict.timing_ms
    if violation.status == STATUS_SAT:
        support = _support_rules(violation.terms, rule.rule_id)
        return CheckResult(
            **base,
            status="sat",
            disposition="gap_candidate",
            all_input_rule_ids=(rule.rule_id,),
            witness=Witness(
                assignments=dict(violation.witness),
                described_facts=tuple(
                    label + "=" + str(value)
                    for label, value in sorted(violation.terms.items())
                    if label.startswith(rule.rule_id)
                ),
                support_rule_ids=tuple(support),
            ).model_dump(mode="json"),
            replay_status="replayed" if violation.replayed else "failed",
            solver_calls=solver_calls,
            timing_ms=timing,
            note="a model exists in which the activated target is not entailed by the internal rules",
            limitations=limitations,
        )
    if violation.status != STATUS_UNSAT:
        return CheckResult(
            **base,
            status=violation.status,
            disposition="unknown",
            all_input_rule_ids=(rule.rule_id,),
            solver_calls=solver_calls,
            timing_ms=timing,
            note="the solver could not decide the requirement: " + violation.reason,
            limitations=limitations,
        )
    disposition = "covered"
    note = "the internal rules entail the external requirement under the given model"
    if modality is Modality.PERMISSION:
        disposition = "permission_respected"
        note = "the internal rules do not forbid what the external rule permits"
    return CheckResult(
        **base,
        status="unsat",
        disposition=disposition,
        all_input_rule_ids=(rule.rule_id,),
        replay_status="replayed" if violation.replayed else "failed",
        solver_calls=solver_calls,
        timing_ms=timing,
        note=note,
        limitations=limitations,
    )


def _support_rules(terms: dict, target_rule_id: str) -> list:
    """The internal rules that are in force in the counterexample."""
    support = []
    for label, value in terms.items():
        if not label.endswith(":consequent"):
            continue
        rule_id = label[: -len(":consequent")]
        if rule_id == target_rule_id:
            continue
        if value is True and terms.get(rule_id + ":activation") is True:
            support.append(rule_id)
    return sorted(support)
