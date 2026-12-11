"""V2 M3: the verification of the external targets against the whole domain.

For every external target the following is computed with the real solver:

    SAT(B)                            the background theory is consistent
    SAT(B and A_E)                    the target applies in the background
    SAT(B and I)                      the internal system is consistent
    SAT(B and I and A_E)              the applicable scenario survives I
    SAT(B and I and A_E and not K_E)  the requirement is not entailed
    SAT(B and I and A_E and K_E)      the requirement is contradicted

The applicability is decided twice and the two reasons are different:
"the external rule itself does not apply" (the background alone already
empties the activation) and "the internal rules exclude the applicable
scenario" (the activation holds in the background but not together with the
internal rules).  The first one makes the target inapplicable, the second
one is a finding about the internal system.

The internal constraints are the whole domain, not the rules that look
alike: the target is compared against every internal rule at once.  A
satisfiable violation query is a candidate gap, an unsatisfiable one means
that the requirement is entailed under the given model, and a satisfiable
contradiction query means that the internal system forbids what the
external rule requires -- a conflict, which is a different thing from a
gap.

Two properties are hard requirements of the contract:

* the requirement of the external target is never assumed.  The external
  rule is the object of the comparison, not an assumption of it; assuming
  it would make every gap disappear and would turn an inactive target
  into a counterexample;
* one rule that the solver fragment does not support never collapses the
  whole domain into a single result, and it never produces a clean
  "covered" verdict either: a domain that could not be encoded does not
  cover anything.

The reference is the semantic based automated reasoning of Zelkova
(FMCAD 2018): the comparison is a mathematical implication, and the
unknown case is kept.
"""
from __future__ import annotations
from typing import Optional, Sequence

import z3

from ..core.logic import Rule, norm_projection
from ..core.rewrite import rule_symbol_refs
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


def check_compliance(
    snapshot: KnowledgeSnapshot,
    *,
    solver: Z3Solver,
    artifact_dir=None,
    items: Optional[dict] = None,
) -> list:
    """Verify every external target against the whole internal domain.

    items is the frozen item list of the run: every item that produced no
    external target still gets a terminal status, so that a clause whose
    compilation failed never disappears from the reconciliation.
    """
    internal = list(snapshot.i_norms)
    external = list(snapshot.e_norms)
    results: list = []
    # The encoder carries the rules, so that the entity case variables
    # are shared by the concept of their binder, but it is never built
    # as a whole: one unsupported rule must not collapse the domain.
    encoder = Encoder(snapshot, rules=internal + external, name="compliance")
    internal_set = encoder.domain_constraints(internal, side="internal")
    external_set = encoder.domain_constraints(external, side="external")
    limitations = _limitations(internal_set, external_set, encoder)

    targets = [rule for rule in external if rule.kind is RuleKind.NORM]
    by_item: dict = {}
    for rule in targets:
        keys = rule.item_ids or ("",)
        for item_id in keys:
            by_item.setdefault(item_id, []).append(rule)

    for item_id in sorted(by_item):
        background, omitted_background = encoder.background_constraints(
            exclude_items=(item_id,) if item_id else ()
        )
        unsupported_background = [
            entry for entry in omitted_background if entry[2] == "unsupported"
        ]
        item_limitations = list(limitations)
        if unsupported_background:
            item_limitations.append(
                str(len(unsupported_background))
                + " background elements could not be encoded and are therefore not part "
                + "of the domain of this target: "
                + ", ".join(entry[0] for entry in unsupported_background[:10])
            )
        # The external axioms are the requirements that are being
        # checked.  They are not part of the domain: a requirement may
        # never be the premise that proves it.  Only the shared
        # background and the internal rules form the domain.
        external_axioms = [
            (label, term)
            for label, term in external_set.constraints
            if not label.startswith("rule:")
        ]
        if external_axioms:
            item_limitations.append(
                str(len(external_axioms))
                + " external facts, definitions or relations were not used as a "
                + "premise of the domain, because they belong to the requirement "
                + "that is being checked and not to the shared background: "
                + ", ".join(label for label, _ in external_axioms[:10])
            )
        background_session = solver.session(
            background, name="compliance-background:" + str(item_id)
        )
        domain_session = solver.session(
            list(background) + list(internal_set.constraints),
            name="compliance:" + str(item_id),
        )
        background_outcome = background_session.check(
            "compliance:" + str(item_id) + ":background"
        )
        internal_outcome = domain_session.check(
            "compliance:" + str(item_id) + ":internal"
        )
        for rule in by_item[item_id]:
            results.append(
                _check_target(
                    rule,
                    snapshot=snapshot,
                    encoder=encoder,
                    background_session=background_session,
                    domain_session=domain_session,
                    background=list(background),
                    internal=internal,
                    internal_set=internal_set,
                    background_outcome=background_outcome,
                    internal_outcome=internal_outcome,
                    solver=solver,
                    limitations=tuple(item_limitations),
                )
            )

    # The items of the frozen list that produced no target at all still
    # get a terminal status.
    for item_id, status in sorted((items or {}).items()):
        if item_id in by_item:
            continue
        disposition = "compilation_failed" if status == "failed" else "partial_compilation"
        note = (
            "the external clause of this item produced no target: the compilation "
            + ("failed" if status == "failed" else "was partial")
            + " ("
            + str(status)
            + ")"
        )
        results.append(
            CheckResult(
                query_id="cov:item:" + item_id,
                type="coverage",
                snapshot_hash=snapshot.hash(),
                status="unsupported",
                disposition=disposition,
                target_item_ids=(item_id,),
                solver_version=solver.version,
                phase="compliance",
                note=note,
            )
        )
    return results


def _relevant_internal_constraints(
    rule: Rule,
    internal: Sequence,
    internal_set,
) -> list:
    """The internal prohibitions that speak about the permitted action.

    A permission is restricted when the internal system forbids what the
    external rule permits.  Only a prohibition can forbid something, and
    only a prohibition that talks about the permitted action can forbid
    it: the rules about other duties do not narrow the permission.  A
    permission contributes no constraint at all, so it never appears
    here.

    The relevance is decided by the symbols the two rules share.  That is
    a necessary but not a sufficient condition for a conflict: the solver
    decides afterwards whether the two rules really contradict each
    other, and the answer of the solver is the one that counts.
    """
    by_rule = {entry.rule_id: entry for entry in internal}
    body_symbols = rule_symbol_refs(rule)
    out: list = []
    for label, term in internal_set.constraints:
        if not label.startswith("rule:"):
            continue
        entry = by_rule.get(label.partition(":")[2])
        if entry is None:
            continue
        if entry.kind is not RuleKind.NORM:
            continue
        if entry.modality is not Modality.PROHIBITION:
            # only a prohibition can forbid something.  The violation of
            # an obligation is not a prohibition: an obligation that the
            # permitted action breaks does not narrow the permission.
            continue
        if not (rule_symbol_refs(entry) & body_symbols):
            continue
        out.append((label, term))
    return out


def _check_target(
    rule: Rule,
    *,
    snapshot: KnowledgeSnapshot,
    encoder: Encoder,
    background_session,
    domain_session,
    background: Sequence = (),
    internal: Sequence = (),
    internal_set,
    background_outcome,
    internal_outcome,
    solver: Z3Solver,
    limitations: tuple = (),
) -> CheckResult:
    """Check one external target against the whole internal domain.

    The target is compared with every internal rule at once.  The
    requirement of the target is never assumed: the external rule is
    the object of the comparison, not an assumption of it.

    The applicability is decided twice, and the two reasons are
    different:

    * the background alone already empties the activation -- the target
      itself does not apply, and the target is reported as not
      applicable;
    * the activation holds in the background but not together with the
      internal rules -- the internal system excludes the applicable
      scenario, which is a finding about the internal system and not an
      absence of a rule.
    """
    query_id = "cov:" + rule.rule_id
    input_rule_ids = tuple(sorted(
        {rule.rule_id}
        | {label.partition(":")[2] for label in domain_session.assumptions}
    ))
    base = {
        "query_id": query_id,
        "type": "coverage",
        "snapshot_hash": snapshot.hash(),
        "target_rule_id": rule.rule_id,
        "target_item_ids": tuple(rule.item_ids),
        "solver_version": solver.version,
        "phase": "compliance",
        "all_input_rule_ids": input_rule_ids,
    }
    if background_outcome.status != STATUS_SAT:
        return CheckResult(
            **base,
            status=background_outcome.status,
            smt2_path=background_outcome.smt2_path,
            unsat_core=tuple(background_outcome.core),
            replay_status="replayed" if background_outcome.replayed else "not_attempted",
            disposition="inconsistent_background",
            note=(
                "the shared background theory is not satisfiable, so no conclusion "
                "can be drawn"
            ),
            limitations=limitations,
        )
    if internal_outcome.status != STATUS_SAT:
        return CheckResult(
            **base,
            status=internal_outcome.status,
            smt2_path=internal_outcome.smt2_path,
            unsat_core=tuple(internal_outcome.core),
            replay_status="replayed" if internal_outcome.replayed else "not_attempted",
            disposition="inconsistent_internal",
            note=(
                "the internal rule set is not satisfiable; the target cannot be "
                "judged against it"
            ),
            limitations=limitations,
        )
    try:
        guard, consequent = norm_projection(rule)
        activation = encoder.rule_expr(rule, guard)
        body = encoder.rule_expr(rule, consequent)
    except UnsupportedFragment as exc:
        return CheckResult(
            **base,
            status=STATUS_UNSUPPORTED,
            disposition="unsupported",
            note=(exc.reason + " " + exc.detail).strip(),
            limitations=limitations,
        )

    terms: dict = {}
    for label, term in internal_set.constraints:
        terms[label] = term
    terms[rule.rule_id + ":activation"] = activation
    terms[rule.rule_id + ":consequent"] = body

    # -- the applicability in the background alone ----------------------
    background_applicability = background_session.check(
        query_id + ":applicability:background",
        extra=[("activation:" + rule.rule_id, activation)],
        goal=activation,
        terms=terms,
    )
    if background_applicability.status == STATUS_UNSAT:
        return CheckResult(
            **base,
            status=STATUS_UNSAT,
            disposition="not_applicable",
            unsat_core=tuple(background_applicability.core),
            witness=Witness(
                assignments=dict(background_applicability.witness),
                described_facts=(
                    "the activation of the target is not satisfiable in the background",
                ),
            ).model_dump(mode="json"),
            replay_status="replayed" if background_applicability.replayed else "failed",
            smt2_path=background_applicability.smt2_path,
            solver_calls=1,
            timing_ms=background_applicability.timing_ms,
            note=(
                "the target can never be activated in the background, so it is not "
                "applicable"
            ),
            limitations=limitations,
        )
    if background_applicability.status != STATUS_SAT:
        return CheckResult(
            **base,
            status=background_applicability.status,
            smt2_path=background_applicability.smt2_path,
            disposition="unknown",
            solver_calls=1,
            timing_ms=background_applicability.timing_ms,
            note=(
                "the applicability of the target could not be decided: "
                + background_applicability.reason
            ),
            limitations=limitations,
        )

    # -- the applicability with the internal rules ----------------------
    domain_applicability = domain_session.check(
        query_id + ":applicability:domain",
        extra=[("activation:" + rule.rule_id, activation)],
        goal=activation,
        terms=terms,
    )
    if domain_applicability.status == STATUS_UNSAT:
        # The activation holds in the background but not together with
        # the internal rules: the internal system excludes the
        # applicable scenario.  That is a finding about the internal
        # system, not an absent rule.
        return CheckResult(
            **base,
            status=STATUS_UNSAT,
            disposition="excluded_by_internal",
            unsat_core=tuple(domain_applicability.core),
            replay_status="replayed" if domain_applicability.replayed else "failed",
            smt2_path=domain_applicability.smt2_path,
            solver_calls=2,
            timing_ms=(
                background_applicability.timing_ms + domain_applicability.timing_ms
            ),
            note=(
                "the target applies in the background, but the internal rules exclude "
                "every applicable scenario"
            ),
            limitations=limitations,
        )
    if domain_applicability.status != STATUS_SAT:
        return CheckResult(
            **base,
            status=domain_applicability.status,
            smt2_path=domain_applicability.smt2_path,
            disposition="unknown",
            solver_calls=2,
            timing_ms=(
                background_applicability.timing_ms + domain_applicability.timing_ms
            ),
            note=(
                "the applicability of the target in the domain could not be decided: "
                + domain_applicability.reason
            ),
            limitations=limitations,
        )

    extra = [("activation:" + rule.rule_id, activation)]
    timing = background_applicability.timing_ms + domain_applicability.timing_ms

    # -- a permission is not a requirement ------------------------------
    if rule.modality is Modality.PERMISSION:
        # A permission protects a right.  One allowed scenario is not a
        # proof that the right is protected: the right is restricted
        # when the internal system forbids what the external rule
        # permits.  Only the internal prohibitions that speak about the
        # permitted action can forbid it; the rules about other duties
        # do not narrow the permission.
        relevant = _relevant_internal_constraints(rule, internal, internal_set)
        if not relevant:
            # No prohibition of the internal system speaks about the
            # permitted action.  That is not a proof that the right is
            # protected: the internal system may forbid it in words that
            # the shared symbol space does not link to the permitted
            # action.  The permission therefore stays undecided.
            return CheckResult(
                **base,
                status=STATUS_UNKNOWN,
                disposition="permission_unverified",
                replay_status="not_attempted",
                solver_calls=2,
                timing_ms=timing,
                note=(
                    "no internal prohibition speaks about the permitted action, so "
                    "the internal system can neither be shown to forbid it nor to "
                    "carry it over: the permission stays unverified"
                ),
                limitations=limitations,
            )
        conjunction = z3.And(*[term for _, term in relevant])
        permission_session = solver.session(
            list(background), name="compliance-permission:" + query_id
        )
        excluded = permission_session.check(
            query_id + ":permission-excluded",
            extra=extra + [("permission:body", body)],
            goal=z3.Not(conjunction),
            terms=terms,
        )
        timing += excluded.timing_ms
        if excluded.status == STATUS_SAT:
            return CheckResult(
                **base,
                status=STATUS_SAT,
                disposition="permission_restricted",
                witness=Witness(
                    assignments=dict(excluded.witness),
                    described_facts=(
                        "the permitted action can still hold in a scenario that the "
                        "internal rules exclude",
                    ),
                ).model_dump(mode="json"),
                replay_status="replayed" if excluded.replayed else "failed",
                smt2_path=excluded.smt2_path,
                solver_calls=3,
                timing_ms=timing,
                note=(
                    "the permitted action and a behaviour that the internal system "
                    "forbids hold together in one scenario; this is a candidate "
                    "finding and not a business verdict"
                ),
                limitations=limitations,
            )
        if excluded.status == STATUS_UNSAT:
            return CheckResult(
                **base,
                status=STATUS_UNSAT,
                disposition="permission_respected",
                unsat_core=tuple(excluded.core),
                replay_status="replayed" if excluded.replayed else "failed",
                smt2_path=excluded.smt2_path,
                solver_calls=3,
                timing_ms=timing,
                note=(
                    "no scenario exists in which the permitted action and a forbidden "
                    "behaviour of the internal system hold together: every scenario "
                    "the external rule permits stays possible under the internal "
                    "system"
                ),
                limitations=limitations,
            )
        return CheckResult(
            **base,
            status=excluded.status,
            smt2_path=excluded.smt2_path,
            disposition="unknown",
            solver_calls=3,
            timing_ms=timing,
            note="the solver could not decide the permission: " + excluded.reason,
            limitations=limitations,
        )

    # -- the prohibition and the obligation -----------------------------
    if rule.modality is Modality.PROHIBITION:
        # the body of a prohibition is the prohibited behaviour itself
        violation_goal = body
        conflict_goal = z3.Not(body)
    else:
        violation_goal = z3.Not(body)
        conflict_goal = body

    conflict = domain_session.check(
        query_id + ":conflict",
        extra=extra,
        goal=conflict_goal,
        terms=terms,
    )
    timing += conflict.timing_ms
    if conflict.status == STATUS_UNSAT:
        return CheckResult(
            **base,
            status=STATUS_UNSAT,
            disposition="conflict",
            unsat_core=tuple(conflict.core),
            replay_status="replayed" if conflict.replayed else "failed",
            smt2_path=conflict.smt2_path,
            solver_calls=4,
            timing_ms=timing,
            note="the internal rules make the requirement of the target impossible",
            limitations=limitations,
        )
    if conflict.status != STATUS_SAT:
        return CheckResult(
            **base,
            status=conflict.status,
            smt2_path=conflict.smt2_path,
            disposition="unknown",
            solver_calls=4,
            timing_ms=timing,
            note="the solver could not decide the conflict: " + conflict.reason,
            limitations=limitations,
        )

    violation = domain_session.check(
        query_id + ":violation",
        extra=extra,
        goal=violation_goal,
        terms=terms,
    )
    timing += violation.timing_ms
    if violation.status == STATUS_SAT:
        support = _support_rules(violation.terms, rule.rule_id)
        return CheckResult(
            **base,
            status=STATUS_SAT,
            disposition="gap_candidate",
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
            smt2_path=violation.smt2_path,
            solver_calls=5,
            timing_ms=timing,
            note=(
                "a model exists in which the activated target is not entailed by the "
                "internal rules"
            ),
            limitations=limitations,
        )
    if violation.status != STATUS_UNSAT:
        return CheckResult(
            **base,
            status=violation.status,
            smt2_path=violation.smt2_path,
            disposition="unknown",
            solver_calls=5,
            timing_ms=timing,
            note="the solver could not decide the requirement: " + violation.reason,
            limitations=limitations,
        )
    return CheckResult(
        **base,
        status=STATUS_UNSAT,
        disposition="covered",
        unsat_core=tuple(violation.core),
        replay_status="replayed" if violation.replayed else "failed",
        smt2_path=violation.smt2_path,
        solver_calls=5,
        timing_ms=timing,
        note="the internal rules entail the external requirement under the given model",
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


def _limitations(internal_set, external_set, encoder: Encoder) -> list:
    """The limitations of the encoded domain."""
    out: list = []
    if internal_set.omitted:
        out.append(
            str(len(internal_set.omitted))
            + " internal rules could not be encoded and are therefore not part of the "
            + "solver domain: "
            + ", ".join(rule_id for rule_id, _ in internal_set.omitted[:10])
        )
    if external_set.omitted:
        out.append(
            str(len(external_set.omitted))
            + " external rules could not be encoded: "
            + ", ".join(rule_id for rule_id, _ in external_set.omitted[:10])
        )
    out.extend(encoder.limitations)
    return out
