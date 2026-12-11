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

The scope of a regulation is not one of the targets.  A clause that
states which objects a regulation applies to is a declaration about the
regulation itself: the internal rules do not have to restate it, and
asking them to entails it would ask them to repeat the applicability
declaration of the external regulation.  Such a clause is therefore not
an independent goal.  It is the condition under which the other
obligations of the same regulation take effect, and it is assumed as
that condition -- never as the requirement that is being checked.

A scope statement of the internal side is a different thing: it is a
rule of the internal system, it stays in the internal domain, and the
external obligations are checked against it there.  Whether the internal
scope carries the external scope over is a question of its own, and it is
not asked here.

Which clause is that declaration is decided by what the clause is about
and not by the shape of its formula.  The applicability declaration is
the statement in which the regulation itself is the subject: "this
specification applies to the projects of the first class".  A clause
about another particular object is a different thing, however
constitutive it is and however particular its object: "the company is a
wholly owned subsidiary of the group" is a fact about the company and
"the general manager's office meeting is the decision body of the
company" is a definition of that body.  Neither of them states the
applicability of the regulation, and neither of them is treated as one.

The applicability of a target is decided in the same way.  Where the
objects of the scope and the objects of the target are one actor of the
case model, the scope restricts the target and the restriction is
decided with the solver.  Where they are two actors, the scope cannot
say anything about this target: the applicability of the target with
respect to the scope of the regulation is an open question.  It then
stays open, and no verdict is produced that would rest on an
applicability nobody established -- neither "not applicable" nor
"covered" nor "a gap".

The reference is the semantic based automated reasoning of Zelkova
(FMCAD 2018): the comparison is a mathematical implication, and the
unknown case is kept.
"""
from __future__ import annotations
from typing import Optional, Sequence

import z3

from ..core.logic import Expr, Rule, norm_projection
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


#: The designations a regulation uses for itself in its own text.  The
#: applicability declaration is the statement in which the regulation is
#: the subject, and the regulation names itself when it does so.  The
#: list is a property of the drafting convention of the source language
#: and not of a business domain: it names no organisation, no project and
#: no amount.  "本公司", "本单位" and "本部门" are deliberately not in
#: it: they are objects of the regulation and not the regulation.
REGULATION_DESIGNATIONS = (
    "本规范",
    "本标准",
    "本规程",
    "本规则",
    "本细则",
    "本办法",
    "本规定",
    "本制度",
    "本条例",
    "本章程",
    "本守则",
    "本指引",
    "本导则",
    "本方案",
    "本手册",
    "本文件",
    "本通知",
)


def _mentions_variable(expr: Expr, names: set) -> bool:
    """Whether the expression speaks about one of the named objects."""
    if expr.op == "var":
        return expr.name in names
    return any(_mentions_variable(arg, names) for arg in expr.args)


def _regulation_subject(rule: Rule) -> Optional[str]:
    """The binder that stands for the regulation the clause comes from.

    The applicability declaration of a regulation is the statement in
    which the regulation is the subject: "this specification applies to
    the projects of the first class".  The subject is therefore the
    particular object the clause is about, and the regulation is the
    document the clause comes from.

    A regulation names itself in its own text, and the designation it
    uses for itself is the source information that says the subject is
    the regulation.  A clause about another particular object names that
    object and not the regulation: "the company is a wholly owned
    subsidiary of the group" is a fact about the company, and "the
    general manager's office meeting is the decision body of the
    company" is a definition of that body.  Neither of them states the
    applicability of the regulation, however constitutive it is and
    however particular its object.
    """
    for binder in rule.binders:
        if binder.quantification != "definite":
            continue
        referent = binder.referent.strip()
        if not referent:
            continue
        if referent in REGULATION_DESIGNATIONS:
            return binder.name
    return None


def _scope_statement(rule: Rule) -> bool:
    """Whether the rule states the applicability of its own regulation.

    A constitutive rule states what the terms of the regulation mean; it
    imposes no duty on anybody.  A constitutive rule whose subject is
    the regulation itself states the scope of the regulation: the
    classes of objects the regulation applies to.  The subject has to
    be the regulation and the statement has to be about the objects the
    regulation applies to; a constitutive statement about another
    particular object is a fact or a definition and not an applicability
    declaration.

    Such a statement is not a requirement that the internal rules have
    to entail.  The internal rules are not asked to repeat the
    applicability declaration of the external regulation; the scope is
    the condition under which the other obligations of the same
    regulation take effect.
    """
    if rule.kind is not RuleKind.NORM:
        return False
    if rule.modality is not Modality.CONSTITUTIVE:
        return False
    subject = _regulation_subject(rule)
    if subject is None:
        return False
    try:
        _guard, consequent = norm_projection(rule)
    except ValueError:
        return False
    if not _mentions_variable(consequent, {subject}):
        return False
    # the declaration states which objects the regulation applies to:
    # it relates the regulation to another object of the clause
    others = {binder.name for binder in rule.binders} - {subject}
    return bool(others) and _mentions_variable(consequent, others)


def _document_of(rule: Rule) -> str:
    """The external regulation a rule belongs to.

    The regulation is the document the rule was formalised from: the
    scope of a regulation is the scope of its document.
    """
    for ref in rule.source_refs:
        if ref.doc_id:
            return ref.doc_id
    return ""


def _scope_activation(encoder: Encoder, scope_rules: Sequence[Rule]) -> Optional[z3.ExprRef]:
    """The condition under which the obligations of a regulation take effect.

    The scope statements of the regulation are assumed as that condition:
    an obligation of the regulation applies where the regulation applies.
    The requirement that is being checked is never assumed this way; the
    scope is a different rule of the same regulation.
    """
    terms: list = []
    for rule in scope_rules:
        try:
            terms.append(encoder.rule_expr(rule, rule.formula))
        except UnsupportedFragment as exc:
            raise UnsupportedFragment(
                "the scope of the regulation could not be encoded: " + exc.reason,
                exc.detail,
            )
    if not terms:
        return None
    return z3.And(*terms)


def _scope_actors(encoder: Encoder, rule: Rule) -> set:
    """The actors the objects in the scope of the regulation are bound to."""
    keys = encoder.actor_keys(rule)
    return {
        keys.get(binder.name, "")
        for binder in rule.binders
        if binder.quantification != "definite"
    }


def _object_overlap(
    encoder: Encoder, scope_rules: Sequence[Rule], rule: Rule
) -> bool:
    """Whether the scope and the obligation speak about the same actor.

    The case model has one actor per concept.  The scope of a
    regulation restricts an obligation only where the object of the
    scope and the object of the obligation are the same actor; where
    they are two actors, the scope cannot restrict the obligation in
    this model, and the report says so.
    """
    actors = _scope_actors(encoder, rule)
    for entry in scope_rules:
        if _scope_actors(encoder, entry) & actors:
            return True
    return False


def _scope_membership(
    encoder: Encoder, scope_rules: Sequence[Rule], rule: Rule
) -> Optional[z3.ExprRef]:
    """The class of objects the regulation applies to, for this target.

    The scope statement of a regulation says which objects the
    regulation applies to.  Where the object of the scope and the
    object of the target are one actor of the case model, that class
    is the condition under which the target takes effect: the
    obligation of the regulation binds the objects in the scope of the
    regulation and not the objects outside of it.

    Where they are two actors, the scope cannot say anything about the
    target, and nothing is assumed about it.
    """
    actors = _scope_actors(encoder, rule)
    terms: list = []
    for entry in scope_rules:
        if not (_scope_actors(encoder, entry) & actors):
            continue
        try:
            guard, _consequent = norm_projection(entry)
        except ValueError as exc:
            raise UnsupportedFragment(
                "the scope of the regulation has no implication formula",
                str(exc),
            )
        terms.append(encoder.rule_expr(entry, guard))
    if not terms:
        return None
    return z3.And(*terms)


def check_compliance(
    snapshot: KnowledgeSnapshot,
    *,
    solver: Z3Solver,
    artifact_dir=None,
    items: Optional[dict] = None,
    only_items: Optional[Sequence[str]] = None,
) -> list:
    """Verify every external target against the whole internal domain.

    items is the frozen item list of the run: every item that produced no
    external target still gets a terminal status, so that a clause whose
    compilation failed never disappears from the reconciliation.

    only_items restricts the check to the items that are asked for.  The
    domain is not restricted by it: the internal rules and the shared
    background stay whole, so that a restricted check is decided in the
    same domain as a complete one.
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

    # The scope of a regulation is not a target: it is the condition
    # under which the obligations of that regulation take effect.
    scope_rules = [rule for rule in external if _scope_statement(rule)]
    scopes_by_document: dict = {}
    for rule in scope_rules:
        scopes_by_document.setdefault(_document_of(rule), []).append(rule)
    scope_items: dict = {}
    for rule in scope_rules:
        for item_id in rule.item_ids or ("",):
            scope_items.setdefault(item_id, []).append(rule)

    targets = [
        rule
        for rule in external
        if rule.kind is RuleKind.NORM and not _scope_statement(rule)
    ]
    by_item: dict = {}
    for rule in targets:
        keys = rule.item_ids or ("",)
        for item_id in keys:
            by_item.setdefault(item_id, []).append(rule)
    if only_items is not None:
        wanted = set(only_items)
        by_item = {
            item_id: rules for item_id, rules in by_item.items() if item_id in wanted
        }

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
                    scope=scopes_by_document.get(_document_of(rule), []),
                )
            )

    # A clause that states the scope of a regulation is not a target.
    # The clause still gets a row, so that it never disappears from the
    # reconciliation: the row says that the scope is the condition under
    # which the obligations of that regulation take effect.
    for item_id, rules in sorted(scope_items.items()):
        if item_id in by_item:
            continue
        if only_items is not None and item_id not in set(only_items):
            continue
        document = _document_of(rules[0])
        obligations = [
            rule
            for rule in external
            if rule.kind is RuleKind.NORM
            and not _scope_statement(rule)
            and _document_of(rule) == document
        ]
        results.append(
            CheckResult(
                query_id="cov:scope:" + item_id,
                type="coverage",
                snapshot_hash=snapshot.hash(),
                status=STATUS_UNKNOWN,
                disposition="scope_condition",
                target_item_ids=(item_id,),
                target_rule_id=rules[0].rule_id,
                all_input_rule_ids=tuple(rule.rule_id for rule in rules),
                solver_version=solver.version,
                phase="compliance",
                note=(
                    "the clause states the scope of the external regulation: it is "
                    "the condition under which the "
                    + str(len(obligations))
                    + " obligations of the same regulation take effect, and it is "
                    "not a requirement that the internal rules have to entail"
                ),
                limitations=tuple(limitations),
            )
        )

    # The items of the frozen list that produced no target at all still
    # get a terminal status.
    for item_id, status in sorted((items or {}).items()):
        if item_id in by_item or item_id in scope_items:
            continue
        if only_items is not None and item_id not in set(only_items):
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


def _relevant_prohibitions(
    rule: Rule,
    internal: Sequence,
    internal_set,
) -> list:
    """The internal prohibitions that speak about the permitted action.

    A prohibition is relevant to a permission when it forbids something
    in the same symbol space as the permitted action.  The solver decides
    afterwards whether the two really contradict each other, so the
    shared symbols only select the candidates and do not decide the
    answer.

    An obligation is not in this list.  An obligation does not forbid a
    behaviour, it constrains the scenario in which the behaviour may
    happen: "participating requires a registration in Beijing" does not
    forbid participating, it narrows who may do it.  That question is
    the existence of a legal way to exercise the permission, and it is
    not decided by the fragment of the intermediate representation.
    """
    by_rule = {entry.rule_id: entry for entry in internal}
    body_symbols = rule_symbol_refs(rule)
    out: list = []
    for label, _term in internal_set.constraints:
        if not label.startswith("rule:"):
            continue
        entry = by_rule.get(label.partition(":")[2])
        if entry is None:
            continue
        if entry.kind is not RuleKind.NORM:
            continue
        if entry.modality is not Modality.PROHIBITION:
            continue
        if not (rule_symbol_refs(entry) & body_symbols):
            continue
        out.append((label, entry))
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
    scope: Sequence[Rule] = (),
) -> CheckResult:
    """Check one external target against the whole internal domain.

    The target is compared with every internal rule at once.  The
    requirement of the target is never assumed: the external rule is
    the object of the comparison, not an assumption of it.

    The scope of the regulation is not a requirement either: it is the
    condition under which the target takes effect, and it is assumed as
    that condition.  The target of the comparison stays the target.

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
        | {entry.rule_id for entry in scope}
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
    open_objects = encoder.undetermined_objects([rule] + list(internal))
    if open_objects:
        # The referent of an object is an open question.  A coverage
        # verdict that depends on it is not decided: it stays open
        # instead of being decided over a situation the text does not
        # determine.
        return CheckResult(
            **base,
            status=STATUS_UNKNOWN,
            disposition="unknown",
            note=(
                "the referent of the object bound by "
                + ", ".join(name for _, name in open_objects[:5])
                + " cannot be determined from the text, so the coverage of "
                + "the target is not decided"
            ),
            limitations=limitations,
        )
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
    # The scope of the regulation is the condition under which this
    # target takes effect.  It is assumed as that condition and never as
    # the requirement that is being checked.
    if scope:
        try:
            scope_term = _scope_activation(encoder, scope)
        except UnsupportedFragment as exc:
            return CheckResult(
                **base,
                status=STATUS_UNSUPPORTED,
                disposition="unsupported",
                note=(
                    "the scope of the regulation could not be encoded, so the "
                    "condition under which the target takes effect is unknown: "
                    + (exc.reason + " " + exc.detail).strip()
                ),
                limitations=limitations,
            )
        if not _object_overlap(encoder, scope, rule):
            # The scope speaks about other actors of the case model than
            # the target does: the objects of the scope and the objects
            # of the target are not one actor, so the scope cannot say
            # anything about this target.  The applicability of the
            # target with respect to the scope of the regulation is then
            # an open question, and it stays open here.  A verdict that
            # rests on an applicability nobody established would be a
            # verdict about a situation the text does not determine:
            # neither "not applicable" nor "covered" nor "a gap" is
            # reported for such a target.
            return CheckResult(
                **base,
                status=STATUS_UNKNOWN,
                disposition="applicability_undetermined",
                note=(
                    "the scope of the regulation speaks about other actors of the "
                    "case model than the target does, so the objects of the scope "
                    "and the objects of the target are not one actor and the "
                    "applicability of the target is not established: the coverage "
                    "of the target is not decided"
                ),
                limitations=limitations,
            )
        try:
            membership = _scope_membership(encoder, scope, rule)
        except UnsupportedFragment as exc:
            return CheckResult(
                **base,
                status=STATUS_UNSUPPORTED,
                disposition="unsupported",
                note=(
                    "the scope of the regulation could not be encoded, so the "
                    "condition under which the target takes effect is unknown: "
                    + (exc.reason + " " + exc.detail).strip()
                ),
                limitations=limitations,
            )
        if scope_term is not None:
            activation = z3.And(activation, scope_term)
        if membership is not None:
            # The objects of the scope and the objects of the target are
            # one actor: the target binds the objects in the scope of
            # the regulation and not the objects outside of it.
            activation = z3.And(activation, membership)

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
        # A permission protects a right, and two different questions have
        # to be told apart:
        #
        # * does an internal prohibition forbid what the permission
        #   permits?  That is a direct conflict.  It is decided here with
        #   the real solver, and it is a candidate finding with a
        #   witness and not a business verdict;
        # * is there a legal way to exercise the permission at all?  An
        #   internal obligation can narrow a permission without
        #   forbidding it -- "participating requires a registration in
        #   Beijing" does not forbid participating, it narrows who may do
        #   it -- and the existence of a legal way is not decided by the
        #   fragment of the intermediate representation.
        #
        # The first question is therefore decided and the second one is
        # not.  The permission is never reported as protected: without
        # the second question, "no prohibition conflicts" would be read
        # as "the right is carried over", and it is not.
        prohibitions = _relevant_prohibitions(rule, internal, internal_set)
        if not prohibitions:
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
        conflicts = []
        for label, prohibition in prohibitions:
            guard, consequent = norm_projection(prohibition)
            conflicts.append(
                (
                    label,
                    encoder.rule_expr(prohibition, guard),
                    encoder.rule_expr(prohibition, consequent),
                )
            )
        # The prohibition that is tested is removed from the domain of the
        # query: the question is whether the permission can be exercised
        # while that prohibition is violated, and the prohibition itself
        # would exclude exactly that scenario.
        tested = {label for label, _, _ in conflicts}
        domain_without = [
            (label, term)
            for label, term in internal_set.constraints
            if label not in tested
        ]
        permission_session = solver.session(
            list(background) + list(domain_without),
            name="compliance-permission:" + query_id,
        )
        excluded = permission_session.check(
            query_id + ":permission-conflict",
            extra=extra + [("permission:body", body)],
            goal=z3.Or(
                *[
                    z3.And(guard, forbidden)
                    for _label, guard, forbidden in conflicts
                ]
            ),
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
                        "the permitted action holds in a scenario in which an "
                        "internal prohibition is violated",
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
                disposition="permission_unverified",
                unsat_core=tuple(excluded.core),
                replay_status="replayed" if excluded.replayed else "failed",
                smt2_path=excluded.smt2_path,
                solver_calls=3,
                timing_ms=timing,
                note=(
                    "no internal prohibition that speaks about the permitted action "
                    "forbids it; the existence of a legal way to exercise the "
                    "permission was not decided, so the permission is not reported "
                    "as protected"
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
    audit = encoder.case_model_audit()
    if audit:
        out.append(audit)
    out.extend(encoder.limitations)
    return out
