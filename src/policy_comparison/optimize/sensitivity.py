"""V2 M4: the demand driven semantic refinement.

A pending semantic is a hypothesis, not an axiom.  Before the optimiser
spends an expensive investigation on it, the question is asked whether
the hypothesis can change a verification result at all.

For every pending semantic that touches a query, a counterexample or a
symbol of the query, the candidate interpretations are taken one by one,
and the *same* queries of the *same* phase are encoded again:

* on a temporary copy of the snapshot, with the candidate adopted;
* on the same temporary copy, with the candidate left out.

The baseline is the current state of the knowledge base.  Leaving a
candidate out is not the same as asserting its negation, and the record
keeps the two apart: the negated reading is tried as a trial of its
own.

The queries of the phase are the queries of that phase: the fidelity
phase asks the equivalence questions, the business phase asks the
compliance questions.  A fidelity question is never answered by a
compliance result.

Before every trial the consistency of the background and the
applicability of the target are checked, so that an inconsistency, an
empty truth or an undecided answer is never mistaken for "the relation
does not matter".

The result of a trial is one of:

* the result changes or the query becomes comparable -- the relation has
  to be investigated first;
* the result is the same under every tested model -- the relation is
  deferred, and the report says that this is only relative to the tested
  models;
* the trial could not be decided -- the relation stays unresolved.

Several candidates are also tested together, because two relations that
have no effect on their own can have one together.  The space that was
not covered is recorded, so that no global robustness is claimed from a
finite number of trials.

A trial never writes into the formal knowledge base.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

from ..core.logic import Definition, Expr, Fact, Relation
from ..core.records import CheckResult, KnowledgeSnapshot, PendingSemantic, alignment_basis
from ..core.rewrite import collect_symbols, rewrite_rules
from ..core.types import ArgumentMapping, RelationKind

#: The outcome of a trial that changed a result.
STATUS_CHANGES = "changes_result"

#: The outcome of a trial that changed nothing under the tested models.
STATUS_NO_EFFECT = "no_effect_under_tested_models"

#: The outcome of a trial that could not be decided.  An undecided trial
#: is never read as "the candidate does not matter".
STATUS_UNRESOLVED = "sensitivity_unresolved"

#: The scheduling decisions of the analysis.
SCHEDULE_INVESTIGATE = "investigate_first"
SCHEDULE_DEFER = "defer_under_tested_models"
SCHEDULE_UNRESOLVED = "unresolved"
SCHEDULE_NOT_RELEVANT = "not_relevant"

#: The rank of the scheduling decisions: the strongest one wins.
_SCHEDULE_RANK = {
    SCHEDULE_INVESTIGATE: 3,
    SCHEDULE_UNRESOLVED: 2,
    SCHEDULE_DEFER: 1,
    SCHEDULE_NOT_RELEVANT: 0,
}

#: The dispositions that report an inconsistent background.
INCONSISTENT_DISPOSITIONS = ("inconsistent_background", "inconsistent_internal")

#: The dispositions that report an empty truth: the activation of the
#: target holds in the background alone, but the internal rules exclude
#: every applicable situation.  A hypothesis that empties the truth is
#: never read as "the candidate does not matter".
EMPTY_TRUTH_DISPOSITIONS = ("excluded_by_internal",)

#: The solver answers that do not decide a query.
UNDECIDED_STATUSES = ("unknown", "timeout", "error")


class SensitivityOutcome(dict):
    """The outcome of one sensitivity trial.

    It is a mapping, so that the report can read and serialise it
    without knowing the class, and it also offers the fields as
    attributes for the code of the optimiser.
    """

    def __init__(self, **fields: Any) -> None:
        super().__init__(**fields)

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def to_dict(self) -> dict:
        return dict(self)


class SensitivityAnalyzer:
    """The sensitivity analysis of the pending semantics."""

    def __init__(
        self,
        *,
        solver_timeout_ms: int = 10000,
        budget: int = 60,
        max_combinations: int = 2,
        max_candidates: int = 3,
        store: Any = None,
        verifier_factory: Any = None,
    ) -> None:
        self.solver_timeout_ms = solver_timeout_ms
        self.budget = budget
        self.max_combinations = max_combinations
        self.max_candidates = max_candidates
        self.store = store
        #: builds the verifier of a trial; it exists so that a trial can
        #: be observed, and it never changes the semantics
        self.verifier_factory = verifier_factory
        self.trials = 0
        self.unchecked: list = []
        self.coverage: dict = {}
        self.outcomes: list = []

    # -- public ---------------------------------------------------------

    def analyse(
        self,
        snapshot: KnowledgeSnapshot,
        pending: Sequence[PendingSemantic],
        queries: Sequence[CheckResult],
        *,
        verifier: Any = None,
        phase: str = "business",
        alignment_pending: Sequence[PendingSemantic] = (),
    ) -> list:
        """Try every pending semantic that can touch a query.

        The queries are the queries of the phase: the fidelity phase
        asks the equivalence questions and the business phase asks the
        compliance questions.  The alignment pending bindings of the
        second formalisation are tried as well.
        """
        self.trials = 0
        self.unchecked = []
        self.coverage = {}
        self.outcomes = []
        candidates = _dedupe(list(pending) + list(alignment_pending))
        relevant = self._relevant(candidates, queries, snapshot)
        baseline, baseline_error = self._baseline(snapshot, queries, verifier, phase)
        trial_view = self._trial_verifier(verifier, phase, snapshot)
        outcomes: list = []
        for item in relevant:
            for interpretation in list(item.candidate_interpretations)[: self.max_candidates]:
                if self.trials >= self.budget:
                    self.unchecked.append(
                        {
                            "pending_id": item.id,
                            "phase": phase,
                            "reason": "the sensitivity budget was exhausted",
                        }
                    )
                    continue
                try:
                    outcome = self._trial(
                        snapshot,
                        item,
                        interpretation,
                        queries,
                        verifier,
                        trial_view,
                        baseline,
                        baseline_error,
                        phase,
                    )
                except Exception as exc:  # noqa: BLE001
                    # One hypothesis that cannot be tried must not stop
                    # the analysis of the others: the trial is recorded
                    # as undecided and the round continues.
                    outcome = _failed_outcome(item, interpretation, phase, exc)
                outcomes.append(outcome)
                self.trials += 1
                if outcome.status == STATUS_CHANGES:
                    break
        outcomes.extend(
            self._joint_trials(
                snapshot, relevant, queries, verifier, trial_view, baseline, phase
            )
        )
        self.outcomes = outcomes
        self._save(phase, outcomes)
        return outcomes

    # -- the relevance ----------------------------------------------------

    @staticmethod
    def _relevant(
        pending: Sequence[PendingSemantic],
        queries: Sequence[CheckResult],
        snapshot: KnowledgeSnapshot,
    ) -> list:
        """The pending semantics that touch a symbol or a rule of a query.

        The symbols are the real ones: they are read off the formulas of
        the rules of the knowledge base and off the rules the queries
        actually used.  The identifiers of the rules are not symbols.
        """
        if not queries:
            return []
        query_symbols = SensitivityAnalyzer._symbols_of_queries(queries, snapshot)
        query_rules: set = set()
        for query in queries:
            query_rules.update(query.all_input_rule_ids)
            if query.target_rule_id:
                query_rules.add(query.target_rule_id)
            if query.witness:
                query_rules.update(query.witness.support_rule_ids)
        out: list = []
        for item in pending:
            symbols = set(item.symbol_ids)
            for candidate in item.candidate_interpretations:
                for key in ("canonical_id", "lhs", "rhs", "symbol_id"):
                    value = candidate.get(key)
                    if value:
                        symbols.add(str(value))
            symbols.update(item.depends_on)
            if (symbols & query_symbols) or (set(item.rule_ids) & query_rules):
                out.append(item)
        return out

    @staticmethod
    def _symbols_of_queries(
        queries: Sequence[CheckResult], snapshot: KnowledgeSnapshot
    ) -> set:
        """The real symbols of the rules the queries used."""
        rules_by_id = {
            rule.rule_id: rule for rule in list(snapshot.i_norms) + list(snapshot.e_norms)
        }
        out: set = set()
        for query in queries:
            rule_ids = set(query.all_input_rule_ids)
            if query.target_rule_id:
                rule_ids.add(query.target_rule_id)
            if query.witness:
                rule_ids.update(query.witness.support_rule_ids)
            for rule_id in rule_ids:
                rule = rules_by_id.get(rule_id)
                if rule is None:
                    continue
                for expr in rule.all_exprs():
                    collect_symbols(expr, out)
                for binder in rule.binders:
                    if binder.concept_id:
                        out.add(binder.concept_id)
        return out

    # -- the baseline -----------------------------------------------------

    def _baseline(
        self,
        snapshot: KnowledgeSnapshot,
        queries: Sequence[CheckResult],
        verifier: Any,
        phase: str,
    ) -> tuple:
        """The dispositions of the phase under the current knowledge base.

        The results the caller passed in are the baseline when they were
        computed on this very snapshot; otherwise the baseline is
        computed again, with the same phase and the same queries.
        """
        if not queries:
            return {}, "the phase has no query"
        hashes = {query.snapshot_hash for query in queries}
        if hashes == {snapshot.hash()}:
            return (
                {query.query_id: (query.status, query.disposition) for query in queries},
                "",
            )
        if verifier is None:
            return {}, "no verifier was available"
        view = self._trial_verifier(verifier, phase, snapshot)
        results, missing = self._solve(snapshot, queries, view, phase, None)
        if missing:
            return {}, missing
        return (
            {query_id: (result.status, result.disposition) for query_id, result in results.items()},
            "",
        )

    # -- one trial --------------------------------------------------------

    def _trial(
        self,
        snapshot: KnowledgeSnapshot,
        item: PendingSemantic,
        interpretation: dict,
        queries: Sequence[CheckResult],
        verifier: Any,
        trial_view: Any,
        baseline: dict,
        baseline_error: str,
        phase: str,
    ) -> SensitivityOutcome:
        outcome = SensitivityOutcome(
            pending_id=item.id,
            interpretation=str(interpretation.get("interpretation") or ""),
            variant="adopted",
            adopted="yes",
            negated=False,
            status=STATUS_UNRESOLVED,
            business_disposition="the trial was not decided",
            phase=phase,
            symbol_ids=list(item.symbol_ids),
            rule_ids=list(item.rule_ids),
            baseline_variant="not_adopted",
            baseline_dispositions={},
            trial_dispositions={},
            affected_queries=[],
            affected_rule_ids=[],
            queries=[],
            formula=str(interpretation.get("formula") or ""),
            assumptions=[
                str(interpretation.get("reason") or ""),
            ],
            snapshot_hash=snapshot.hash(),
            trial_snapshot_hash="",
            solver_calls=0,
            limitations=[],
            combined_with=[],
            scheduling=SCHEDULE_UNRESOLVED,
            scheduling_reason="the trial was not decided",
            decision="undecidable",
            reason="",
        )
        if verifier is None:
            outcome.reason = "no verifier was available"
            return outcome
        if baseline_error:
            outcome.reason = baseline_error
            return outcome
        trial, mapping_delta, error = self._hypothesis_view(snapshot, item, interpretation)
        if trial is None:
            # the hypothesis could not be turned into a constraint: the
            # trial is not decided and the analysis continues with the
            # next pending semantic.
            outcome.status = STATUS_UNRESOLVED
            outcome.decision = "undecidable"
            outcome.reason = error
            outcome.limitations = [error]
            outcome.scheduling = SCHEDULE_UNRESOLVED
            outcome.scheduling_reason = error
            return outcome
        outcome.trial_snapshot_hash = trial.hash()
        results, missing = self._solve(trial, queries, trial_view, phase, mapping_delta)
        outcome.queries = sorted(results)
        if missing:
            outcome.reason = missing
            outcome.limitations = [missing]
            return outcome
        dispositions = {
            query_id: (result.status, result.disposition) for query_id, result in results.items()
        }
        outcome.trial_dispositions = {
            query_id: {"status": status, "disposition": disposition}
            for query_id, (status, disposition) in dispositions.items()
        }
        outcome.baseline_dispositions = {
            query_id: {"status": status, "disposition": disposition}
            for query_id, (status, disposition) in baseline.items()
        }
        changed = [
            query_id
            for query_id in sorted(baseline)
            if baseline.get(query_id) != dispositions.get(query_id)
        ]
        outcome.affected_queries = changed
        outcome.affected_rule_ids = _rule_ids_of(results, changed)
        outcome.formula_hash = _formula_hash(results)
        unresolved = self._unresolved_reason(dispositions)
        if unresolved:
            outcome.status = STATUS_UNRESOLVED
            outcome.reason = unresolved
            outcome.limitations = [unresolved]
            outcome.scheduling = SCHEDULE_UNRESOLVED
            outcome.scheduling_reason = unresolved
            return outcome
        if changed:
            outcome.status = STATUS_CHANGES
            outcome.business_disposition = (
                "the candidate changes the result of " + ", ".join(changed)
            )
            outcome.scheduling = SCHEDULE_INVESTIGATE
            outcome.scheduling_reason = (
                "the candidate changes the result of "
                + ", ".join(changed)
                + " under the tested models, so it is investigated first"
            )
        else:
            outcome.status = STATUS_NO_EFFECT
            outcome.business_disposition = (
                "the candidate does not change the result under the tested models"
            )
            outcome.scheduling = SCHEDULE_DEFER
            outcome.scheduling_reason = (
                "the candidate does not change the result under the tested models; "
                "it is deferred, and only relative to those models"
            )
        outcome.reason = (
            "the candidate was tested on a temporary copy; the formal knowledge base is unchanged"
        )
        outcome.negation = self._negation(
            snapshot, item, interpretation, queries, trial_view, baseline, phase
        )
        return outcome

    def _negation(
        self,
        snapshot: KnowledgeSnapshot,
        item: PendingSemantic,
        interpretation: dict,
        queries: Sequence[CheckResult],
        trial_view: Any,
        baseline: dict,
        phase: str,
    ) -> dict:
        """The negated reading of a candidate, as a trial of its own.

        Leaving a candidate out and asserting its negation are two
        different hypotheses.  The record keeps them apart, so that a
        deferred candidate is never read as a refuted one.
        """
        kind = str(interpretation.get("kind") or "")
        if kind == RelationKind.DISJOINT.value:
            return {
                "variant": "not_negatable",
                "status": STATUS_UNRESOLVED,
                "reason": "the negation of a disjointness is not a relation of the background theory",
                "affected_queries": [],
            }
        negation = dict(interpretation)
        negation["kind"] = RelationKind.DISJOINT.value
        trial, mapping_delta, error = self._hypothesis_view(snapshot, item, negation)
        if trial is None:
            return {
                "variant": "negated",
                "status": STATUS_UNRESOLVED,
                "reason": error,
                "affected_queries": [],
            }
        results, missing = self._solve(trial, queries, trial_view, phase, mapping_delta)
        if missing:
            return {
                "variant": "negated",
                "status": STATUS_UNRESOLVED,
                "reason": missing,
                "affected_queries": [],
            }
        dispositions = {
            query_id: (result.status, result.disposition) for query_id, result in results.items()
        }
        changed = [
            query_id
            for query_id in sorted(baseline)
            if baseline.get(query_id) != dispositions.get(query_id)
        ]
        unresolved = self._unresolved_reason(dispositions)
        if unresolved:
            return {
                "variant": "negated",
                "status": STATUS_UNRESOLVED,
                "reason": unresolved,
                "affected_queries": changed,
            }
        return {
            "variant": "negated",
            "status": STATUS_CHANGES if changed else STATUS_NO_EFFECT,
            "reason": "the negated reading was tested on a temporary copy as well",
            "affected_queries": changed,
        }

    @staticmethod
    def _unresolved_reason(dispositions: dict) -> str:
        """Why a trial cannot be read as "the candidate does not matter"."""
        inconsistent = [
            query_id
            for query_id, (_, disposition) in sorted(dispositions.items())
            if disposition in INCONSISTENT_DISPOSITIONS
        ]
        if inconsistent:
            return (
                "the hypothesis makes the background theory unsatisfiable: "
                + ", ".join(inconsistent)
            )
        empty = [
            query_id
            for query_id, (_, disposition) in sorted(dispositions.items())
            if disposition in EMPTY_TRUTH_DISPOSITIONS
        ]
        if empty:
            return (
                "the hypothesis makes the background theory unsatisfiable together "
                "with the internal rules, so no applicable situation is left: "
                + ", ".join(empty)
            )
        undecided = [
            query_id
            for query_id, (status, _) in sorted(dispositions.items())
            if status in UNDECIDED_STATUSES
        ]
        if undecided:
            return "the solver could not decide: " + ", ".join(undecided)
        if dispositions and all(
            disposition == "not_applicable" for _, (_, disposition) in dispositions.items()
        ):
            return "the hypothesis leaves no applicable situation, so the truth is empty"
        return ""

    # -- the joint trials --------------------------------------------------

    def _joint_trials(
        self,
        snapshot: KnowledgeSnapshot,
        relevant: Sequence[PendingSemantic],
        queries: Sequence[CheckResult],
        verifier: Any,
        trial_view: Any,
        baseline: dict,
        phase: str,
    ) -> list:
        """Test the combinations of candidates that have no effect alone."""
        out: list = []
        singles: list = []
        for item in relevant:
            if item.candidate_interpretations:
                singles.append((item, item.candidate_interpretations[0]))
        total_pairs = len(singles) * (len(singles) - 1) // 2
        tested = 0
        for index, (first, first_interpretation) in enumerate(singles):
            for second, second_interpretation in singles[index + 1 :]:
                if self.trials >= self.budget:
                    self.unchecked.append(
                        {
                            "pending_id": first.id + "+" + second.id,
                            "phase": phase,
                            "reason": "the sensitivity budget was exhausted",
                        }
                    )
                    continue
                try:
                    outcome = self._joint_trial(
                        snapshot,
                        first,
                        first_interpretation,
                        second,
                        second_interpretation,
                        queries,
                        verifier,
                        trial_view,
                        baseline,
                        phase,
                    )
                except Exception as exc:  # noqa: BLE001
                    outcome = _failed_outcome(first, first_interpretation, phase, exc)
                out.append(outcome)
                self.trials += 1
                tested += 1
        if total_pairs > tested:
            self.unchecked.append(
                {
                    "pending_id": "joint-space",
                    "phase": phase,
                    "reason": "the joint combinations of three or more candidates were not covered",
                    "pairs_total": total_pairs,
                    "pairs_tested": tested,
                }
            )
        self.coverage = {
            "phase": phase,
            "candidates": len(singles),
            "pairs_total": total_pairs,
            "pairs_tested": tested,
            "trials": self.trials,
            "budget": self.budget,
            "note": (
                "a finite number of trials is not a proof of robustness; "
                "the space that was not covered is recorded in the unchecked list"
            ),
        }
        return out

    def _joint_trial(
        self,
        snapshot: KnowledgeSnapshot,
        first: PendingSemantic,
        first_interpretation: dict,
        second: PendingSemantic,
        second_interpretation: dict,
        queries: Sequence[CheckResult],
        verifier: Any,
        trial_view: Any,
        baseline: dict,
        phase: str,
    ) -> SensitivityOutcome:
        outcome = SensitivityOutcome(
            pending_id=first.id + "+" + second.id,
            interpretation="joint",
            variant="adopted",
            adopted="yes",
            negated=False,
            status=STATUS_UNRESOLVED,
            business_disposition="the joint trial was not decided",
            phase=phase,
            symbol_ids=sorted(set(first.symbol_ids) | set(second.symbol_ids)),
            rule_ids=sorted(set(first.rule_ids) | set(second.rule_ids)),
            baseline_variant="not_adopted",
            baseline_dispositions={},
            trial_dispositions={},
            affected_queries=[],
            affected_rule_ids=[],
            queries=[],
            formula="",
            assumptions=[
                str(first_interpretation.get("reason") or ""),
                str(second_interpretation.get("reason") or ""),
            ],
            snapshot_hash=snapshot.hash(),
            trial_snapshot_hash="",
            solver_calls=0,
            limitations=[],
            combined_with=[first.id, second.id],
            scheduling=SCHEDULE_UNRESOLVED,
            scheduling_reason="the joint trial was not decided",
            decision="undecidable",
            reason="",
        )
        if verifier is None:
            outcome.reason = "no verifier was available"
            return outcome
        trial, mapping_delta, error = self._hypothesis_view(snapshot, first, first_interpretation)
        if trial is None:
            outcome.decision = "undecidable"
            outcome.reason = error
            outcome.limitations = [error]
            return outcome
        trial, second_delta, error = self._hypothesis_view(trial, second, second_interpretation)
        if trial is None:
            outcome.decision = "undecidable"
            outcome.reason = error
            outcome.limitations = [error]
            return outcome
        delta = dict(mapping_delta or {})
        delta.update(second_delta or {})
        outcome.trial_snapshot_hash = trial.hash()
        results, missing = self._solve(trial, queries, trial_view, phase, delta)
        outcome.queries = sorted(results)
        if missing:
            outcome.reason = missing
            outcome.limitations = [missing]
            return outcome
        dispositions = {
            query_id: (result.status, result.disposition) for query_id, result in results.items()
        }
        outcome.trial_dispositions = {
            query_id: {"status": status, "disposition": disposition}
            for query_id, (status, disposition) in dispositions.items()
        }
        outcome.baseline_dispositions = {
            query_id: {"status": status, "disposition": disposition}
            for query_id, (status, disposition) in baseline.items()
        }
        changed = [
            query_id
            for query_id in sorted(baseline)
            if baseline.get(query_id) != dispositions.get(query_id)
        ]
        outcome.affected_queries = changed
        outcome.affected_rule_ids = _rule_ids_of(results, changed)
        unresolved = self._unresolved_reason(dispositions)
        if unresolved:
            outcome.reason = unresolved
            outcome.limitations = [unresolved]
            outcome.scheduling = SCHEDULE_UNRESOLVED
            outcome.scheduling_reason = unresolved
            return outcome
        if changed:
            outcome.status = STATUS_CHANGES
            outcome.business_disposition = (
                "the two candidates together change the result of " + ", ".join(changed)
            )
            outcome.scheduling = SCHEDULE_INVESTIGATE
            outcome.scheduling_reason = (
                "the two candidates together change the result of "
                + ", ".join(changed)
                + ", although neither of them does on its own"
            )
        else:
            outcome.status = STATUS_NO_EFFECT
            outcome.business_disposition = (
                "the two candidates together do not change the result under the tested models"
            )
            outcome.scheduling = SCHEDULE_DEFER
            outcome.scheduling_reason = (
                "the two candidates together do not change the result under the tested models"
            )
        outcome.reason = (
            "two candidates that have no effect on their own were tested together "
            "on a temporary copy; the formal knowledge base is unchanged"
        )
        return outcome

    # -- the hypothesis view ------------------------------------------------

    def _hypothesis_view(
        self,
        snapshot: KnowledgeSnapshot,
        item: PendingSemantic,
        interpretation: dict,
    ) -> tuple:
        """A temporary view of the knowledge base with one hypothesis.

        The copy never leaves the analyser: it is not the formal
        knowledge base.  The hypothesis has to be applied for real: a
        relation becomes an axiom of the background, a binding rewrites
        the rules that use it, and a definition becomes a constraint of
        the background.
        """
        kind = str(interpretation.get("interpretation") or item.kind or "")
        if item.kind == "binding" or kind == "bind":
            return self._binding_view(snapshot, item, interpretation)
        if item.kind == "definition" or kind == "definition":
            return self._definition_view(snapshot, item, interpretation)
        return self._relation_view(snapshot, item, interpretation)

    def _relation_view(
        self,
        snapshot: KnowledgeSnapshot,
        item: PendingSemantic,
        interpretation: dict,
    ) -> tuple:
        from .patches import relation_constraint

        lhs = str(interpretation.get("lhs") or "")
        rhs = str(interpretation.get("rhs") or "")
        kind = str(interpretation.get("kind") or "").strip()
        if not kind or kind == "relation":
            # the generic kind of a pending semantic states nothing; the
            # kind of the hypothesis itself is used, and a hypothesis
            # without a kind is never read as an implication.
            kind = str(item.kind or "").strip()
        if not kind or kind == "relation":
            return None, None, "the relation hypothesis does not state the kind of the relation"
        if not lhs or not rhs:
            return None, None, "the relation hypothesis does not name its two sides"
        guard = None
        raw_guard = interpretation.get("guard")
        if raw_guard:
            guard, error = _parse_expr(raw_guard)
            if guard is None:
                return None, None, error
        argument_mapping = _argument_mapping(interpretation, item)
        constraint, error = relation_constraint(
            snapshot, lhs, rhs, kind, guard=guard, argument_mapping=argument_mapping
        )
        if constraint is None:
            return None, None, error
        relation = Relation(
            id="rel:trial:" + item.id,
            kind=RelationKind(kind),
            lhs=lhs,
            rhs=rhs,
            guard=guard,
            argument_mapping=argument_mapping,
            evidence=(),
            scope=item.scope,
            status="validated" if guard is None else "proposed",
        )
        relations = [r for r in snapshot.relations if r.id != relation.id]
        relations.append(relation)
        facts = list(snapshot.b_facts)
        if guard is not None:
            # the encoder reads a relation without its guard, so the
            # guarded relation enters the background as a fact.
            facts = [f for f in facts if f.id != "fact:trial:" + item.id]
            facts.append(
                Fact(
                    id="fact:trial:" + item.id,
                    expr=constraint,
                    source_refs=(),
                    scope=item.scope,
                    status="validated",
                )
            )
        data = snapshot.model_dump(mode="python")
        data["relations"] = [r.model_dump(mode="python") for r in relations]
        data["b_facts"] = [f.model_dump(mode="python") for f in facts]
        try:
            return KnowledgeSnapshot.model_validate(data), None, ""
        except Exception as exc:  # noqa: BLE001
            return None, None, "the trial view could not be built: " + str(exc)[:200]

    def _binding_view(
        self,
        snapshot: KnowledgeSnapshot,
        item: PendingSemantic,
        interpretation: dict,
    ) -> tuple:
        local_id = str(interpretation.get("local_id") or "")
        if not local_id and item.symbol_ids:
            local_id = str(item.symbol_ids[0])
        canonical_id = str(interpretation.get("canonical_id") or "")
        if not local_id or not canonical_id:
            return None, None, (
                "the binding hypothesis does not name the local symbol and the canonical symbol"
            )
        mappings = []
        old = None
        for mapping in snapshot.local_to_canonical:
            if mapping.local_id == local_id:
                old = mapping.canonical_id
                mapping = mapping.model_copy(
                    update={"canonical_id": canonical_id, "status": "rebound"}
                )
            mappings.append(mapping)
        i_norms = list(snapshot.i_norms)
        e_norms = list(snapshot.e_norms)
        if old and old != canonical_id:
            selected = set(item.rule_ids)
            item_id = local_id.split("|", 1)[0] if "|" in local_id else ""
            i_norms = _rebind_rules(i_norms, old, canonical_id, selected, item_id)
            e_norms = _rebind_rules(e_norms, old, canonical_id, selected, item_id)
        data = snapshot.model_dump(mode="python")
        data["local_to_canonical"] = [m.model_dump(mode="python") for m in mappings]
        data["i_norms"] = [r.model_dump(mode="python") for r in i_norms]
        data["e_norms"] = [r.model_dump(mode="python") for r in e_norms]
        try:
            trial = KnowledgeSnapshot.model_validate(data)
        except Exception as exc:  # noqa: BLE001
            return None, None, "the trial view could not be built: " + str(exc)[:200]
        # the alignment of the second formalisation is part of the trial
        # as well: the binding of a symbol of the second version is what
        # the equivalence check reads.
        return trial, {
            local_id: (canonical_id, dict(interpretation.get("argument_mapping") or {}))
        }, ""

    def _definition_view(
        self,
        snapshot: KnowledgeSnapshot,
        item: PendingSemantic,
        interpretation: dict,
    ) -> tuple:
        from .patches import definition_constraint, parse_expr

        symbol_id = str(interpretation.get("symbol_id") or "")
        if not symbol_id and item.symbol_ids:
            symbol_id = str(item.symbol_ids[0])
        formula, error = parse_expr(interpretation.get("formula"))
        if formula is None:
            return None, None, error or "the definition hypothesis has no formula"
        record = Definition(
            id="def:trial:" + item.id,
            symbol_id=symbol_id,
            formula=formula,
            scope=item.scope,
            source_refs=(),
            status="validated",
            direction=str(interpretation.get("direction") or "equivalent"),
            binders=tuple(interpretation.get("binders") or ()),
            item_id="",
        )
        constraint, error = definition_constraint(record)
        if constraint is None:
            return None, None, error
        definitions = [d for d in snapshot.definitions if d.id != record.id]
        definitions.append(record)
        facts = [f for f in snapshot.b_facts if f.id != "fact:trial:" + item.id]
        facts.append(
            Fact(
                id="fact:trial:" + item.id,
                expr=constraint,
                source_refs=(),
                scope=item.scope,
                status="validated",
            )
        )
        data = snapshot.model_dump(mode="python")
        data["definitions"] = [d.model_dump(mode="python") for d in definitions]
        data["b_facts"] = [f.model_dump(mode="python") for f in facts]
        try:
            return KnowledgeSnapshot.model_validate(data), None, ""
        except Exception as exc:  # noqa: BLE001
            return None, None, "the trial view could not be built: " + str(exc)[:200]

    # -- the solver ---------------------------------------------------------

    def _trial_verifier(self, verifier: Any, phase: str, snapshot: KnowledgeSnapshot) -> Any:
        """A verifier of its own, so that a trial does not pollute the report.

        The trial writes its SMT2 into its own directory of the run: the
        formal report of the solver keeps the formula of the knowledge
        base.
        """
        if verifier is None:
            return None
        from ..verify.service import Verifier

        artifact_dir = None
        if self.store is not None:
            artifact_dir = Path(self.store.run_dir) / "solver" / "sensitivity" / phase
        trial = Verifier(
            solver_timeout_ms=self.solver_timeout_ms,
            store=None,
            artifact_dir=artifact_dir,
        )
        # Only log execution events to the parent; the trial never
        # persists a formal verifier result into its checkpoint index.
        trial.solver.store = self.store
        trial.set_role_a(list(getattr(verifier, "bundles_a", []) or []))
        trial.bundles_b = list(getattr(verifier, "bundles_b", []) or [])
        trial.mapping = dict(getattr(verifier, "mapping", {}) or {})
        trial.argument_maps = dict(getattr(verifier, "argument_maps", {}) or {})
        trial_symbols = {symbol.id: symbol for symbol in snapshot.canonical_symbols}
        trial.sensitivity_symbols = trial_symbols
        basis = getattr(verifier, "_alignment_basis", "")
        independent = getattr(verifier, "_alignment_bundles", None)
        trial.sensitivity_alignment_valid = (
            (not basis or basis == alignment_basis(snapshot))
            and (independent is None or independent == tuple(trial.bundles_b))
            and (bool(basis) or getattr(verifier, "aligner", None) is None)
        )
        if self.verifier_factory is not None:
            return self.verifier_factory(trial, phase)
        return trial

    def _solve(
        self,
        snapshot: KnowledgeSnapshot,
        queries: Sequence[CheckResult],
        verifier: Any,
        phase: str,
        mapping: Optional[dict],
    ) -> tuple:
        """Solve the same queries of the same phase under a snapshot."""
        if verifier is None:
            return {}, "no verifier was available"
        wanted = {query.query_id for query in queries}
        # Only the items that are asked for are solved.  The domain stays
        # whole: the background and the internal rules are the same in a
        # trial and in the formal run, so that the two answers are
        # comparable.
        items: set = set()
        frozen: dict = {}
        for query in queries:
            items.update(query.target_item_ids)
            if query.query_id.startswith("cov:item:"):
                # the items that produced no target have a terminal
                # status; a trial does not change them, and the trial has
                # to answer the same queries as the formal run
                frozen[query.query_id.partition(":")[2]] = (
                    "failed" if query.disposition == "compilation_failed" else "partial"
                )
        try:
            if phase == "fidelity":
                bundles_a = list(getattr(verifier, "bundles_a", []) or [])
                bundles_b = list(getattr(verifier, "bundles_b", []) or [])
                if not bundles_a or not bundles_b:
                    return {}, (
                        "the equivalence check of the fidelity phase needs the two formalisations"
                    )
                if not verifier.sensitivity_alignment_valid:
                    return {}, "the fixed alignment does not match the sensitivity baseline"
                symbols = {symbol.id: symbol for symbol in snapshot.canonical_symbols}
                alignment = {
                    local_id: target for local_id, target in verifier.mapping.items()
                    if target in symbols and verifier.sensitivity_symbols.get(target) == symbols[target]
                }
                maps = {
                    local_id: value for local_id, value in verifier.argument_maps.items()
                    if local_id in alignment
                }
                for local_id, (target, arguments) in (mapping or {}).items():
                    if target not in symbols:
                        return {}, "the binding hypothesis refers to a missing canonical symbol"
                    if arguments or alignment.get(local_id) != target:
                        maps[local_id] = arguments
                    alignment[local_id] = target
                results = verifier.check_equivalence(
                    snapshot,
                    bundles_b,
                    mapping=alignment,
                    argument_maps=maps,
                    artifact_name=self._artifact_name(phase, "equivalence"),
                    only_items=sorted(items),
                )
            else:
                results = verifier.check_compliance(
                    snapshot,
                    artifact_name=self._artifact_name(phase, "compliance"),
                    items=frozen,
                    only_items=sorted(items),
                )
        except Exception as exc:  # noqa: BLE001
            return {}, "the check failed: " + type(exc).__name__ + ": " + str(exc)[:200]
        out = {result.query_id: result for result in results if result.query_id in wanted}
        missing = wanted - set(out)
        if missing:
            return out, (
                "the trial did not decide the query " + ", ".join(sorted(missing))
            )
        return out, ""

    def _artifact_name(self, phase: str, kind: str) -> str:
        self._artifact_counter = getattr(self, "_artifact_counter", 0) + 1
        return (
            "sensitivity."
            + phase
            + "."
            + kind
            + "."
            + str(self._artifact_counter)
            + ".json"
        )

    # -- the bookkeeping ----------------------------------------------------

    def _save(self, phase: str, outcomes: list) -> None:
        if self.store is None:
            return
        self.store.write_artifact(
            "optimize",
            "sensitivity." + phase + ".json",
            {
                "phase": phase,
                "outcomes": [outcome.to_dict() for outcome in outcomes],
                "unchecked": list(self.unchecked),
                "coverage": dict(self.coverage),
                "trials": self.trials,
                "note": (
                    "every trial ran on a temporary copy; the formal knowledge base "
                    "is unchanged and the trials are kept apart from the main report"
                ),
            },
        )


# --------------------------------------------------------------------- helpers


def _dedupe(items: Sequence[PendingSemantic]) -> list:
    out: list = []
    seen: set = set()
    for item in items:
        if item.id in seen:
            continue
        seen.add(item.id)
        out.append(item)
    return out


def _failed_outcome(
    item: PendingSemantic,
    interpretation: dict,
    phase: str,
    error: Exception,
) -> SensitivityOutcome:
    """The record of a trial that could not be run at all.

    The analysis of one hypothesis that fails must not stop the analysis
    of the others: the trial is recorded as undecided, and an undecided
    trial is never read as "the candidate does not matter".
    """
    reason = (
        "the trial failed: "
        + type(error).__name__
        + ": "
        + str(error)[:200]
    )
    return SensitivityOutcome(
        pending_id=item.id,
        interpretation=str(interpretation.get("interpretation") or ""),
        variant="adopted",
        adopted="yes",
        negated=False,
        status=STATUS_UNRESOLVED,
        business_disposition="the trial was not decided",
        phase=phase,
        symbol_ids=list(item.symbol_ids),
        rule_ids=list(item.rule_ids),
        baseline_variant="not_adopted",
        baseline_dispositions={},
        trial_dispositions={},
        affected_queries=[],
        affected_rule_ids=[],
        queries=[],
        formula=str(interpretation.get("formula") or ""),
        assumptions=[str(interpretation.get("reason") or "")],
        snapshot_hash="",
        trial_snapshot_hash="",
        solver_calls=0,
        limitations=[reason],
        combined_with=[],
        scheduling=SCHEDULE_UNRESOLVED,
        scheduling_reason=reason,
        decision="undecidable",
        reason=reason,
    )


def _rule_ids_of(results: dict, query_ids: Sequence[str]) -> list:
    """The rules the queries of a trial really used.

    The identifiers of the queries are not the rules: the target rule
    of every affected query is read off the result itself, so that the
    diagnostics of the optimiser can point at the rule and not at the
    name of the query.
    """
    out: set = set()
    for query_id in query_ids:
        result = results.get(query_id)
        if result is None:
            continue
        if result.target_rule_id:
            out.add(result.target_rule_id)
        for rule_id in result.all_input_rule_ids:
            out.add(rule_id)
    return sorted(out)


def _formula_hash(results: dict) -> str:
    for result in results.values():
        if result.formula_hash:
            return result.formula_hash
    return ""


def _parse_expr(raw: Any) -> tuple:
    from .patches import parse_expr

    return parse_expr(raw)


def _argument_mapping(interpretation: dict, item: PendingSemantic):
    raw = interpretation.get("argument_mapping")
    if raw:
        try:
            if isinstance(raw, ArgumentMapping):
                return raw
            return ArgumentMapping.model_validate(raw)
        except Exception:  # noqa: BLE001
            return None
    return item.argument_mapping


def _rebind_rules(rules, old: str, new: str, selected: set, item_id: str) -> list:
    """The rules that use the old symbol and belong to the binding."""
    out = []
    for rule in rules:
        uses = _uses_symbol(rule, old)
        belongs = (not selected and (not item_id or item_id in rule.item_ids)) or (
            rule.rule_id in selected
        )
        if uses and belongs:
            out.append(rewrite_rules([rule], {old: new})[0])
        else:
            out.append(rule)
    return out


def _uses_symbol(rule, symbol_id: str) -> bool:
    if not symbol_id:
        return False
    out: set = set()
    for expr in rule.all_exprs():
        collect_symbols(expr, out)
    return symbol_id in out
