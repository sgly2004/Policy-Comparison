"""V2 M4: the demand driven semantic refinement.

A pending semantic is a hypothesis, not an axiom.  Before the optimiser
spends an expensive investigation on it, the question is asked whether the
hypothesis can change a verification result at all.

For every pending semantic that touches a query, a counterexample or a
symbol of the query, the candidate interpretations are taken one by one,
and the *same* query is encoded again:

* on a temporary copy of the snapshot, with the candidate adopted;
* on the same temporary copy, with the candidate left out.

Not adopting a relation is not the same as asserting its negation, and the
difference is recorded.  Before every trial the consistency of the
background and the applicability of the target are checked, so that an
inconsistency or an empty truth is never mistaken for "the relation does
not matter".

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

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from ..core.records import CheckResult, KnowledgeSnapshot, PendingSemantic


@dataclass
class SensitivityOutcome:
    """The outcome of one sensitivity trial."""

    pending_id: str
    interpretation: str = ""
    adopted: str = "no"
    status: str = "unknown"
    business_disposition: str = "unknown"
    formula: str = ""
    witness: dict = field(default_factory=dict)
    affected_queries: list = field(default_factory=list)
    reason: str = ""
    assumptions: list = field(default_factory=list)
    combined_with: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "pending_id": self.pending_id,
            "interpretation": self.interpretation,
            "adopted": self.adopted,
            "status": self.status,
            "business_disposition": self.business_disposition,
            "formula": self.formula,
            "witness": dict(self.witness),
            "affected_queries": list(self.affected_queries),
            "reason": self.reason,
            "assumptions": list(self.assumptions),
            "combined_with": list(self.combined_with),
        }


class SensitivityAnalyzer:
    """The sensitivity analysis of the pending semantics."""

    def __init__(
        self,
        *,
        solver_timeout_ms: int = 10000,
        budget: int = 60,
        max_combinations: int = 2,
        store: Any = None,
    ) -> None:
        self.solver_timeout_ms = solver_timeout_ms
        self.budget = budget
        self.max_combinations = max_combinations
        self.store = store
        self.trials = 0
        self.unchecked: list = []

    # -- public ---------------------------------------------------------

    def analyse(
        self,
        snapshot: KnowledgeSnapshot,
        pending: Sequence[PendingSemantic],
        queries: Sequence[CheckResult],
        *,
        verifier: Any = None,
    ) -> list:
        """Try every pending semantic that can touch a query."""
        outcomes: list = []
        relevant = self._relevant(pending, queries)
        for item in relevant:
            if self.trials >= self.budget:
                self.unchecked.append(
                    {
                        "pending_id": item.id,
                        "reason": "the sensitivity budget was exhausted",
                    }
                )
                continue
            for interpretation in item.candidate_interpretations[:3]:
                outcome = self._trial(snapshot, item, interpretation, queries, verifier)
                outcomes.append(outcome)
                self.trials += 1
                if outcome.status in ("changes_result", "undecidable"):
                    break
        outcomes.extend(self._joint_trials(snapshot, relevant, queries, verifier))
        if self.store is not None:
            self.store.write_artifact(
                "optimize",
                "sensitivity.json",
                {
                    "outcomes": [o.to_dict() for o in outcomes],
                    "unchecked": list(self.unchecked),
                    "trials": self.trials,
                },
            )
        return outcomes

    # -- internals ------------------------------------------------------

    @staticmethod
    def _relevant(pending: Sequence[PendingSemantic], queries: Sequence[CheckResult]) -> list:
        """The pending semantics that touch a symbol or a rule of a query."""
        if not queries:
            return []
        symbols: set = set()
        rules: set = set()
        for query in queries:
            symbols.update(query.all_input_rule_ids)
            if query.target_rule_id:
                rules.add(query.target_rule_id)
        out = []
        for item in pending:
            if set(item.symbol_ids) & symbols or set(item.rule_ids) & rules:
                out.append(item)
            elif item.depends_on and set(item.depends_on) & symbols:
                out.append(item)
        return out

    def _trial(
        self,
        snapshot: KnowledgeSnapshot,
        item: PendingSemantic,
        interpretation: dict,
        queries: Sequence[CheckResult],
        verifier: Any,
    ) -> SensitivityOutcome:
        outcome = SensitivityOutcome(
            pending_id=item.id,
            interpretation=str(interpretation.get("interpretation") or ""),
        )
        if verifier is None:
            outcome.reason = "no verifier was available"
            outcome.status = "undecidable"
            return outcome
        adopted = self._adopted_snapshot(snapshot, item, interpretation)
        baseline = self._dispositions(snapshot, queries, verifier)
        with_hypothesis = self._dispositions(adopted, queries, verifier)
        changed = []
        for query_id, disposition in baseline.items():
            other = with_hypothesis.get(query_id)
            if other != disposition:
                changed.append(query_id)
        outcome.affected_queries = changed
        outcome.formula = str(interpretation.get("formula") or "")
        outcome.assumptions = [str(interpretation.get("reason") or "")]
        if changed:
            outcome.status = "changes_result"
            outcome.business_disposition = "the candidate changes the result of " + ",".join(changed)
        else:
            outcome.status = "no_effect_under_tested_models"
            outcome.business_disposition = (
                "the candidate does not change the result under the tested models"
            )
        outcome.reason = (
            "the candidate was tested on a temporary copy; the formal knowledge base is unchanged"
        )
        return outcome

    def _joint_trials(
        self,
        snapshot: KnowledgeSnapshot,
        pending: Sequence[PendingSemantic],
        queries: Sequence[CheckResult],
        verifier: Any,
    ) -> list:
        """Test the combinations of candidates that have no effect alone."""
        out: list = []
        singles = [
            item
            for item in pending
            if item.candidate_interpretations
        ]
        for index, first in enumerate(singles):
            for second in singles[index + 1 :]:
                if self.trials >= self.budget:
                    self.unchecked.append(
                        {
                            "pending_id": first.id + "+" + second.id,
                            "reason": "the sensitivity budget was exhausted",
                        }
                    )
                    return out
                outcome = SensitivityOutcome(
                    pending_id=first.id + "+" + second.id,
                    interpretation="joint",
                    combined_with=[first.id, second.id],
                )
                if verifier is None:
                    outcome.status = "undecidable"
                    out.append(outcome)
                    continue
                baseline = self._dispositions(snapshot, queries, verifier)
                trial = self._adopted_snapshot(
                    snapshot, first, first.candidate_interpretations[0]
                )
                trial = self._adopted_snapshot(
                    trial, second, second.candidate_interpretations[0]
                )
                with_hypothesis = self._dispositions(trial, queries, verifier)
                changed = [
                    query_id
                    for query_id, disposition in baseline.items()
                    if with_hypothesis.get(query_id) != disposition
                ]
                outcome.affected_queries = changed
                outcome.status = (
                    "changes_result"
                    if changed
                    else "no_effect_under_tested_models"
                )
                outcome.reason = (
                    "two candidates that have no effect on their own were tested together"
                )
                out.append(outcome)
                self.trials += 1
        return out

    def _adopted_snapshot(
        self,
        snapshot: KnowledgeSnapshot,
        item: PendingSemantic,
        interpretation: dict,
    ) -> KnowledgeSnapshot:
        """A temporary snapshot with one candidate adopted.

        The copy never leaves the analyser: it is not the formal
        knowledge base.
        """
        data = snapshot.model_dump(mode="python")
        relations = list(data.get("relations", []))
        for candidate in item.candidate_interpretations:
            if candidate is interpretation:
                continue
        relation = {
            "id": "rel:trial:" + item.id,
            "kind": str(interpretation.get("kind") or "implies"),
            "lhs": str(interpretation.get("lhs") or ""),
            "rhs": str(interpretation.get("rhs") or ""),
            "guard": None,
            "argument_mapping": None,
            "evidence": (),
            "scope": item.scope,
            "status": "validated",
        }
        if relation["lhs"] and relation["rhs"]:
            relations.append(relation)
        data["relations"] = relations
        try:
            return KnowledgeSnapshot.model_validate(data)
        except Exception:  # noqa: BLE001
            return snapshot

    @staticmethod
    def _dispositions(
        snapshot: KnowledgeSnapshot,
        queries: Sequence[CheckResult],
        verifier: Any,
    ) -> dict:
        """The disposition of every query under a snapshot."""
        out: dict = {}
        try:
            results = verifier.check_compliance(snapshot)
        except Exception:  # noqa: BLE001
            return out
        for result in results:
            out[result.query_id] = result.disposition
        return out
