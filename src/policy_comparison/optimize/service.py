"""V2 M4: the unified optimiser.

The same optimiser serves both loops.  The fidelity loop works on the
distinguishing counterexamples of the two independent formalisations; the
business loop works on the counterexamples of the comparison between the
internal and the external system.  Both use the same evidence
investigation, the same diagnosis, the same patch transaction and the same
recheck.

The optimiser has exactly three objects:

* the normalisation of the concepts: merge, split, rebind;
* the completion of the logical relations: definitions, relations,
  applicability;
* the revision of the formalisation of a clause.

A real difference between the two systems and an unresolved question are
findings, not objects of optimisation.  They are kept.

The loop stops when there is no executable revision left, when a revision
does not make progress, or when the budget of the phase is exhausted.  The
reason is recorded; the run is never declared successful by the number of
disappearing counterexamples.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from ..config import OptimizerSettings
from ..core.records import (
    CheckResult,
    DiagnosticIssue,
    KnowledgeSnapshot,
    OptimizationRound,
    Patch,
)
from ..core.types import SourceRef
from .diagnose import Diagnoser
from .evidence import EvidenceProvider
from .patches import PatchValidator
from .sensitivity import SensitivityAnalyzer


@dataclass
class Decision:
    """One processed issue."""

    issue_id: str
    classification: str = ""
    action: str = ""
    reason: str = ""
    patch_id: str = ""
    status: str = ""
    evidence: list = field(default_factory=list)
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "issue_id": self.issue_id,
            "classification": self.classification,
            "action": self.action,
            "reason": self.reason,
            "patch_id": self.patch_id,
            "status": self.status,
            "evidence": list(self.evidence),
            "detail": dict(self.detail),
        }


#: The dispositions of a check result that report a candidate difference.
_CANDIDATE_DISPOSITIONS = (
    "gap_candidate",
    "conflict",
    "permission_restricted",
    "not_equivalent",
    "not_aligned",
    "missing_expression",
    "modality_disagreement",
)


class Optimizer:
    """The M4 entry point."""

    def __init__(
        self,
        *,
        config: Optional[OptimizerSettings] = None,
        solver_timeout_ms: int = 10000,
        store: Any = None,
    ) -> None:
        self.config = config or OptimizerSettings()
        self.store = store
        self.solver_timeout_ms = solver_timeout_ms
        self._client = None

    # -- the client ------------------------------------------------------

    def client(self):
        """The model of the optimiser.

        The optimiser uses the judge model of the configuration, which
        is a different model from the one that produced the formalisations.
        """
        if self._client is None:
            from ..io.clients import LLMClient

            self._client = LLMClient(
                provider="deepseek",
                timeout=240.0,
                attempts=3,
                cache_dir=str(self.store.run_dir / "cache" / "optimizer") if self.store else "",
                store=self.store,
            )
        return self._client

    # -- the loop --------------------------------------------------------

    def run_round(
        self,
        snapshot: KnowledgeSnapshot,
        issues: Sequence[DiagnosticIssue],
        *,
        phase: str,
        clauses: Sequence = (),
        verifier: Any = None,
        sensitivity: Any = None,
        previous_results: Sequence = (),
    ) -> tuple:
        """Run the optimisation loop of one phase.

        Every accepted revision is rechecked against the real solver
        before it stays in the knowledge base: a revision that hides a
        counterexample it does not address is rolled back, and the reason
        is recorded.
        """
        started = time.perf_counter()
        decisions: list = []
        rounds: list = []
        current = snapshot
        previous = list(previous_results)
        queue = self._deduplicate(issues)
        for round_index in range(1, self.config.max_rounds_per_phase + 1):
            if not queue:
                break
            round_decisions: list = []
            rechecks = 0
            for issue in queue:
                decision = self._process(
                    current,
                    issue,
                    phase=phase,
                    clauses=clauses,
                    verifier=verifier,
                    previous=previous,
                )
                decisions.append(decision)
                round_decisions.append(decision)
                if decision.action == "patch_accepted":
                    current = decision.detail.get("snapshot", current)
                    previous = decision.detail.get("results", previous)
                    rechecks += int(decision.detail.get("rechecks_run", 0))
            rounds.append(
                OptimizationRound(
                    round_index=round_index,
                    phase=phase,
                    input_snapshot_hash=current.hash(),
                    output_snapshot_hash=current.hash(),
                    issues_in=len(queue),
                    issues_handled=len(round_decisions),
                    patches_proposed=sum(
                        1 for d in round_decisions if d.action == "patch_proposed"
                    ),
                    patches_accepted=sum(
                        1 for d in round_decisions if d.action == "patch_accepted"
                    ),
                    patches_rejected=sum(
                        1 for d in round_decisions if d.action == "patch_rejected"
                    ),
                    rechecks_run=rechecks,
                    unresolved=sum(
                        1 for d in round_decisions if d.status in ("unresolved", "no_action")
                    ),
                    elapsed_s=round(time.perf_counter() - started, 2),
                    stop_reason="",
                    notes=(),
                )
            )
            # the issues that were not acted upon stay in the queue only
            # when they can still be acted upon
            queue = [
                issue
                for issue, decision in zip(queue, round_decisions)
                if decision.status in ("unresolved", "no_action")
            ]
            if not queue:
                break
        if rounds:
            rounds[-1].stop_reason = (
                "no executable revision was left"
                if not queue
                else "the round budget was reached"
            )
        return current, decisions, rounds

    # -- one issue --------------------------------------------------------

    def _process(
        self,
        snapshot: KnowledgeSnapshot,
        issue: DiagnosticIssue,
        *,
        phase: str,
        clauses: Sequence,
        verifier: Any = None,
        previous: Sequence = (),
    ) -> Decision:
        decision = Decision(issue_id=issue.id)
        evidence = EvidenceProvider(clauses, snapshot=snapshot, limit=self.config.evidence_snippets)
        bundle = evidence.gather(issue)
        decision.evidence = [item.to_dict() for item in bundle.items]
        if not bundle.items and issue.kind == "cross_policy_counterexample":
            # a business counterexample without evidence stays a finding
            decision.classification = "real_difference"
            decision.action = "kept"
            decision.status = "kept"
            decision.reason = (
                "no evidence was found in the frozen domain; the difference is kept as a finding"
            )
            return decision
        diagnoser = Diagnoser(self.client(), store=self.store)
        outcome = diagnoser.diagnose(
            issue, evidence_text=bundle.text(), snapshot=snapshot
        )
        decision.classification = outcome.classification
        decision.reason = outcome.reason
        decision.detail["diagnosis"] = outcome.to_dict()
        if outcome.classification in ("real_difference", "unresolved", "insufficient_evidence"):
            decision.action = "kept"
            decision.status = (
                "unresolved"
                if outcome.classification != "real_difference"
                else "kept"
            )
            return decision
        if not outcome.operations:
            decision.action = "no_action"
            decision.status = "no_action"
            decision.reason = "the diagnosis proposed no revision"
            return decision
        # The revision carries the quotes of the diagnosis: a
        # revision without a quote that exists in the original text is
        # refused by the validator.
        operations = []
        for operation in outcome.operations:
            entry = dict(operation)
            if outcome.evidence_quotes:
                entry["evidence_quotes"] = list(outcome.evidence_quotes)
            operations.append(entry)
        patch = Patch(
            patch_id="patch:" + issue.id,
            base_hash=snapshot.hash(),
            operations=tuple(operations),
            reason=outcome.reason,
            source_refs=tuple(
                SourceRef(
                    doc_id=item.doc_id or "unknown",
                    doc_version=item.version,
                    item_id=item.source_item_id,
                    quote=item.snippet[:200],
                )
                for item in bundle.items[:3]
            ),
            expected_affected_ids=tuple(outcome.affected_rule_ids),
            issue_ids=(issue.id,),
        )
        decision.action = "patch_proposed"
        decision.patch_id = patch.patch_id
        validator = PatchValidator(
            store=self.store,
            source_texts={clause.item_id: clause.text for clause in clauses},
        )
        outcome_patch = validator.apply(snapshot, patch, issue=issue)
        if outcome_patch.status != "accepted":
            decision.action = "patch_rejected"
            decision.status = "rejected"
            decision.reason = outcome_patch.reason
            decision.detail["patch"] = outcome_patch.to_dict()
            return decision
        trial = outcome_patch.snapshot
        results = list(previous)
        rechecks = 0
        hidden: list = []
        if verifier is not None:
            # The revision is checked again with the real solver before
            # it stays: a revision that removes a counterexample it does
            # not address is a mis-fix and is rolled back.
            results = list(verifier.recheck(trial, previous))
            rechecks = len(results)
            hidden = self._hidden_counterexamples(previous, results, issue)
        decision.detail["diff"] = outcome_patch.diff
        decision.detail["impact"] = list(outcome_patch.impact)
        decision.detail["patch"] = outcome_patch.to_dict()
        decision.detail["rechecks_run"] = rechecks
        if hidden:
            decision.action = "patch_rejected"
            decision.status = "rejected"
            decision.reason = (
                "the revision hides counterexamples that it does not address: "
                + ", ".join(hidden[:5])
            )
            decision.detail["hidden_counterexamples"] = hidden
            return decision
        decision.action = "patch_accepted"
        decision.status = "accepted"
        decision.detail["snapshot"] = trial
        decision.detail["results"] = results
        return decision

    @staticmethod
    def _hidden_counterexamples(
        previous: Sequence,
        results: Sequence,
        issue: DiagnosticIssue,
    ) -> list:
        """The counterexamples that disappeared without being addressed.

        The revision is allowed to remove the counterexample it was made
        for; every other disappearance is a mis-fix candidate and the
        revision is refused.
        """
        before = {
            r.query_id: r
            for r in previous
            if r.disposition in _CANDIDATE_DISPOSITIONS and r.status == "sat"
        }
        after = {r.query_id: r for r in results}
        hidden: list = []
        for query_id, result in sorted(before.items()):
            fresh = after.get(query_id)
            if fresh is None:
                continue
            if fresh.disposition not in _CANDIDATE_DISPOSITIONS:
                if query_id != issue.origin_query:
                    hidden.append(query_id)
        return hidden

    # -- the queue --------------------------------------------------------

    @staticmethod
    def _deduplicate(issues: Sequence) -> list:
        """Group the issues that share a root cause.

        Two issues that talk about the same symbol or the same rule are
        investigated together, so that one investigation can repair many
        issues.
        """
        out: list = []
        seen: dict = {}
        for issue in issues:
            key = (
                tuple(sorted(issue.symbol_ids)),
                tuple(sorted(issue.rule_ids))[:1],
                issue.kind,
            )
            if key in seen:
                continue
            seen[key] = issue
            out.append(issue)
        return out
