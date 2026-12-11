"""V2 M4: the unified optimiser.

The same optimiser serves both loops.  The fidelity loop works on the
distinguishing counterexamples of the two independent formalisations; the
business loop works on the counterexamples of the comparison between the
internal and the external system.  Both use the same evidence
investigation, the same diagnosis, the same patch transaction and the
same recheck.

The optimiser has exactly three objects:

* the normalisation of the concepts: merge, split, rebind;
* the completion of the logical relations: definitions, relations,
  applicability;
* the revision of the formalisation of a clause.

A real difference between the two systems and an unresolved question are
findings, not objects of optimisation.  They are kept.

The sensitivity analysis drives the loop: a pending semantic whose
adoption changes a query result is investigated first, a pending
semantic that provably changes nothing under the tested models is
deferred with the reason recorded, and a pending semantic that could not
be decided stays unresolved and is never skipped.  A direct logic error
of a clause is always investigated, whatever the analysis says about the
pending semantics around it.

The sensitivity analysis orders the investigation of the unknown
relations around an issue.  It never decides an issue, and it never
postpones one:

* an issue whose query was not decided is investigated.  The absence of
  a calculation is not the evidence that nothing changes, and a
  deferral that claims that no result moved is not true of a query that
  produced no result at all;
* an issue that the diagnosis read as a formalisation error, or as a
  real difference with a verified quote of the source text, is
  investigated.  A revision that the text already decides is not
  blocked by a trial that did not move the solver result.

After an accepted revision the diagnostics of the phase are generated
again from the latest check results, the sensitivity analysis is redone
for the affected items, and the new problems enter the next round.  A
problem that is solved leaves the queue without a second model call.

The loop stops when there is no executable revision left, when a
revision does not make progress, or when the budget of the phase is
exhausted.  The reason is recorded; the run is never declared
successful by the number of disappearing counterexamples.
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
from ..core.rewrite import collect_symbols
from ..core.types import SourceRef
from .diagnose import Diagnoser, items_of, rule_payload, target_rule_ids
from .evidence import EvidenceProvider
from .patches import PatchValidator
from .sensitivity import (
    SCHEDULE_DEFER,
    SCHEDULE_INVESTIGATE,
    SCHEDULE_UNRESOLVED,
    SensitivityAnalyzer,
)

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

#: The rank of the scheduling decisions.
_SCHEDULE_RANK = {
    SCHEDULE_INVESTIGATE: 3,
    SCHEDULE_UNRESOLVED: 2,
    SCHEDULE_DEFER: 1,
    "": 0,
}

#: The statuses of a query that the solver decided.  A query that
#: was not decided cannot be insensitive: there is no result that a
#: pending semantic could have left alone.
_DECIDED_STATUSES = ("sat", "unsat")

#: The priority of the issues of the queue.
_QUEUE_PRIORITY = {
    "investigate_first": 0,
    "normal": 1,
    "unresolved_pending": 2,
}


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
    #: the operations of the proposed revision
    operations: list = field(default_factory=list)
    #: the issues the revision was made for
    issue_ids: list = field(default_factory=list)
    #: the provenance of the revision
    source_refs: list = field(default_factory=list)
    rejected_reason: str = ""
    #: the place of the issue in the queue of the round
    queue_position: int = -1
    #: the number of model calls the issue cost
    model_calls: int = 0
    #: the scheduling decision that put the issue in the queue
    scheduling: str = ""
    #: the hashes of the knowledge base before and after the issue
    before_hash: str = ""
    after_hash: str = ""
    #: the revised knowledge base; it is never serialised
    snapshot: Any = None

    def to_dict(self) -> dict:
        return {
            "issue_id": self.issue_id,
            "classification": self.classification,
            "action": self.action,
            "reason": self.reason,
            "patch_id": self.patch_id,
            "status": self.status,
            "evidence": _safe(list(self.evidence)),
            "detail": _safe(dict(self.detail)),
            "operations": _safe(list(self.operations)),
            "issue_ids": list(self.issue_ids),
            "source_refs": _safe(list(self.source_refs)),
            "rejected_reason": self.rejected_reason,
            "queue_position": self.queue_position,
            "model_calls": self.model_calls,
            "scheduling": self.scheduling,
            "before_hash": self.before_hash,
            "after_hash": self.after_hash,
        }

    def model_dump(self, mode: str = "python") -> dict:
        """The record of the decision, in the shape the report reads."""
        return self.to_dict()


def _safe(value: Any) -> Any:
    """A JSON friendly copy of a value of the decision."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe(item) for item in value]
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(mode="json")
        except Exception:  # noqa: BLE001
            return str(value)
    return str(value)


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
        #: the queries whose difference was confirmed to be real
        self._confirmed_real: set = set()
        #: the diagnosis of every issue the optimiser has read, by issue
        #: id: the classification and whether the diagnosis cited a
        #: verified quote of the source text
        self._diagnoses: dict = {}
        #: the verifier of the current phase
        self._verifier = None
        #: the pending bindings of the alignment of the second formalisation
        self._alignment_pending: list = []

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
        sensitivity: Sequence = (),
        previous_results: Sequence = (),
        alignment_pending: Sequence = (),
    ) -> tuple:
        """Run the optimisation loop of one phase.

        The sensitivity outcomes decide the queue: they say which
        pending semantics are investigated first, which are deferred and
        which stay unresolved.  Every accepted revision is rechecked
        against the real solver before it stays in the knowledge base.

        The arguments are:

        * snapshot: the knowledge base the phase starts from;
        * issues: the diagnostic issues of the phase;
        * phase: "fidelity" or "compliance";
        * clauses: the frozen clauses, for the evidence;
        * verifier: the M3 facade;
        * sensitivity: the outcomes of the sensitivity analysis of this
          phase.  They are the scheduling input of the queue and they
          are handed over in the order the analysis produced them;
        * previous_results: the check results of the phase, the
          baseline of every comparison;
        * alignment_pending: the pending bindings of the alignment of
          the second formalisation.
        """
        started = time.perf_counter()
        decisions: list = []
        rounds: list = []
        current = snapshot
        previous = list(previous_results)
        self._verifier = verifier
        self._alignment_pending = list(alignment_pending)
        records = _sensitivity_records(sensitivity)
        # The pending semantics that an issue covers keep their cover for
        # the whole phase: a pending that was already investigated is not
        # turned into a new issue in a later round of the same phase.
        covered_pending: set = set()
        queue, schedule, _created = self._schedule(
            issues, records, current, previous, phase, covered_pending
        )
        decided: set = set()
        decisions.extend(_deferred_decisions(schedule, current, decided))
        processed: set = set()
        max_rounds = max(int(self.config.max_rounds_per_phase), 1) + len(queue) + 2
        for round_index in range(1, max_rounds + 1):
            if not queue:
                break
            input_hash = current.hash()
            round_decisions: list = []
            accepted = 0
            notes = [
                "queue: " + ", ".join(issue.id for issue in queue),
            ]
            for position, issue in enumerate(queue):
                if issue.id in processed:
                    # a duplicate issue: it is stopped and kept
                    # unresolved, and it costs no model call
                    decision = Decision(
                        issue_id=issue.id,
                        action="duplicate",
                        status="unresolved",
                        reason="the issue was already handled in this phase",
                        queue_position=position,
                        before_hash=current.hash(),
                        after_hash=current.hash(),
                    )
                    decisions.append(decision)
                    round_decisions.append(decision)
                    continue
                decision = self._process(
                    current,
                    issue,
                    phase=phase,
                    clauses=clauses,
                    verifier=verifier,
                    previous=previous,
                    queue_position=position,
                )
                decisions.append(decision)
                round_decisions.append(decision)
                processed.add(issue.id)
                if decision.action == "patch_accepted":
                    current = decision.snapshot
                    previous = decision.detail.get("results", previous)
                    accepted += 1
                    break
            notes.append(
                "model calls: " + str(sum(d.model_calls for d in decisions))
            )
            rounds.append(
                OptimizationRound(
                    round_index=round_index,
                    phase=phase,
                    input_snapshot_hash=input_hash,
                    output_snapshot_hash=current.hash(),
                    issues_in=len(queue),
                    issues_handled=len(round_decisions),
                    patches_proposed=sum(
                        1 for d in round_decisions if d.action == "patch_proposed"
                    ),
                    patches_accepted=accepted,
                    patches_rejected=sum(
                        1 for d in round_decisions if d.action == "patch_rejected"
                    ),
                    rechecks_run=sum(
                        int(d.detail.get("rechecks_run", 0)) for d in round_decisions
                    ),
                    unresolved=sum(
                        1
                        for d in round_decisions
                        if d.status in ("unresolved", "no_action", "under_review")
                    ),
                    elapsed_s=round(time.perf_counter() - started, 2),
                    stop_reason="",
                    notes=tuple(notes),
                )
            )
            if accepted == 0:
                # no executable revision was left: the issues that are
                # still open stay unresolved and the loop stops
                break
            # The diagnostics of the phase are generated again from the
            # latest check results, and the sensitivity analysis is
            # redone for the items the revision touched.
            fresh = self._regenerate_issues(verifier, previous, phase)
            records = self._reanalyse(
                current, previous, phase, records, round_decisions
            )
            queue, schedule, _created = self._schedule(
                fresh, records, current, previous, phase, covered_pending
            )
            decisions.extend(_deferred_decisions(schedule, current, decided))
        if rounds:
            rounds[-1].stop_reason = (
                "no executable revision was left"
                if not queue
                else "the round budget was reached"
            )
        return current, decisions, rounds

    # -- the scheduling ---------------------------------------------------

    def _schedule(
        self,
        issues: Sequence[DiagnosticIssue],
        records: Sequence[dict],
        snapshot: KnowledgeSnapshot,
        previous: Sequence,
        phase: str,
        covered_pending: Optional[set] = None,
    ) -> tuple:
        """The queue of the round, from the outcomes of the analysis.

        A pending semantic whose adoption changes a result is
        investigated first, and it creates a diagnostic issue when no
        issue covers it yet.  A pending semantic that changes nothing
        under the tested models defers the issues that only depend on
        it.  A pending semantic that could not be decided keeps its
        issues in the queue: it is not skipped.
        """
        by_pending: dict = {}
        for record in records:
            pending_id = str(record.get("pending_id") or "")
            if not pending_id:
                continue
            current = by_pending.get(pending_id)
            rank = _SCHEDULE_RANK.get(str(record.get("scheduling") or ""), 0)
            if current is None or rank > _SCHEDULE_RANK.get(
                str(current.get("scheduling") or ""), 0
            ):
                by_pending[pending_id] = record
        dispositions = {result.query_id: result.disposition for result in previous}
        statuses = {result.query_id: result.status for result in previous}
        queue: list = []
        schedule: list = []
        covered: set = covered_pending if covered_pending is not None else set()
        for issue in issues:
            relevant = self._relevant_pending(issue, by_pending, snapshot)
            action = "normal"
            reason = "the issue was not touched by the sensitivity analysis"
            schedulings = [str(record.get("scheduling") or "") for record in relevant]
            if relevant:
                if SCHEDULE_INVESTIGATE in schedulings:
                    action = "investigate_first"
                    reason = (
                        "a pending semantic of this issue changes the result of a query"
                    )
                elif all(s == SCHEDULE_DEFER for s in schedulings):
                    if self._deferrable(issue, dispositions, statuses):
                        action = "defer"
                        reason = (
                            "the pending semantics of this issue do not change any "
                            "result under the tested models"
                        )
                    else:
                        reason = (
                            "the pending semantics of this issue do not change any "
                            "result, but the issue is a direct difference of the "
                            "formalisation and is investigated anyway"
                        )
                elif SCHEDULE_UNRESOLVED in schedulings:
                    action = "unresolved_pending"
                    reason = (
                        "a pending semantic of this issue could not be decided; the "
                        "issue is investigated and stays unresolved"
                    )
            elif self._deferrable(issue, dispositions, statuses):
                # No pending semantic touches this issue and the query it
                # comes from was decided: the issue waits for the
                # pending semantics and costs no model call.
                action = "defer"
                reason = (
                    "the pending semantics of this issue do not change any "
                    "result under the tested models"
                )
            if action == "defer":
                # The analysis orders the investigation of the unknown
                # relations; it never postpones an issue that the text
                # itself decides.
                veto = self._diagnosis_veto(issue)
                if veto:
                    action = "normal"
                    reason = veto
            for record in relevant:
                covered.add(str(record.get("pending_id") or ""))
            schedule.append(
                {
                    "issue_id": issue.id,
                    "action": action,
                    "reason": reason,
                    "pending_ids": [
                        str(record.get("pending_id") or "") for record in relevant
                    ],
                }
            )
            if action == "defer":
                continue
            queue.append((_QUEUE_PRIORITY.get(action, 1), issue))
        # a sensitive pending semantic that no issue covers creates one
        created: list = []
        for pending_id, record in sorted(by_pending.items()):
            if str(record.get("scheduling") or "") != SCHEDULE_INVESTIGATE:
                continue
            if pending_id in covered:
                continue
            affected = [str(x) for x in (record.get("affected_queries") or [])]
            issue = DiagnosticIssue(
                id="issue:sensitivity:" + pending_id,
                kind="unresolved",
                phase=phase,
                snapshot_hash=snapshot.hash(),
                origin_query=affected[0] if affected else "",
                rule_ids=tuple(
                    dict.fromkeys(
                        [str(x) for x in (record.get("rule_ids") or ())]
                        + [str(x) for x in (record.get("affected_rule_ids") or ())]
                    )
                ),
                symbol_ids=tuple(str(x) for x in (record.get("symbol_ids") or ())),
                detail=(
                    "the sensitivity analysis found that the hypothesis changes the "
                    "result of " + (", ".join(affected) if affected else "a query")
                ),
                status="open",
            )
            created.append(issue)
            queue.append((_QUEUE_PRIORITY["investigate_first"], issue))
            schedule.append(
                {
                    "issue_id": issue.id,
                    "action": "created",
                    "reason": "the pending semantic changes the result of a query",
                    "pending_ids": [pending_id],
                }
            )
        queue.sort(key=lambda entry: entry[0])
        return [issue for _, issue in queue], schedule, created

    def _relevant_pending(
        self,
        issue: DiagnosticIssue,
        by_pending: dict,
        snapshot: KnowledgeSnapshot,
    ) -> list:
        """The pending semantics that bear on an issue."""
        rules_by_id = {
            rule.rule_id: rule
            for rule in list(snapshot.i_norms)
            + list(snapshot.e_norms)
            + list(snapshot.unsupported_norms)
        }
        symbols: set = set(issue.symbol_ids)
        for rule_id in issue.rule_ids:
            rule = rules_by_id.get(rule_id)
            if rule is None:
                continue
            for expr in rule.all_exprs():
                collect_symbols(expr, symbols)
        rule_ids = set(issue.rule_ids)
        out: list = []
        for pending_id, record in by_pending.items():
            record_symbols = set(str(x) for x in (record.get("symbol_ids") or ()))
            record_rules = set(str(x) for x in (record.get("rule_ids") or ()))
            if (record_symbols & symbols) or (record_rules & rule_ids):
                out.append(record)
        return out

    @staticmethod
    def _deferrable(
        issue: DiagnosticIssue,
        dispositions: dict,
        statuses: Optional[dict] = None,
    ) -> bool:
        """Can this issue wait for the pending semantics around it?

        A missing binding is a question about the modelling and not about
        a pending semantic: it is investigated, because the binding and
        the modelling are what the issue is about.  A direct difference of
        the formalisation is investigated whatever the analysis says.

        An issue whose query was not decided is investigated as well: the
        absence of a calculation is not the evidence that nothing
        changes, and a binding that is missing is exactly the kind of
        question that the analysis of the pending semantics does not
        answer.  A deferral that says that no result moved is not true
        of a query that produced no result at all, so the status of the
        query decides it too.
        """
        disposition = dispositions.get(issue.origin_query, "")
        if disposition in ("not_aligned", "not_comparable"):
            return False
        if issue.kind in ("not_aligned", "not_comparable"):
            return False
        if not disposition:
            return False
        if statuses is not None:
            status = str(statuses.get(issue.origin_query, "") or "")
            if status not in _DECIDED_STATUSES:
                # The query was not decided: there is no result that a
                # pending semantic could have left alone.
                return False
        return issue.kind == "unresolved"

    def _diagnosis_veto(self, issue: DiagnosticIssue) -> str:
        """Why the issue may not wait for the pending semantics.

        A formalisation error that the text decides, and a real
        difference that the text backs with a quote, are findings and
        not questions about an unknown relation.  A sensitivity trial
        that did not move the solver result does not postpone them.
        """
        record = self._diagnoses.get(issue.id)
        if not record:
            return ""
        classification = str(record.get("classification") or "")
        if classification not in ("formalization_error", "real_difference"):
            return ""
        if not record.get("quoted"):
            return ""
        return (
            "the diagnosis read this issue as a "
            + classification
            + " with a verified quote of the source text, so a sensitivity "
            + "trial that did not move the result does not postpone it"
        )

    def _independent_rules(self, issue: DiagnosticIssue, verifier: Any) -> list:
        """The rules of the independent formalisation of the clause.

        They are real rules of the domain: the optimiser has to be able
        to name them, and a local symbol of the independent version that
        has no binding yet is what a rebind has to bind.
        """
        items = items_of(issue)
        out: list = []
        if verifier is None:
            return out
        for bundle in list(getattr(verifier, "bundles_b", []) or []):
            if items and bundle.item_id not in items:
                continue
            for rule in bundle.rules:
                out.append(rule)
        return out

    def _formalisations(
        self, issue: DiagnosticIssue, snapshot: KnowledgeSnapshot, verifier: Any
    ) -> dict:
        """The two readings of the clause of the issue.

        The diagnosis compares the two versions of the clause: the
        current knowledge base and the independent formalisation.  Without
        them the model has the ids of the rules and nothing else.
        """
        items = items_of(issue)
        current: list = []
        seen: set = set()
        targets = set(target_rule_ids(issue))
        for rule in list(snapshot.i_norms) + list(snapshot.e_norms):
            if rule.rule_id in targets:
                current.append(rule_payload(rule))
                seen.add(rule.rule_id)
        for rule in list(snapshot.i_norms) + list(snapshot.e_norms):
            if items and not (set(rule.item_ids) & items):
                continue
            if rule.rule_id in seen:
                continue
            current.append(rule_payload(rule))
            seen.add(rule.rule_id)
            if len(current) >= 12:
                break
        independent: list = []
        if verifier is not None:
            for bundle in list(getattr(verifier, "bundles_b", []) or []):
                if items and bundle.item_id not in items:
                    continue
                for rule in bundle.rules:
                    independent.append(rule_payload(rule))
                if len(independent) >= 12:
                    break
        return {"current": current, "independent": independent[:12]}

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
        queue_position: int = -1,
    ) -> Decision:
        decision = Decision(
            issue_id=issue.id,
            queue_position=queue_position,
            issue_ids=[issue.id],
            before_hash=snapshot.hash(),
        )
        evidence = EvidenceProvider(clauses, snapshot=snapshot, limit=self.config.evidence_snippets)
        bundle = evidence.gather(issue)
        decision.evidence = [item.to_dict() for item in bundle.items]
        if not bundle.items:
            if issue.kind == "cross_policy_counterexample":
                # A business counterexample without evidence is not a
                # confirmed difference: it stays an undecided candidate.
                # The knowledge base is not revised and the difference is
                # not reported as a finding of the two systems.
                decision.classification = "insufficient_evidence"
                decision.action = "kept"
                decision.status = "unresolved"
                decision.reason = (
                    "no evidence was found in the frozen domain; "
                    "the counterexample stays an undecided candidate and is not "
                    "reported as a confirmed difference"
                )
            else:
                decision.action = "stopped"
                decision.status = "unresolved"
                decision.reason = (
                    "no evidence was found in the frozen domain; "
                    "the issue is stopped and kept unresolved"
                )
            decision.after_hash = snapshot.hash()
            return decision
        # The rules of the items of the issue that do not type check
        # are revision targets: they are kept in the knowledge base, and
        # the diagnosis has to see them and be able to name them, or the
        # gap could never be repaired.
        issue, unsupported_targets = _with_unsupported_targets(issue, snapshot)
        decision.detail["unsupported_targets"] = unsupported_targets
        diagnoser = Diagnoser(self.client(), store=self.store)
        outcome = diagnoser.diagnose(
            issue,
            evidence_text=bundle.text(),
            snapshot=snapshot,
            formalisations=self._formalisations(issue, snapshot, verifier),
        )
        decision.model_calls = 1
        decision.classification = outcome.classification
        decision.reason = outcome.reason
        decision.detail["diagnosis"] = outcome.to_dict()
        # The diagnosis is kept: a formalisation error that the text
        # decides is never postponed by a sensitivity trial, not even in
        # a later round of the same phase.
        self._diagnoses[issue.id] = {
            "classification": outcome.classification,
            "quoted": _quotes_verified(outcome, bundle),
        }
        if outcome.classification == "real_difference" and not _quotes_verified(outcome, bundle):
            # A difference that cites no quote of the source text is not a
            # confirmed difference: it is an undecided candidate.
            decision.classification = "insufficient_evidence"
            decision.reason = (
                outcome.reason
                + " | the difference cites no verified evidence of the frozen "
                "domain, so it stays an undecided candidate"
            )
            decision.detail["diagnosis"]["classification"] = "insufficient_evidence"
        if decision.classification in ("real_difference", "unresolved", "insufficient_evidence"):
            decision.action = "kept"
            decision.status = (
                "kept" if decision.classification == "real_difference" else "unresolved"
            )
            if decision.classification == "real_difference":
                # The model may explain a difference wrongly.  Its
                # explanation is kept as an evidence-backed candidate and
                # not as a confirmed difference: only an independent
                # confirmation has the standing that a later revision may
                # not remove.  Otherwise an early misjudgement of the
                # model would block the later and correct completion of
                # the shared knowledge.
                decision.detail["confirmation"] = "model_candidate"
                decision.detail["diagnosis"]["confirmation"] = "model_candidate"
                decision.reason = (
                    decision.reason
                    + " | the difference is an evidence-backed candidate of the "
                    + "model and not an independently confirmed one"
                )
            decision.after_hash = snapshot.hash()
            return decision
        if not outcome.operations:
            decision.action = "no_action"
            decision.status = "no_action"
            decision.reason = "the diagnosis proposed no revision"
            decision.after_hash = snapshot.hash()
            return decision
        operations = _operations_with_evidence(outcome, bundle)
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
        decision.operations = [dict(operation) for operation in operations]
        decision.source_refs = [
            {
                "doc_id": item.doc_id,
                "doc_version": item.version,
                "item_id": item.source_item_id,
                "quote": item.snippet[:200],
            }
            for item in bundle.items[:3]
        ]
        independent = self._independent_rules(issue, verifier)
        known_local = set()
        for rule in independent:
            for binder in rule.binders:
                if binder.concept_id:
                    known_local.add(str(binder.concept_id))
        validator = PatchValidator(
            store=self.store,
            source_texts={clause.item_id: clause.text for clause in clauses},
            solver_timeout_ms=self.solver_timeout_ms,
            independent_rules=independent,
            known_local_ids=sorted(known_local),
            # the alignment of the independent formalisation: the revised
            # rules of the second version are realigned through it before
            # the solver reads them.
            alignment_mapping=dict(getattr(verifier, "mapping", {}) or {}),
        )
        outcome_patch = validator.apply(snapshot, patch, issue=issue)
        decision.detail["patch"] = outcome_patch.to_dict()
        if outcome_patch.status != "accepted":
            decision.action = "patch_rejected"
            decision.status = "rejected"
            decision.reason = outcome_patch.reason
            decision.rejected_reason = outcome_patch.reason
            decision.after_hash = snapshot.hash()
            return decision
        trial = outcome_patch.snapshot
        decision.detail["diff"] = outcome_patch.diff
        decision.detail["impact"] = list(outcome_patch.impact)
        decision.detail["symbols"] = sorted(_symbols_of_operations(operations))
        results = list(previous)
        rechecks = 0
        if verifier is not None:
            # The revision is checked again with the real solver before
            # it stays: a revision that removes a counterexample it does
            # not address is not committed blindly.
            results, error = self._recheck(verifier, trial, previous, phase, patch.patch_id)
            if error:
                decision.action = "patch_rejected"
                decision.status = "rejected"
                decision.reason = error
                decision.rejected_reason = error
                decision.after_hash = snapshot.hash()
                return decision
            rechecks = len(results)
            affected = self._affected_targets(
                snapshot, previous, results, issue, outcome, operations
            )
            decision.detail["affected_targets"] = affected
            confirmed = [
                target
                for target in affected
                if target["disappeared"] and target["confirmed_real"]
            ]
            if confirmed:
                decision.action = "patch_rejected"
                decision.status = "rejected"
                decision.reason = (
                    "the revision would hide a confirmed real difference: "
                    + ", ".join(target["query_id"] for target in confirmed)
                )
                decision.rejected_reason = decision.reason
                decision.detail["hidden_counterexamples"] = [
                    target["query_id"] for target in confirmed
                ]
                decision.after_hash = snapshot.hash()
                return decision
            hidden = [
                target
                for target in affected
                if target["disappeared"] and not target["explained"]
            ]
            if hidden:
                # The revision removes a counterexample it does not
                # address: the counterexample is hidden, not repaired,
                # and the revision is rolled back.
                decision.action = "patch_rejected"
                decision.status = "rejected"
                decision.reason = (
                    "the revision hides a counterexample it does not address: "
                    + ", ".join(target["query_id"] for target in hidden)
                )
                decision.rejected_reason = decision.reason
                decision.detail["hidden_counterexamples"] = [
                    target["query_id"] for target in hidden
                ]
                decision.after_hash = snapshot.hash()
                return decision
            unexplained = [
                target
                for target in affected
                if not target["explained"]
                and (
                    target["before"]["disposition"] in _CANDIDATE_DISPOSITIONS
                    or target["after"]["disposition"] in _CANDIDATE_DISPOSITIONS
                )
                and (
                    target["changed"]
                    or _touches_the_shared_knowledge(operations, snapshot)
                )
            ]
            if unexplained:
                # The effect on the other targets is not known: the
                # revision goes under review instead of being accepted or
                # rejected blindly.  No target is dropped.
                decision.action = "patch_under_review"
                decision.status = "under_review"
                decision.reason = (
                    "the revision changes the result of a target it does not address: "
                    + ", ".join(target["query_id"] for target in unexplained)
                    + "; the revision goes under review"
                )
                decision.detail["unexplained_effects"] = [
                    target["query_id"] for target in unexplained
                ]
                decision.detail["hidden_counterexamples"] = [
                    target["query_id"] for target in unexplained
                ]
                decision.detail["review"] = {
                    "trial_snapshot_hash": trial.hash(),
                    "affected_targets": affected,
                }
                decision.after_hash = snapshot.hash()
                return decision
        decision.action = "patch_accepted"
        decision.status = "accepted"
        decision.snapshot = trial
        decision.detail["rechecks_run"] = rechecks
        decision.detail["results"] = results
        decision.after_hash = trial.hash()
        return decision

    # -- the recheck ------------------------------------------------------

    def _recheck(
        self,
        verifier: Any,
        trial: KnowledgeSnapshot,
        previous: Sequence,
        phase: str,
        patch_id: str,
    ) -> tuple:
        """Compute the checks again on the revised knowledge base.

        The fidelity phase asks the equivalence questions only: the
        compliance check belongs to the business phase and must not run
        early.  The business phase computes both.
        """
        try:
            if phase == "fidelity":
                bundles_a = list(getattr(verifier, "bundles_a", []) or [])
                bundles_b = list(getattr(verifier, "bundles_b", []) or [])
                if bundles_a and bundles_b:
                    # The trial has its own knowledge base, so it has
                    # its own alignment: the view of the previous
                    # snapshot would talk about symbols that no longer
                    # exist.
                    results = verifier.check_equivalence(
                        trial,
                        bundles_b,
                        artifact_name="recheck.fidelity." + patch_id + ".json",
                    )
                    return list(results), ""
            results = verifier.recheck(
                trial, previous, artifact_name="recheck." + patch_id + ".json"
            )
        except Exception as exc:  # noqa: BLE001
            return list(previous), (
                "the revision could not be checked again: "
                + type(exc).__name__
                + ": "
                + str(exc)[:200]
            )
        return list(results), ""

    # -- the affected targets ------------------------------------------------

    def _affected_targets(
        self,
        snapshot: KnowledgeSnapshot,
        previous: Sequence,
        results: Sequence,
        issue: DiagnosticIssue,
        diagnosis: Any,
        operations: Sequence,
    ) -> list:
        """Every target the revision changed.

        No target is dropped: the ones that were explained by the
        revision, the ones that share its root cause and the ones whose
        effect is unknown are all recorded.
        """
        before = {result.query_id: result for result in previous}
        after = {result.query_id: result for result in results}
        rule_ids = set(getattr(diagnosis, "affected_rule_ids", []) or [])
        rule_ids.update(issue.rule_ids)
        rule_ids.update(_rule_ids_of_operations(operations))
        out: list = []
        for query_id, old in sorted(before.items()):
            new = after.get(query_id)
            if new is None:
                continue
            changed = (old.status, old.disposition) != (new.status, new.disposition)
            disappeared = (
                old.disposition in _CANDIDATE_DISPOSITIONS
                and new.disposition not in _CANDIDATE_DISPOSITIONS
            )
            explained = self._explains(query_id, old, issue, rule_ids)
            out.append(
                {
                    "query_id": query_id,
                    "before": {"status": old.status, "disposition": old.disposition},
                    "after": {"status": new.status, "disposition": new.disposition},
                    "changed": changed,
                    "disappeared": disappeared,
                    "explained": explained,
                    "confirmed_real": query_id in self._confirmed_real,
                    "target_rule_id": old.target_rule_id,
                }
            )
        return out

    def _explains(
        self,
        query_id: str,
        result: Any,
        issue: DiagnosticIssue,
        rule_ids: set,
    ) -> bool:
        """Does the revision explain the change of this target?

        The target of the revision is explained by definition.  Another
        target is explained when the issue names its rule: the issue
        states that the two counterexamples share one root cause, and
        the revision is allowed to repair both of them.  A rule that
        the revision itself revises is addressed by the revision.

        A target that the revision touches without the issue naming it
        is not explained.  The symbols of a concept are not a proof
        that the revision repaired this target, so they never explain
        it: an unexplained effect goes under review instead of being
        accepted or rejected blindly.
        """
        if query_id == issue.origin_query:
            return True
        target = result.target_rule_id if result is not None else ""
        if target and target in rule_ids:
            return True
        return False

    # -- the closed loop -----------------------------------------------------

    def _regenerate_issues(
        self, verifier: Any, results: Sequence, phase: str
    ) -> list:
        """The diagnostics of the phase, from the latest check results."""
        if verifier is None:
            return []
        equivalence = [result for result in results if result.type == "equivalence"]
        compliance = [result for result in results if result.type != "equivalence"]
        try:
            return list(verifier.collect_issues(equivalence, compliance, phase=phase))
        except Exception:  # noqa: BLE001
            return []

    def _reanalyse(
        self,
        snapshot: KnowledgeSnapshot,
        results: Sequence,
        phase: str,
        records: Sequence[dict],
        round_decisions: Sequence,
    ) -> list:
        """The sensitivity analysis again, for the items the revision touched."""
        pending = list(snapshot.pending_semantics)
        if not pending or self._verifier is None:
            return list(records)
        changed: set = set()
        for decision in round_decisions:
            changed.update(decision.detail.get("diff", {}).get("rules_changed", []))
        affected = pending
        if changed:
            rules_by_id = {
                rule.rule_id: rule for rule in list(snapshot.i_norms) + list(snapshot.e_norms)
            }
            symbols: set = set()
            for rule_id in changed:
                rule = rules_by_id.get(rule_id)
                if rule is None:
                    continue
                for expr in rule.all_exprs():
                    collect_symbols(expr, symbols)
            affected = [
                item
                for item in pending
                if set(item.symbol_ids) & symbols or set(item.rule_ids) & changed
            ]
            if not affected:
                return list(records)
        analyzer = SensitivityAnalyzer(
            solver_timeout_ms=self.solver_timeout_ms,
            budget=int(self.config.sensitivity_budget),
            max_combinations=int(self.config.max_joint_combinations),
            max_candidates=int(self.config.max_candidates_per_pending),
            store=self.store,
        )
        try:
            outcomes = analyzer.analyse(
                snapshot,
                affected,
                results,
                verifier=self._verifier,
                phase=phase,
                alignment_pending=self._alignment_pending,
            )
        except Exception:  # noqa: BLE001
            return list(records)
        return [outcome.to_dict() for outcome in outcomes]


# --------------------------------------------------------------------- helpers


def _deferred_decisions(schedule: Sequence[dict], snapshot: Any, decided: set) -> list:
    """The decisions of the issues the analysis deferred.

    A deferred issue is not skipped: it ends in a state, and the reason
    of the deferral is recorded.
    """
    out: list = []
    for entry in schedule:
        if str(entry.get("action")) != "defer":
            continue
        issue_id = str(entry.get("issue_id") or "")
        if not issue_id or issue_id in decided:
            continue
        decided.add(issue_id)
        out.append(
            Decision(
                issue_id=issue_id,
                action="deferred",
                status="deferred",
                reason=str(entry.get("reason") or ""),
                scheduling="defer",
                before_hash=snapshot.hash(),
                after_hash=snapshot.hash(),
            )
        )
    return out


def _sensitivity_records(sensitivity: Any) -> list:
    """The outcomes of the analysis, as plain records."""
    out: list = []
    for item in sensitivity or ():
        if isinstance(item, dict):
            out.append(dict(item))
            continue
        if hasattr(item, "to_dict"):
            out.append(dict(item.to_dict()))
            continue
        out.append(dict(item))
    return out


def _quotes_verified(outcome: Any, bundle: Any) -> bool:
    """Whether the diagnosis cites evidence of the frozen domain.

    A difference that cites no quote of the source text is not a
    confirmed difference: it stays an undecided candidate.  The quotes
    have to appear verbatim in the evidence that was given to the model.
    """
    quotes = [
        str(quote)
        for quote in (getattr(outcome, "evidence_quotes", []) or [])
        if str(quote).strip()
    ]
    if not quotes:
        return False
    texts = [item.snippet for item in (getattr(bundle, "items", []) or [])]
    return any(any(quote in text for text in texts) for quote in quotes)


def _with_unsupported_targets(issue: DiagnosticIssue, snapshot: Any) -> tuple:
    """The issue, with the rules of its items that do not type check.

    A rule that does not type check is not a valid rule of the library,
    but it is kept in the knowledge base and it is still a revision
    target: the diagnosis has to see it and be able to name it, or the
    gap could never be repaired.
    """
    items = items_of(issue)
    if not items:
        return issue, []
    targets = [
        rule
        for rule in list(getattr(snapshot, "unsupported_norms", ()) or ())
        if set(rule.item_ids) & items
    ]
    if not targets:
        return issue, []
    ids = list(issue.rule_ids)
    for rule in targets:
        if rule.rule_id not in ids:
            ids.append(rule.rule_id)
    return issue.model_copy(update={"rule_ids": tuple(ids)}), [
        rule.rule_id for rule in targets
    ]


def _operations_with_evidence(outcome: Any, bundle: Any) -> list:
    """The operations of the diagnosis, with the evidence they cite.

    Every operation names the source items its quotes come from, so
    that the transaction can check the evidence of this operation and
    not the evidence of another clause.
    """
    operations: list = []
    quotes = list(getattr(outcome, "evidence_quotes", []) or [])
    for operation in getattr(outcome, "operations", []) or []:
        if not isinstance(operation, dict):
            # A proposal that is not a structure cannot be applied and
            # cannot be read: it is dropped, and the issue stays open.
            continue
        entry = dict(operation)
        operation_quotes = list(entry.get("evidence_quotes") or []) or list(quotes)
        entry["evidence_quotes"] = operation_quotes
        item_ids: list = []
        for quote in operation_quotes:
            for item in bundle.items:
                if quote in item.snippet and item.source_item_id not in item_ids:
                    item_ids.append(item.source_item_id)
        entry["source_item_ids"] = item_ids
        if not str(entry.get("scope") or "").strip():
            # The scope of a revision that the model did not state is
            # the scope of the clauses its evidence comes from: the
            # revision is limited to the items it was read from, and
            # the transaction can still check it.
            entry["scope"] = ", ".join(item_ids) or "the whole knowledge base"
        operations.append(entry)
    return operations


def _touches_the_shared_knowledge(operations: Sequence, snapshot: Any) -> bool:
    """Whether the operations change the shared knowledge base.

    The shared knowledge base is the background of every query, so a
    revision of it can change the result of any target: the effect on
    an open candidate that the revision does not address is not
    isolated, and the revision goes under review.

    The independent formalisation of a clause is not the background of
    the other targets: it enters the comparison of that clause alone.
    A revision of it therefore only concerns the targets whose result
    really changed.
    """
    shared_rules = {
        rule.rule_id
        for rule in list(snapshot.i_norms)
        + list(snapshot.e_norms)
        + list(snapshot.unsupported_norms)
    }
    for operation in operations:
        op = str(operation.get("op") or "")
        if op in ("merge", "split", "rebind", "add_or_revise_definition", "relation"):
            return True
        if op == "revise_norm" and str(operation.get("lhs") or "") in shared_rules:
            return True
    return False


def _rule_ids_of_operations(operations: Sequence) -> set:
    """The rules the operations of a revision address directly."""
    out: set = set()
    for operation in operations:
        if str(operation.get("op") or "") != "revise_norm":
            continue
        rule_id = str(operation.get("lhs") or "")
        if rule_id:
            out.add(rule_id)
    return out


def _symbols_of_operations(operations: Sequence) -> set:
    """The symbols the operations of a revision touch.

    The symbols are recorded for the report: they say what the revision
    is about.  They never explain a change of a target, because a
    concept that two revisions share is not a proof that the second
    revision repaired the target of the first one.
    """
    out: set = set()
    for operation in operations:
        for key in ("lhs", "rhs"):
            value = operation.get(key)
            if value:
                out.add(str(value))
        detail = operation.get("detail")
        if isinstance(detail, dict):
            for key in ("symbol_id", "lhs", "rhs", "canonical_id"):
                value = detail.get(key)
                if value:
                    out.add(str(value))
    return out
