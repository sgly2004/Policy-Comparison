"""V2 M3: the verification service.

The facade of the module.  It owns the single Z3 backend, turns the
outcomes of the solver into the CheckResult records of the contract, and
collects the diagnostic issues that the optimiser consumes.

The two verification tasks are separated:

* check_equivalence compares the two independent formalisations of the
  same clause.  It produces a distinguishing counterexample when the two
  versions are not logically equivalent.
* check_compliance compares every external target with the whole internal
  domain.  It produces a business counterexample when the internal rules
  do not entail the external requirement.

A business counterexample is a model, not a verdict: the report says
"the internal rules do not entail the requirement under the given model",
never "the company is in breach".
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

from ..core.records import CheckResult, DiagnosticIssue, KnowledgeSnapshot, LocalBundle, Witness
from .compliance import check_compliance
from .equivalence import check_equivalence
from .solver import STATUS_SAT, STATUS_UNSAT, Z3Solver


class Verifier:
    """The M3 entry point."""

    def __init__(
        self,
        *,
        solver_timeout_ms: int = 10000,
        store: Any = None,
        artifact_dir: Optional[Path] = None,
    ) -> None:
        self.store = store
        self.artifact_dir = Path(artifact_dir) if artifact_dir else None
        self.solver = Z3Solver(
            timeout_ms=solver_timeout_ms,
            artifact_dir=self.artifact_dir,
            keep_smt2=bool(artifact_dir),
        )
        #: the role A bundles the equivalence check compares against
        self.bundles_a: list = []
        #: the role B bundles of the last equivalence check
        self.bundles_b: list = []
        #: the alignment view of the last equivalence check
        self.mapping: dict = {}
        self.external_items: dict = {}

    # -- the two verification tasks --------------------------------------

    def check_equivalence(
        self,
        snapshot: KnowledgeSnapshot,
        bundles_b: Sequence[LocalBundle],
        *,
        mapping: Optional[dict] = None,
        artifact_name: str = "equivalence.F0.json",
    ) -> list:
        """Compare the two independent formalisations.

        The name of the artefact carries the checkpoint, so that the
        result of the first comparison and the result of the recheck
        after the fidelity loop are two different files: an artefact is
        never overwritten by a later run of the same task.
        """
        results = check_equivalence(
            snapshot,
            list(self.bundles_a),
            list(bundles_b),
            mapping=mapping if mapping is not None else self.mapping,
            solver=self.solver,
            artifact_dir=self.artifact_dir,
        )
        self.bundles_b = list(bundles_b)
        if mapping is not None:
            self.mapping = dict(mapping)
        if self.store is not None:
            self.store.write_artifact(
                "verify",
                artifact_name,
                [r.model_dump(mode="json") for r in results],
            )
        return results

    def check_compliance(
        self,
        snapshot: KnowledgeSnapshot,
        *,
        artifact_name: str = "compliance.C0.json",
    ) -> list:
        """Verify every external target against the whole internal domain."""
        results = check_compliance(
            snapshot,
            solver=self.solver,
            artifact_dir=self.artifact_dir,
            items=self.external_items,
        )
        if self.store is not None:
            self.store.write_artifact(
                "verify",
                artifact_name,
                [r.model_dump(mode="json") for r in results],
            )
        return results

    # -- the recheck -----------------------------------------------------

    def recheck(
        self,
        snapshot: KnowledgeSnapshot,
        previous: Sequence = (),
        *,
        impacted: Optional[Sequence[str]] = None,
        artifact_name: str = "recheck.json",
    ) -> list:
        """Recompute the checks after a revision of the knowledge base.

        After a shared revision both verification tasks are recomputed,
        so that a revision can never hide an earlier counterexample.  The
        default is the full recomputation, which is what the contract
        asks for; a restricted recheck is only allowed when the caller
        states exactly which queries are impacted.
        """
        results: list = []
        if self.bundles_a and self.bundles_b:
            results.extend(
                check_equivalence(
                    snapshot,
                    list(self.bundles_a),
                    list(self.bundles_b),
                    mapping=self.mapping,
                    solver=self.solver,
                    artifact_dir=self.artifact_dir,
                )
            )
        results.extend(
            check_compliance(
                snapshot,
                solver=self.solver,
                artifact_dir=self.artifact_dir,
                items=self.external_items,
            )
        )
        if impacted:
            allowed = set(impacted)
            results = [r for r in results if r.query_id in allowed]
        if self.store is not None:
            self.store.write_artifact(
                "verify",
                artifact_name,
                [r.model_dump(mode="json") for r in results],
            )
        return results

    # -- the diagnostics --------------------------------------------------

    def collect_issues(
        self,
        equivalence: Sequence,
        compliance: Sequence,
        *,
        phase: str = "fidelity",
    ) -> list:
        """Turn the check results into the diagnostic issues of the contract."""
        issues: list = []
        for result in equivalence:
            if result.disposition in ("equivalent", "not_applicable"):
                continue
            if result.status == STATUS_SAT and result.disposition == "not_equivalent":
                kind = "formalization_disagreement"
            elif result.disposition == "not_aligned":
                kind = "unresolved"
            elif result.disposition == "missing_expression":
                kind = "formalization_disagreement"
            elif result.disposition == "modality_disagreement":
                kind = "formalization_disagreement"
            else:
                kind = "unresolved"
            issues.append(
                DiagnosticIssue(
                    id="issue:" + result.query_id,
                    kind=kind,
                    phase=phase,
                    snapshot_hash=result.snapshot_hash,
                    origin_query=result.query_id,
                    rule_ids=result.all_input_rule_ids,
                    symbol_ids=(),
                    witness=_witness_of(result),
                    evidence=(),
                    truth_values=(
                        {fact: True for fact in result.witness.described_facts}
                        if result.witness
                        else {}
                    ),
                    detail=result.note,
                    status="open",
                )
            )
        for result in compliance:
            if result.disposition in ("covered", "permission_respected", "not_applicable"):
                continue
            if result.status == STATUS_SAT and result.disposition == "gap_candidate":
                kind = "cross_policy_counterexample"
            elif result.disposition in ("conflict", "permission_restricted"):
                kind = "cross_policy_counterexample"
            elif result.disposition in ("inconsistent_background", "inconsistent_internal"):
                kind = "background_inconsistent"
            else:
                kind = "unresolved"
            issues.append(
                DiagnosticIssue(
                    id="issue:" + result.query_id,
                    kind=kind,
                    phase=phase,
                    snapshot_hash=result.snapshot_hash,
                    origin_query=result.query_id,
                    rule_ids=result.all_input_rule_ids,
                    symbol_ids=(),
                    witness=_witness_of(result),
                    evidence=(),
                    truth_values={},
                    detail=result.note,
                    status="open",
                )
            )
        if self.store is not None:
            self.store.write_artifact(
                "verify",
                "issues." + phase + ".json",
                [i.model_dump(mode="json") for i in issues],
            )
        return issues

    # -- the bookkeeping --------------------------------------------------

    def set_role_a(self, bundles: Sequence[LocalBundle]) -> None:
        """The role A bundles the equivalence check compares against."""
        self.bundles_a = list(bundles)


def _witness_of(result: CheckResult) -> Optional[Witness]:
    if not result.witness:
        return None
    return Witness.model_validate(result.witness)
