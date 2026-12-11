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


def _alignment_basis(snapshot: Optional[KnowledgeSnapshot]) -> tuple:
    """The identity of the symbols an alignment view belongs to.

    Two snapshots with the same basis share their alignment view: the
    local ids and the canonical ids did not change, so the view is
    still valid and no model has to be called again.
    """
    if snapshot is None:
        return ()
    return (
        tuple(concept.id for concept in snapshot.canonical_symbols),
        tuple(
            (record.local_id, record.canonical_id)
            for record in snapshot.local_to_canonical
        ),
    )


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
        #: the parameter permutations of the alignment view
        self.argument_maps: dict = {}
        #: the identity of the symbols the alignment view belongs to
        self._alignment_basis: tuple = ()
        #: the M2 machinery that rebuilds the alignment view of a snapshot
        self.aligner: Optional[Any] = None
        self.external_items: dict = {}

    def set_alignment(
        self,
        mapping: dict,
        argument_maps: Optional[dict] = None,
        snapshot: Optional[KnowledgeSnapshot] = None,
    ) -> None:
        """The alignment view of the independent formalisation.

        The view is stated explicitly and never as a side effect of a
        check: a temporary hypothesis must not become the formal
        alignment of the run.
        """
        self.mapping = dict(mapping)
        self.argument_maps = dict(argument_maps or {})
        self._alignment_basis = _alignment_basis(snapshot)

    def alignment_for(
        self,
        snapshot: KnowledgeSnapshot,
        bundles_b: Optional[Sequence[LocalBundle]] = None,
    ) -> tuple:
        """The alignment view that belongs to a snapshot.

        A trial of the optimiser has its own knowledge base and
        therefore its own alignment: the view of the previous snapshot
        would talk about symbols that no longer exist.  When the
        identity of the symbols did not change, the view is still valid
        and no model is called again.  The alignment of a trial is
        never stored as the formal alignment of the run.
        """
        if self.aligner is None:
            return self.mapping, self.argument_maps
        if self._alignment_basis and _alignment_basis(snapshot) == self._alignment_basis:
            return self.mapping, self.argument_maps
        view = self.aligner(
            snapshot, list(bundles_b if bundles_b is not None else self.bundles_b)
        )
        return (
            dict(getattr(view, "mapping", {}) or {}),
            dict(getattr(view, "argument_mappings", {}) or {}),
        )

    # -- the two verification tasks --------------------------------------

    def check_equivalence(
        self,
        snapshot: KnowledgeSnapshot,
        bundles_b: Sequence[LocalBundle],
        *,
        mapping: Optional[dict] = None,
        argument_maps: Optional[dict] = None,
        artifact_name: str = "equivalence.F0.json",
        only_items: Optional[Sequence[str]] = None,
    ) -> list:
        """Compare the two independent formalisations.

        The name of the artefact carries the checkpoint, so that the
        result of the first comparison and the result of the recheck
        after the fidelity loop are two different files: an artefact is
        never overwritten by a later run of the same task.

        Without a mapping the view of the current knowledge base is
        used, so that a recheck never compares with the alignment of an
        older snapshot.
        """
        if mapping is None:
            mapping, argument_maps = self.alignment_for(snapshot, bundles_b)
        elif argument_maps is None:
            argument_maps = self.argument_maps
        results = check_equivalence(
            snapshot,
            list(self.bundles_a),
            list(bundles_b),
            mapping=mapping,
            argument_maps=argument_maps,
            solver=self.solver,
            artifact_dir=self.artifact_dir,
            only_items=only_items,
        )
        self.bundles_b = list(bundles_b)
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
        items: Optional[dict] = None,
        only_items: Optional[Sequence[str]] = None,
    ) -> list:
        """Verify every external target against the whole internal domain.

        only_items restricts the targets that are checked; the domain
        stays whole.  items replaces the frozen item list of the run, for
        a trial that has to answer the same queries as the formal run.
        """
        results = check_compliance(
            snapshot,
            solver=self.solver,
            artifact_dir=self.artifact_dir,
            items=self.external_items if items is None else items,
            only_items=only_items,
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
            mapping, argument_maps = self.alignment_for(snapshot, self.bundles_b)
            results.extend(
                check_equivalence(
                    snapshot,
                    list(self.bundles_a),
                    list(self.bundles_b),
                    mapping=mapping,
                    argument_maps=argument_maps,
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
            if result.disposition in ("covered", "not_applicable"):
                continue
            if result.disposition == "scope_condition":
                # The scope of a regulation is not a difference of the two
                # systems: it is the condition under which the obligations
                # of that regulation take effect.  There is nothing to
                # investigate here.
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
