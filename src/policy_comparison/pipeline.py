"""V2: the one production orchestrator.

The pipeline is the only entry point of the whole system.  It owns the
state machine of Doc/V2-Architecture.md section 4:

    freeze -> formalize A -> canonicalize -> formalize B -> equivalence
    -> fidelity loop -> compliance -> business loop -> report

Every stage is recorded in the RunStore with its own fingerprint, so a
resumed run continues at the first stage whose result is not reusable and
never redoes a stage that is already done.  The stages share the same
data contract; there is no second, module specific pipeline.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from .config import RunConfig
from .core.records import CheckResult, KnowledgeSnapshot, LocalBundle, content_hash
from .core.source import AtomicClause
from .io.corpus import ContextResolver, CorpusReader, FrozenDomain, freeze_corpus
from .io.run_store import Fingerprint, RunStore


@dataclass
class StageResult:
    """The outcome of one stage."""

    name: str
    status: str
    fingerprint: str = ""
    elapsed_s: float = 0.0
    detail: dict = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "fingerprint": self.fingerprint,
            "elapsed_s": round(self.elapsed_s, 3),
            "detail": self.detail,
            "error": self.error,
        }


class Pipeline:
    """The orchestrator of one run."""

    def __init__(
        self,
        config: RunConfig,
        store: RunStore,
        *,
        data_root: Optional[Path] = None,
    ) -> None:
        self.config = config
        self.store = store
        self.data_root = Path(data_root or config.data_root)
        self.reader = CorpusReader(self.data_root)
        self.clauses: list = []
        self.domain: Optional[FrozenDomain] = None
        self.bundles_a: list = []
        self.bundles_b: list = []
        self.snapshot_k0: Optional[KnowledgeSnapshot] = None
        self.canonicalizer: Any = None
        self.alignment: Any = None
        self.snapshot_kf: Optional[KnowledgeSnapshot] = None
        self.snapshot_kfinal: Optional[KnowledgeSnapshot] = None
        self.equivalence_results: list = []
        self.compliance_results: list = []
        #: the equivalence results of the main snapshot (F0) and of the
        #: snapshot after the fidelity loop (Ff)
        self.equivalence_f0: list = []
        self.equivalence_ff: list = []
        #: the compliance results before (C0) and after (Cfinal) the
        #: business loop
        self.compliance_c0: list = []
        self.compliance_cfinal: list = []
        self.issues: list = []
        self.patches: list = []
        self.rounds: list = []
        #: the outcomes of the sensitivity analysis of the last phase
        self.sensitivity_outcomes: list = []
        self.stage_results: list = []
        self._clients: dict = {}

    # -- infrastructure -------------------------------------------------

    def client(self, role: str):
        """The model client of one role.

        The client is created once and reused, so that the request cache
        and the usage accounting are shared by every call of the role.
        """
        if role in self._clients:
            return self._clients[role]
        from .io.clients import LLMClient

        settings = {
            "A": self.config.role_a,
            "B": self.config.role_b,
            "judge": self.config.judge,
        }[role]
        cache_dir = str(self.store.run_dir / "cache" / role)
        client = LLMClient(
            provider=settings.provider,
            timeout=settings.timeout,
            attempts=settings.attempts,
            cache_dir=cache_dir,
            store=self.store,
        )
        self._clients[role] = client
        return client

    def _fingerprint(self, payload: dict) -> str:
        return content_hash(payload)

    def _run_stage(self, name: str, fingerprint: str, body: Callable) -> StageResult:
        """Run one stage, unless it is already done with the same identity."""
        stored = self.store.step_fingerprint(name)
        status = self.store.step_status(name)
        if status == "done" and stored == fingerprint and self._restore_stage(name):
            result = StageResult(
                name=name,
                status="reused",
                fingerprint=fingerprint,
                detail={"reused": True, "restored": True},
            )
            self.stage_results.append(result)
            self.store.event("stage.reused", name, {"fingerprint": fingerprint})
            return result
        started = time.perf_counter()
        self.store.start_step(name, fingerprint=fingerprint)
        try:
            detail = body() or {}
        except Exception as exc:  # noqa: BLE001 - the failure is recorded
            elapsed = time.perf_counter() - started
            self.store.finish_step(name, status="failed", detail=str(exc)[:400])
            result = StageResult(
                name=name,
                status="failed",
                fingerprint=fingerprint,
                elapsed_s=elapsed,
                error=type(exc).__name__ + ": " + str(exc)[:400],
            )
            self.stage_results.append(result)
            self.store.event("stage.failed", name, {"error": result.error})
            raise
        elapsed = time.perf_counter() - started
        self.store.finish_step(name, status="done", detail=json.dumps(detail)[:400])
        result = StageResult(
            name=name,
            status="done",
            fingerprint=fingerprint,
            elapsed_s=elapsed,
            detail=detail,
        )
        self.stage_results.append(result)
        self.store.event("stage.done", name, {"elapsed_s": round(elapsed, 2), "detail": detail})
        return result

    # -- the restore of a reused stage -----------------------------------

    def _restore_stage(self, name: str) -> bool:
        """Restore the state of a reused stage from the artefacts.

        A resumed run continues at the first stage that is not
        reusable, but the stages that follow need the result of the
        stages that are reused.  The result is read back from the
        artefacts of the run -- the evidence of what the run really
        did -- and never recomputed.  When the artefact is missing the
        stage is run again instead of being reused, and the earlier
        artefact is kept.
        """
        try:
            if name == "freeze":
                payload = self.store.read_artifact("freeze", "domain.json")
                if payload is None:
                    return False
                self.domain = FrozenDomain.from_dict(payload)
                frozen = set(self.domain.items)
                self.clauses = [
                    clause
                    for clause in self.reader.load_clauses(
                        self.config.domain.include_doc_ids
                    )
                    if clause.item_id in frozen
                ]
                return True
            if name == "formalize_a":
                self.bundles_a = self._restore_bundles("A")
                return bool(self.bundles_a)
            if name == "formalize_b":
                self.bundles_b = self._restore_bundles("B")
                return bool(self.bundles_b)
            if name == "canonicalize":
                payload = self.store.read_artifact("snapshot", "K0.json")
                if payload is None:
                    return False
                self.snapshot_k0 = KnowledgeSnapshot.model_validate(payload)
                return True
            if name == "verify_equivalence":
                payload = self.store.read_artifact("verify", "equivalence.F0.json")
                if payload is None:
                    return False
                self.equivalence_results = [CheckResult.model_validate(r) for r in payload]
                self.equivalence_f0 = list(self.equivalence_results)
                alignment = self.store.read_artifact("alignment", "alignment.json")
                if alignment is not None:
                    from .canonicalize.service import Alignment

                    self.alignment = Alignment.from_dict(alignment)
                return True
            if name == "optimize_fidelity":
                payload = self.store.read_artifact("snapshot", "Kf.json")
                if payload is None:
                    return False
                self.snapshot_kf = KnowledgeSnapshot.model_validate(payload)
                return True
            if name == "verify_equivalence_final":
                payload = self.store.read_artifact("verify", "equivalence.Ff.json")
                if payload is None:
                    return False
                self.equivalence_ff = [CheckResult.model_validate(r) for r in payload]
                return True
            if name == "verify_compliance":
                payload = self.store.read_artifact("verify", "compliance.C0.json")
                if payload is None:
                    return False
                self.compliance_results = [CheckResult.model_validate(r) for r in payload]
                self.compliance_c0 = list(self.compliance_results)
                return True
            if name == "optimize_compliance":
                payload = self.store.read_artifact("snapshot", "Kfinal.json")
                if payload is None:
                    return False
                self.snapshot_kfinal = KnowledgeSnapshot.model_validate(payload)
                return True
            if name == "verify_final":
                payload = self.store.read_artifact("verify", "compliance.Cfinal.json")
                if payload is None:
                    return False
                self.compliance_cfinal = [CheckResult.model_validate(r) for r in payload]
                self.compliance_results = list(self.compliance_cfinal)
                return True
        except Exception as exc:  # noqa: BLE001 - a failed restore re-runs the stage
            self.store.event("stage.restore_failed", name, {"error": str(exc)[:300]})
            return False
        return True

    def _restore_bundles(self, role: str) -> list:
        """Read the bundles of one role back from the store."""
        payload = self.store.read_artifact("formalize", "bundles." + role + ".json")
        if payload is None:
            return []
        return [LocalBundle.model_validate(item) for item in payload]

    @staticmethod
    def _bundles_hash(bundles: Sequence) -> str:
        """The identity of a set of bundles."""
        return content_hash([bundle.hash() for bundle in bundles])

    # -- stages ---------------------------------------------------------

    def stage_freeze(self) -> dict:
        domain = freeze_corpus(
            self.reader,
            include_doc_ids=self.config.domain.include_doc_ids,
            reasons=self.config.domain.reasons,
            context_doc_ids=self.config.domain.context_doc_ids,
            title=self.config.domain.title,
            domain_id=self.config.name,
            include_item_ids=self.config.domain.include_item_ids,
            item_reasons=self.config.domain.item_reasons,
        )
        self.domain = domain
        # The clauses of the run are exactly the clauses of the frozen
        # domain: an item that is not frozen is never formalised.
        frozen = set(domain.items)
        self.clauses = [
            clause
            for clause in self.reader.load_clauses(self.config.domain.include_doc_ids)
            if clause.item_id in frozen
        ]
        self.store.write_artifact("freeze", "domain.json", domain.to_dict())
        # The manifest hash of the frozen input is part of the identity
        # of the run: a resume has to use the very same input.
        self.store.set_fingerprint_manifest(domain.manifest_hash)
        self.store.set_meta("manifest_hash", domain.manifest_hash)
        return {
            "n_total": domain.n_total,
            "n_internal": domain.n_internal,
            "n_external": domain.n_external,
            "manifest_hash": domain.manifest_hash,
            "documents": len(domain.documents),
        }

    def stage_formalize(self, role: str, registry_hint=None) -> dict:
        """Formalise every clause in one role.

        The work is parallel, but the *result* of every clause is written
        to the store the moment it is produced, so a crash loses nothing
        that was already reported.

        Role A sees no hint: it invents its own local concepts.  Role B
        sees the shared concept registry K0 -- the names, the kinds and
        the types of the canonical symbols -- and nothing else.  It never
        sees the rules of role A and never sees a result of an earlier
        run.
        """
        from .formalize.service import Formalizer

        client = self.client(role)
        formalizer = Formalizer(client, max_attempts=3, store=self.store, role=role)
        texts = {clause.item_id: clause.text for clause in self.clauses}
        resolver = ContextResolver(self.clauses)
        registry = registry_hint if registry_hint is not None else self.registry_hint()
        bundles: list = []

        def work(clause: AtomicClause) -> LocalBundle:
            context = resolver.resolve(clause).lines()
            bundle = formalizer.formalize(
                clause,
                role=role,
                context_lines=context,
                registry_hint=self._hint_for(clause, registry),
            )
            return bundle

        workers = max(1, int(self.config.concurrency))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for bundle in pool.map(work, self.clauses):
                bundles.append(bundle)
        if role == "A":
            self.bundles_a = bundles
        else:
            self.bundles_b = bundles
        # The bundles of the role are written once more as the result of
        # the stage, so that a resumed run can read the result of the
        # stage back.  It is a different artefact, not a second copy of
        # the same one.
        self.store.write_artifact(
            "formalize",
            "bundles." + role + ".json",
            [bundle.model_dump(mode="json") for bundle in bundles],
        )
        counts: dict = {}
        for bundle in bundles:
            counts[bundle.status] = counts.get(bundle.status, 0) + 1
        return {
            "role": role,
            "items": len(bundles),
            "status": counts,
            "concepts": sum(len(b.concepts) for b in bundles),
            "rules": sum(len(b.rules) for b in bundles),
            "usage": client.usage.to_dict(),
        }

    def registry_hint(self) -> list:
        """The shared concept registry K0, as the hint of role B.

        The hint carries the canonical name, the kind, the concise
        definition and the type of every symbol of K0.  It never carries
        a rule, a formula, a conclusion of an earlier run or a business
        label: role B must be able to bind to the shared concepts, but it
        must not see what role A concluded.
        """
        snapshot = self.snapshot_k0
        if snapshot is None:
            return []
        out: list = []
        for concept in snapshot.canonical_symbols:
            out.append(
                {
                    "name": concept.name,
                    "kind": concept.kind.value
                    if hasattr(concept.kind, "value")
                    else str(concept.kind),
                    "definition": concept.definition,
                    "aliases": list(concept.aliases),
                    "returns": concept.signature.returns.kind.value
                    if concept.signature is not None
                    else "",
                }
            )
        self.store.event("registry.hint", "K0", {"symbols": len(out)})
        return out

    def _hint_for(self, clause: AtomicClause, registry: list) -> list:
        """The part of the registry that is relevant to one clause.

        The registry of a whole domain has thousands of symbols.  Putting
        all of them into every prompt would be both expensive and
        useless, so only the symbols whose name or alias occurs in the
        clause are given.  The others stay unknown to role B, which is
        allowed to propose new concepts.
        """
        if not registry:
            return []
        text = clause.text or ""
        hits: list = []
        for entry in registry:
            names = [entry.get("name") or ""] + list(entry.get("aliases") or [])
            for name in names:
                if name and name in text:
                    hits.append(entry)
                    break
        return hits

    def _registry_hint_hash(self) -> str:
        """The identity of the hint that role B received."""
        return content_hash(self.registry_hint())

    def _alignment_hash(self) -> str:
        if self.alignment is None:
            return ""
        return content_hash(
            {
                "mapping": dict(self.alignment.mapping),
                "pending": len(self.alignment.pending),
            }
        )

    def stage_canonicalize(self) -> dict:
        from .canonicalize.candidates import CandidateGenerator
        from .canonicalize.judge import RelationJudge
        from .canonicalize.reconcile import Reconciler
        from .canonicalize.service import Canonicalizer
        from .io.clients import SemanticClient, ensure_semantic_endpoint

        endpoint = ensure_semantic_endpoint()
        self.store.event("encoder.health", "semantic", endpoint)
        if not endpoint.get("available"):
            self.store.event(
                "encoder.unavailable",
                "semantic",
                {"status": endpoint},
            )
        semantic = SemanticClient(
            endpoint=self.config.encoder.endpoint,
            timeout=self.config.encoder.timeout,
            max_pool=self.config.encoder.max_pool,
            max_queries=self.config.encoder.max_queries,
        )
        generator = CandidateGenerator(
            top_k=self.config.encoder.top_k,
            semantic_top_k=self.config.encoder.top_k,
            pool_size=max(self.config.encoder.max_pool, 4000),
            query_batch=self.config.encoder.max_queries,
            semantic_client=semantic,
            store=self.store,
        )
        judge = RelationJudge(
            self.client("judge"),
            cluster_size=self.config.encoder.cluster_size,
            store=self.store,
        )
        reconciler = Reconciler(store=self.store)
        canonicalizer = Canonicalizer(
            generator=generator, judge=judge, reconciler=reconciler, store=self.store
        )
        texts = {clause.item_id: clause.text for clause in self.clauses}
        snapshot = canonicalizer.build(
            self.bundles_a,
            source_manifest_hash=self.domain.manifest_hash if self.domain else "",
            texts=texts,
        )
        self.canonicalizer = canonicalizer
        self.snapshot_k0 = snapshot
        return {
            "snapshot_hash": snapshot.hash(),
            "symbols": len(snapshot.canonical_symbols),
            "mappings": len(snapshot.local_to_canonical),
            "pending": len(snapshot.pending_semantics),
            "i_norms": len(snapshot.i_norms),
            "e_norms": len(snapshot.e_norms),
            "provenance": snapshot.provenance,
        }

    def _verifier(self):
        """The verifier of this run.

        One verifier owns the single Z3 backend, so that the solver
        statistics of the run are the statistics of one backend.
        """
        if getattr(self, "_verifier_instance", None) is None:
            from .verify.service import Verifier

            self._verifier_instance = Verifier(
                solver_timeout_ms=self.config.solver.timeout_ms,
                store=self.store,
                artifact_dir=self.store.run_dir / "solver",
            )
        return self._verifier_instance

    def stage_verify_equivalence(self) -> dict:
        """M3.1: the equivalence of the two independent formalisations.

        This is the fidelity phase.  It runs on K0, before the fidelity
        optimisation loop and long before the first compliance check.
        """
        verifier = self._verifier()
        verifier.set_role_a(self.bundles_a)
        texts = {clause.item_id: clause.text for clause in self.clauses}
        self.alignment = self.canonicalizer.extend_readonly(
            self.snapshot_k0, self.bundles_b, texts=texts
        )
        self.equivalence_results = verifier.check_equivalence(
            self.snapshot_k0,
            self.bundles_b,
            mapping=self.alignment.mapping,
            artifact_name="equivalence.F0.json",
        )
        self.equivalence_f0 = list(self.equivalence_results)
        self.issues = verifier.collect_issues(
            self.equivalence_results, [], phase="fidelity"
        )
        return {
            "equivalence": len(self.equivalence_results),
            "issues": len(self.issues),
            "snapshot": self.snapshot_k0.hash() if self.snapshot_k0 else "",
        }

    def stage_verify_compliance(self) -> dict:
        """M3.2: the comparison of the external targets with the domain.

        This runs on Kf -- the snapshot after the fidelity loop -- and
        never on K0.  The first compliance check of a run must come after
        the fidelity optimisation, otherwise the fidelity revisions could
        never influence the business result.
        """
        verifier = self._verifier()
        snapshot = self.snapshot_kf or self.snapshot_k0
        self.compliance_results = verifier.check_compliance(
            snapshot, artifact_name="compliance.C0.json"
        )
        self.compliance_c0 = list(self.compliance_results)
        self.issues.extend(
            verifier.collect_issues([], self.compliance_results, phase="compliance")
        )
        return {
            "compliance": len(self.compliance_results),
            "snapshot": snapshot.hash() if snapshot else "",
        }

    def stage_verify_equivalence_final(self) -> dict:
        """The fidelity recheck on Kf (Ff).

        The fidelity loop revised the knowledge base, so the two
        independent formalisations are compared again on the revised
        snapshot.  The result is never taken from the earlier run.
        """
        verifier = self._verifier()
        snapshot = self.snapshot_kf or self.snapshot_k0
        results = verifier.check_equivalence(
            snapshot,
            self.bundles_b,
            mapping=self.alignment.mapping if self.alignment else {},
            artifact_name="equivalence.Ff.json",
        )
        self.equivalence_ff = list(results)
        return {
            "equivalence": len(results),
            "snapshot": snapshot.hash() if snapshot else "",
        }

    def stage_verify_final(self) -> dict:
        """The recheck of the compliance task on Kfinal (Cfinal).

        A shared revision in the business phase touches the knowledge
        base of the whole domain, so the compliance task is recomputed on
        the final snapshot.
        """
        verifier = self._verifier()
        snapshot = self.snapshot_kfinal or self.snapshot_kf or self.snapshot_k0
        results = verifier.check_compliance(
            snapshot, artifact_name="compliance.Cfinal.json"
        )
        self.compliance_cfinal = list(results)
        self.compliance_results = list(results)
        return {
            "compliance": len(results),
            "snapshot": snapshot.hash() if snapshot else "",
        }

    def stage_optimize(self, phase: str) -> dict:
        from .optimize.service import Optimizer
        from .optimize.sensitivity import SensitivityAnalyzer

        optimizer = Optimizer(
            config=self.config.optimizer,
            solver_timeout_ms=self.config.solver.timeout_ms,
            store=self.store,
        )
        snapshot = self.snapshot_kf or self.snapshot_k0
        issues = [i for i in self.issues if i.phase == phase]
        verifier = self._verifier()
        if phase == "fidelity":
            previous = list(self.equivalence_f0 or self.equivalence_results)
        else:
            previous = list(self.compliance_c0 or self.compliance_results)
        # The sensitivity analysis runs before the expensive
        # investigation: a pending relation that cannot change any query
        # is deferred, and the reason is recorded.
        sensitivity = SensitivityAnalyzer(
            solver_timeout_ms=self.config.solver.timeout_ms,
            budget=self.config.optimizer.sensitivity_budget,
            max_combinations=self.config.optimizer.max_joint_combinations,
            store=self.store,
        )
        outcomes = sensitivity.analyse(snapshot, snapshot.pending_semantics, previous, verifier=verifier)
        self.sensitivity_outcomes = list(outcomes)
        new_snapshot, decisions, checks = optimizer.run_round(
            snapshot,
            issues,
            phase=phase,
            clauses=self.clauses,
            verifier=verifier,
            previous_results=previous,
        )
        self.patches.extend(decisions)
        self.rounds.extend(checks)
        if phase == "fidelity":
            self.snapshot_kf = new_snapshot
        else:
            self.snapshot_kfinal = new_snapshot
        # The snapshot of the phase is written, so that a resumed run
        # continues from it and never recomputes it.
        self.store.write_artifact(
            "snapshot",
            ("Kf" if phase == "fidelity" else "Kfinal") + ".json",
            new_snapshot.model_dump(mode="json"),
        )
        return {
            "phase": phase,
            "issues": len(issues),
            "decisions": len(decisions),
            "rounds": len(checks),
            "sensitivity_trials": sensitivity.trials,
            "sensitivity_unchecked": len(sensitivity.unchecked),
            "snapshot_hash": new_snapshot.hash() if new_snapshot else "",
        }

    def stage_report(self) -> dict:
        from .io.baseline import BaselineReader
        from .reporting.evaluate import build_correspondence
        from .reporting.report import build_report

        historical = BaselineReader(self.data_root).read()
        clauses_by_id = {clause.item_id: clause for clause in self.clauses}
        correspondence = build_correspondence(
            self.compliance_results, historical, clauses=clauses_by_id
        )
        report = build_report(
            correspondence=correspondence,
            config=self.config,
            store=self.store,
            domain=self.domain,
            clauses=self.clauses,
            bundles_a=self.bundles_a,
            bundles_b=self.bundles_b,
            k0=self.snapshot_k0,
            kf=self.snapshot_kf,
            kfinal=self.snapshot_kfinal,
            equivalence=self.equivalence_results,
            compliance=self.compliance_results,
            equivalence_f0=self.equivalence_f0,
            equivalence_ff=self.equivalence_ff,
            compliance_c0=self.compliance_c0,
            compliance_cfinal=self.compliance_cfinal,
            sensitivity=self.sensitivity_outcomes,
            issues=self.issues,
            patches=self.patches,
            rounds=self.rounds,
        )
        self.store.write_artifact("reports", "report.json", report)
        lines = "\n".join(
            json.dumps(record, ensure_ascii=False) for record in report["review_packet"]
        )
        from .io.run_store import atomic_write_text

        atomic_write_text(self.store.run_dir / "reports" / "review_packet.jsonl", lines)
        self.store.write_artifact(
            "reports", "correspondence.json", correspondence
        )
        return {
            "report": str(self.store.run_dir / "reports" / "report.json"),
            "review_packet": str(self.store.run_dir / "reports" / "review_packet.jsonl"),
            "review_packet_lines": len(report["review_packet"]),
            "correspondence": correspondence["statistics"],
        }

    # -- the state machine ----------------------------------------------

    def run(self, stages: Optional[Sequence[str]] = None) -> dict:
        """Run the whole pipeline."""
        wanted = set(stages) if stages else None
        manifest_hash = ""
        started = time.perf_counter()

        if wanted is None or "freeze" in wanted:
            freeze_fp = self._fingerprint(
                {
                    "domain": self.config.domain.model_dump(mode="json"),
                    "data_root": str(self.data_root),
                }
            )
            self._run_stage("freeze", freeze_fp, self.stage_freeze)
        if self.domain is None:
            self.stage_freeze()
        manifest_hash = self.domain.manifest_hash

        # The order of the stages is the contract of Issue #8:
        #     M1 (formalise A) -> M2 (canonicalise, K0)
        #     -> M3.1 (formalise B with the registry hint, then the
        #        equivalence check) -> M4 fidelity loop (Kf)
        #     -> M3.2 (the compliance check, on Kf)
        #     -> M4 business loop (Kfinal) -> the report.
        # The first compliance check must happen after the fidelity loop.

        if wanted is None or "formalize_a" in wanted:
            fp = self._fingerprint(
                {
                    "role": "A",
                    "model": self.config.role_a.model_dump(mode="json"),
                    "prompt": self._prompt_hash(),
                    "input": manifest_hash,
                }
            )
            self._run_stage("formalize_a", fp, lambda: self.stage_formalize("A"))

        if wanted is None or "canonicalize" in wanted:
            fp = self._fingerprint(
                {
                    "input": manifest_hash,
                    "role_a": self._bundles_hash(self.bundles_a),
                    "encoder": self.config.encoder.model_dump(mode="json"),
                    "judge": self.config.judge.model_dump(mode="json"),
                    "prompt": self._prompt_hash(),
                }
            )
            self._run_stage("canonicalize", fp, self.stage_canonicalize)

        if wanted is None or "formalize_b" in wanted:
            fp = self._fingerprint(
                {
                    "role": "B",
                    "model": self.config.role_b.model_dump(mode="json"),
                    "prompt": self._prompt_hash(),
                    "input": manifest_hash,
                    "registry": self._registry_hint_hash(),
                }
            )
            self._run_stage(
                "formalize_b",
                fp,
                lambda: self.stage_formalize("B", registry_hint=self.registry_hint()),
            )

        if wanted is None or "verify_equivalence" in wanted:
            fp = self._fingerprint(
                {
                    "snapshot": self.snapshot_k0.hash() if self.snapshot_k0 else "",
                    "role_a": self._bundles_hash(self.bundles_a),
                    "role_b": self._bundles_hash(self.bundles_b),
                    "alignment": self._alignment_hash(),
                    "solver": self.config.solver.model_dump(mode="json"),
                }
            )
            self._run_stage("verify_equivalence", fp, self.stage_verify_equivalence)

        if wanted is None or "optimize_fidelity" in wanted:
            fp = self._fingerprint(
                {
                    "snapshot": self.snapshot_k0.hash() if self.snapshot_k0 else "",
                    "optimizer": self.config.optimizer.model_dump(mode="json"),
                    "phase": "fidelity",
                }
            )
            self._run_stage("optimize_fidelity", fp, lambda: self.stage_optimize("fidelity"))

        if wanted is None or "verify_equivalence_final" in wanted:
            fp = self._fingerprint(
                {
                    "snapshot": (self.snapshot_kf or self.snapshot_k0).hash()
                    if (self.snapshot_kf or self.snapshot_k0)
                    else "",
                    "role_a": self._bundles_hash(self.bundles_a),
                    "role_b": self._bundles_hash(self.bundles_b),
                    "alignment": self._alignment_hash(),
                    "solver": self.config.solver.model_dump(mode="json"),
                    "stage": "Ff",
                }
            )
            self._run_stage(
                "verify_equivalence_final", fp, self.stage_verify_equivalence_final
            )

        if wanted is None or "verify_compliance" in wanted:
            fp = self._fingerprint(
                {
                    "snapshot": (self.snapshot_kf or self.snapshot_k0).hash()
                    if (self.snapshot_kf or self.snapshot_k0)
                    else "",
                    "solver": self.config.solver.model_dump(mode="json"),
                }
            )
            self._run_stage("verify_compliance", fp, self.stage_verify_compliance)

        if wanted is None or "optimize_compliance" in wanted:
            fp = self._fingerprint(
                {
                    "snapshot": self.snapshot_kf.hash() if self.snapshot_kf else "",
                    "optimizer": self.config.optimizer.model_dump(mode="json"),
                    "phase": "compliance",
                }
            )
            self._run_stage("optimize_compliance", fp, lambda: self.stage_optimize("compliance"))

        if wanted is None or "verify_final" in wanted:
            fp = self._fingerprint(
                {
                    "snapshot": (
                        self.snapshot_kfinal or self.snapshot_kf or self.snapshot_k0
                    ).hash()
                    if (self.snapshot_kfinal or self.snapshot_kf or self.snapshot_k0)
                    else "",
                    "solver": self.config.solver.model_dump(mode="json"),
                    "stage": "Cfinal",
                }
            )
            self._run_stage("verify_final", fp, self.stage_verify_final)

        if wanted is None or "report" in wanted:
            fp = self._fingerprint(
                {
                    "k0": self.snapshot_k0.hash() if self.snapshot_k0 else "",
                    "kf": self.snapshot_kf.hash() if self.snapshot_kf else "",
                    "kfinal": self.snapshot_kfinal.hash() if self.snapshot_kfinal else "",
                    "equivalence": len(self.equivalence_results),
                    "compliance": len(self.compliance_results),
                }
            )
            self._run_stage("report", fp, self.stage_report)

        return {
            "run_id": self.store.run_id(),
            "elapsed_s": round(time.perf_counter() - started, 2),
            "stages": [r.to_dict() for r in self.stage_results],
        }

    @staticmethod
    def _prompt_hash() -> str:
        from .formalize.prompts import prompt_hash

        return prompt_hash()
