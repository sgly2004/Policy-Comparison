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
from .core.records import (
    CheckResult,
    DiagnosticIssue,
    KnowledgeSnapshot,
    LocalBundle,
    OptimizationRound,
    content_hash,
    to_jsonable,
)
from .core.source import AtomicClause
from .core.types import Side
from .io.clients import GatewayUnavailable, SemanticServiceUnavailable
from .io.corpus import ContextResolver, CorpusReader, FrozenDomain, freeze_corpus
from .io.run_store import Fingerprint, RunStore


#: The four states of a stage.  A stage that returned normally is not
#: automatically complete: the state says what the stage really did.
STAGE_EXECUTED = "executed"
STAGE_COMPLETE = "complete"
STAGE_PARTIAL = "partial"
STAGE_BLOCKED = "blocked"


def _blocked_reason(detail: dict) -> str:
    """Why a stage was blocked, in the words of the stage itself."""
    detail = detail or {}
    for field in ("reason", "error", "state"):
        value = str(detail.get(field) or "").strip()
        if value:
            return value
    failures = detail.get("status_counts") or detail.get("status") or {}
    if isinstance(failures, dict):
        failed = int(failures.get("failed") or 0)
        if failed:
            return str(failed) + " items could not be processed"
    return "the stage could not do its work"


def _stage_status(name: str, detail: dict) -> str:
    """The state of a stage, from what the stage reports.

    A stage that returns normally is *executed*.  It is *complete* when
    every item it had to handle was handled, *partial* when some of
    them failed, and *blocked* when the stage could not do its work at
    all -- for instance when every model call failed or when a backend
    that the stage needs was unreachable.  A blocked stage is never
    reported as a success, and a partial stage never hides its missing
    part.
    """
    stated = str((detail or {}).get("status") or "").strip()
    if stated in (STAGE_EXECUTED, STAGE_COMPLETE, STAGE_PARTIAL, STAGE_BLOCKED):
        return stated
    failed = int((detail or {}).get("failed") or 0)
    items = int((detail or {}).get("items") or 0)
    if items and failed >= items:
        return STAGE_BLOCKED
    if failed:
        return STAGE_PARTIAL
    return STAGE_COMPLETE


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
        #: the stage whose failure blocks the stages that depend on it
        self._blocked_by: str = ""
        self._blocked_reason: str = ""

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
        if self.config.cache_root:
            # A shared cache is keyed by the full request identity, so a
            # response of an earlier run is only reused for the very
            # request that produced it.  The reuse is recorded as a
            # replay; the compilation, the normalisation, the solving
            # and the report are always done again.
            cache_dir = str(Path(self.config.cache_root) / role)
        client = LLMClient(
            provider=settings.provider,
            model_name=settings.model_name,
            temperature=settings.temperature,
            timeout=settings.timeout,
            attempts=settings.attempts,
            cache_dir=cache_dir,
            store=self.store,
        )
        self._clients[role] = client
        return client

    def _fingerprint(self, payload: dict) -> str:
        return content_hash(payload)

    def _blocked_stage(self, name: str) -> Optional[StageResult]:
        """The result of a stage that cannot run because a stage before it failed.

        A stage whose predecessor was blocked is blocked as well.  The
        pipeline must not continue with an empty knowledge base and
        report the result of the later stages as if they were a real
        answer.
        """
        if not self._blocked_by:
            return None
        reason = (
            "the stage "
            + self._blocked_by
            + " was blocked"
            + (": " + self._blocked_reason if self._blocked_reason else "")
        )
        self.store.event("stage.blocked", name, {"blocked_by": self._blocked_by})
        result = StageResult(
            name=name,
            status=STAGE_BLOCKED,
            detail={"blocked_by": self._blocked_by},
            error=reason,
        )
        self.stage_results.append(result)
        return result

    def _run_stage(self, name: str, fingerprint: str, body: Callable) -> StageResult:
        """Run one stage, unless it is already done with the same identity."""
        blocked = self._blocked_stage(name)
        if blocked is not None:
            return blocked
        stored = self.store.step_fingerprint(name)
        status = self.store.step_status(name)
        if status == STAGE_COMPLETE and stored == fingerprint and self._restore_stage(name):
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
            if name == "formalize_a" and stored == fingerprint:
                self._restore_role_a_checkpoints()
            detail = body() or {}
        except (GatewayUnavailable, SemanticServiceUnavailable) as exc:
            detail = {"status": STAGE_BLOCKED, "reason": type(exc).__name__ + ": " + str(exc)}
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
        status = _stage_status(name, detail)
        self.store.finish_step(name, status=status, detail=json.dumps(detail)[:400])
        result = StageResult(
            name=name,
            status=status,
            fingerprint=fingerprint,
            elapsed_s=elapsed,
            detail=detail,
        )
        if status == STAGE_BLOCKED:
            # A blocked stage is a real stop for the stages that depend
            # on it.  The reason is kept, and the run reports the block.
            self._blocked_by = name
            self._blocked_reason = _blocked_reason(detail)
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
                return self._bundles_usable(self.bundles_a)
            if name == "formalize_b":
                self.bundles_b = self._restore_bundles("B")
                return self._bundles_usable(self.bundles_b)
            if name == "canonicalize":
                payload = self.store.read_artifact("snapshot", "K0.json")
                if payload is None:
                    return False
                self.snapshot_k0 = KnowledgeSnapshot.model_validate(payload)
                # The canonicaliser is a dependency of the equivalence
                # stage: without it the resumed run would raise an
                # AttributeError instead of continuing.
                self.canonicalizer = self._build_canonicalizer()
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
                self.issues = self._restore_issues("fidelity")
                return True
            if name == "optimize_fidelity":
                payload = self.store.read_artifact("snapshot", "Kf.json")
                if payload is None:
                    return False
                self.snapshot_kf = KnowledgeSnapshot.model_validate(payload)
                self.patches.extend(self._restore_patches("fidelity"))
                self.rounds.extend(self._restore_rounds("fidelity"))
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
                self.issues.extend(self._restore_issues("compliance"))
                return True
            if name == "optimize_compliance":
                payload = self.store.read_artifact("snapshot", "Kfinal.json")
                if payload is None:
                    return False
                self.snapshot_kfinal = KnowledgeSnapshot.model_validate(payload)
                self.patches.extend(self._restore_patches("compliance"))
                self.rounds.extend(self._restore_rounds("compliance"))
                return True
            if name == "verify_final":
                fidelity = self.store.read_artifact("verify", "equivalence.Ffinal.json")
                if fidelity is None:
                    return False
                self.equivalence_results = [CheckResult.model_validate(r) for r in fidelity]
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

    def _restore_issues(self, phase: str) -> list:
        """The diagnostic issues of one phase, read back from the store."""
        payload = self.store.read_artifact("verify", "issues." + phase + ".json")
        if not payload:
            return []
        out = []
        for item in payload:
            try:
                out.append(DiagnosticIssue.model_validate(item))
            except Exception:  # noqa: BLE001 - a broken record is skipped
                continue
        return out

    def _restore_patches(self, phase: str) -> list:
        """The decisions of one phase, read back from the store.

        The optimiser produces a decision per issue.  A decision is not
        a pydantic model but a dataclass, so it is restored in its
        serialised form and the report writes it with the same
        contract.
        """
        payload = self.store.read_artifact("optimize", "decisions." + phase + ".json")
        if not payload:
            return []
        return [to_jsonable(item) for item in payload]

    def _restore_rounds(self, phase: str) -> list:
        """The rounds of one phase, read back from the store."""
        payload = self.store.read_artifact("optimize", "rounds." + phase + ".json")
        if not payload:
            return []
        out = []
        for item in payload:
            try:
                out.append(OptimizationRound.model_validate(item))
            except Exception:  # noqa: BLE001 - a broken record is skipped
                continue
        return out

    def _restore_bundles(self, role: str) -> list:
        """Read the bundles of one role back from the store."""
        payload = self.store.read_artifact("formalize", "bundles." + role + ".json")
        if payload is None:
            return []
        return [LocalBundle.model_validate(item) for item in payload]

    def _restore_role_a_checkpoints(self) -> None:
        """Load matching A bundles before retrying a partial or interrupted stage."""
        frozen = {clause.item_id: clause.content_hash for clause in self.clauses}
        restored = {
            bundle.item_id: bundle for bundle in self._restore_bundles("A")
            if bundle.role == "A" and frozen.get(bundle.item_id) == bundle.source_hash
        }
        for clause in self._clauses_to_attempt(self.clauses, list(restored.values())):
            record = self.store.read_artifact("formalize", clause.item_id + ".A.json")
            if record is None or "bundle" not in record:
                continue
            bundle = LocalBundle.model_validate(record["bundle"])
            if (bundle.item_id == clause.item_id and bundle.role == "A"
                and bundle.source_hash == clause.content_hash and bundle.status != "failed"):
                restored[clause.item_id] = bundle
        self.bundles_a = list(restored.values())

    @staticmethod
    def _bundles_usable(bundles: Sequence) -> bool:
        """Can the stage of these bundles be reused as it is?

        A bundle that failed because the service was interrupted is not
        a result: the stage has to run again, and only the failed
        clauses are asked a second time.
        """
        if not bundles:
            return False
        return all(bundle.status != "failed" for bundle in bundles)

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
        expected = self.store.read_artifact("manifest", "expected-domain.json")
        if expected is not None:
            actual = domain.to_dict()
            if any(expected.get(key) != actual[key]
                   for key in ("manifest_hash", "item_ids", "item_hashes")):
                raise ValueError("frozen domain differs from the supplied manifest")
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

    @staticmethod
    def _clauses_to_attempt(clauses: Sequence, existing: Sequence) -> list:
        """The clauses of a role that still have to be formalised.

        A clause whose formalisation failed because the service was
        interrupted has to be attempted again; a clause that was
        formalised is never asked a second time, so that a resumed run
        does not repeat the calls that already succeeded.  The failure
        of a service must never be silently turned into a result.
        """
        done = {bundle.item_id: bundle for bundle in existing}
        out = []
        for clause in clauses:
            bundle = done.get(clause.item_id)
            if bundle is None or bundle.status == "failed":
                out.append(clause)
        return out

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
        settings = {"A": self.config.role_a, "B": self.config.role_b}[role]
        formalizer = Formalizer(
            client,
            max_attempts=settings.attempts,
            store=self.store,
            role=role,
        )
        texts = {clause.item_id: clause.text for clause in self.clauses}
        resolver = ContextResolver(self.clauses)
        registry = registry_hint if registry_hint is not None else self.registry_hint()
        bundles: list = []

        def work(clause: AtomicClause) -> LocalBundle:
            bundle = formalizer.formalize(
                clause,
                role=role,
                context_lines=resolver.resolve(clause).lines(),
                registry_hint=self._hint_for(clause, registry),
            )
            return bundle

        workers = max(1, int(self.config.concurrency))
        existing = list(self.bundles_a) if role == "A" else list(self.bundles_b)
        todo = self._clauses_to_attempt(self.clauses, existing)
        fresh: list = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for bundle in pool.map(work, todo):
                fresh.append(bundle)
        done = {bundle.item_id: bundle for bundle in existing}
        for bundle in fresh:
            done[bundle.item_id] = bundle
        bundles = [
            done[clause.item_id]
            for clause in self.clauses
            if clause.item_id in done
        ]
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
        failed = counts.get("failed", 0)
        # A stage whose every item failed is blocked, not complete: an
        # empty result is never a successful formalisation.
        if not bundles or failed >= len(bundles):
            state = STAGE_BLOCKED
        elif failed:
            state = STAGE_PARTIAL
        else:
            state = STAGE_COMPLETE
        return {
            "role": role,
            "items": len(bundles),
            "failed": failed,
            "status_counts": counts,
            "state": state,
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

    def _build_canonicalizer(self):
        """The canonicaliser of this run.

        The relation between two symbols that both carry a formal
        definition is decided with the solver.  The checker itself
        belongs to M2 (canonicalize.relations.Z3RelationChecker) and
        installs itself into the reconciler, so that the production
        path really computes the relation and never only trusts the
        model.  The canonicaliser is given the solver timeout of this
        run, and the checker that it really uses is recorded in the
        provenance of the snapshot.
        """
        from .canonicalize.candidates import CandidateGenerator
        from .canonicalize.judge import RelationJudge
        from .canonicalize.reconcile import Reconciler
        from .canonicalize.service import Canonicalizer
        from .io.clients import SemanticClient

        if self.config.encoder.backend == "global":
            from .canonicalize.embedding import GlobalEmbedding

            cache = self.config.encoder.vector_cache or self.store.run_dir / "vectors"
            semantic = GlobalEmbedding(self.config.encoder, Path(cache), self.store.fingerprint().encoder)
        else:
            semantic = SemanticClient(
                endpoint=self.config.encoder.endpoint,
                timeout=self.config.encoder.timeout,
                max_pool=self.config.encoder.max_pool,
                max_queries=self.config.encoder.max_queries,
                store=self.store,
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
        judge.grouped = generator.global_retrieval
        judge.iterative = generator.global_retrieval
        reconciler = Reconciler(store=self.store)
        canonicalizer = Canonicalizer(
            generator=generator,
            judge=judge,
            reconciler=reconciler,
            store=self.store,
            solver_timeout_ms=self.config.solver.timeout_ms,
        )
        # The mathematical relation between two defined symbols has to
        # be computed with the real solver.  The checker is installed
        # by the canonicaliser when it starts, but a run must never
        # claim a normalisation that was decided by the model alone, so
        # the production path states the requirement here.
        self._relation_checker_required = True
        return canonicalizer

    def _assert_relation_checker(self, canonicalizer) -> None:
        """The normalisation really used the solver.

        A canonicaliser that runs without a relation checker decides
        every relation between two defined symbols with the model
        alone.  That is not the contract, so the run says so instead of
        producing a normal result that claims more than it did.
        """
        checker = getattr(canonicalizer.reconciler, "relation_checker", None)
        if checker is None:
            raise RuntimeError(
                "the canonicaliser has no relation checker; the relation between "
                "two defined symbols would be decided by the model alone"
            )
        self.store.event(
            "m2.relation_checker",
            type(checker).__name__,
            {"checker": type(checker).__name__},
        )

    def stage_canonicalize(self) -> dict:
        from .io.clients import ensure_semantic_endpoint

        canonicalizer = self._build_canonicalizer()
        if self.config.encoder.backend == "legacy_bge":
            self.store.event("encoder.health", "semantic", ensure_semantic_endpoint())
        else:
            self.store.event("encoder.health", "local", {
                "available": canonicalizer.generator.semantic.available(),
                "identity": self.store.fingerprint().encoder,
            })
        texts = {clause.item_id: clause.text for clause in self.clauses}
        snapshot = canonicalizer.build(
            self.bundles_a,
            source_manifest_hash=self.domain.manifest_hash if self.domain else "",
            texts=texts,
        )
        # The canonicaliser installs the solver based relation checker
        # when it starts; the run states that it really used one.
        self._assert_relation_checker(canonicalizer)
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
        self._verifier_instance.external_items = {
            bundle.item_id: bundle.status
            for bundle in self.bundles_a
            if bundle.side is Side.EXTERNAL
        }
        return self._verifier_instance

    def _alignment_for(self, snapshot: KnowledgeSnapshot, bundles_b, *, publish=False):
        """The alignment view of a snapshot, built by the M2 machinery.

        The same machinery that aligned the first snapshot aligns every
        later one: a trial of the optimiser has its own knowledge base
        and therefore its own view.
        """
        texts = {clause.item_id: clause.text for clause in self.clauses}
        return self.canonicalizer.extend_readonly(snapshot, bundles_b, texts=texts, publish=publish)

    def _check_fidelity(self, snapshot: KnowledgeSnapshot, artifact_name: str) -> list:
        verifier = self._verifier()
        verifier.set_role_a(self.bundles_a)
        verifier.aligner = self._alignment_for
        if self.alignment is None or self.alignment.snapshot_hash != snapshot.hash():
            self.alignment = self._alignment_for(snapshot, self.bundles_b, publish=True)
        # The view of the snapshot that is actually checked is the one
        # the verifier uses, including the parameter permutations.
        verifier.set_alignment(
            self.alignment.mapping,
            self.alignment.argument_mappings,
            snapshot,
            self.bundles_b,
        )
        return verifier.check_equivalence(
            snapshot, self.bundles_b, artifact_name=artifact_name,
        )

    def stage_verify_equivalence(self) -> dict:
        """M3.1: the equivalence of the two independent formalisations.

        This is the fidelity phase.  It runs on K0, before the fidelity
        optimisation loop and long before the first compliance check.
        """
        verifier = self._verifier()
        self.equivalence_results = self._check_fidelity(self.snapshot_k0, "equivalence.F0.json")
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
        snapshot = self.snapshot_kf or self.snapshot_k0
        if snapshot.hash() == self.snapshot_k0.hash():
            results = self.equivalence_f0
            self.store.write_artifact("verify", "equivalence.Ff.json", to_jsonable(results))
        else:
            results = self._check_fidelity(snapshot, "equivalence.Ff.json")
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
        if self.snapshot_kf and snapshot.hash() == self.snapshot_kf.hash():
            self.equivalence_results = self.equivalence_ff
            self.store.write_artifact("verify", "equivalence.Ffinal.json", to_jsonable(self.equivalence_results))
            results = self.compliance_c0
            self.store.write_artifact("verify", "compliance.Cfinal.json", to_jsonable(results))
        else:
            self.equivalence_results = self._check_fidelity(snapshot, "equivalence.Ffinal.json")
            results = verifier.check_compliance(snapshot, artifact_name="compliance.Cfinal.json")
        self.compliance_cfinal = list(results)
        self.compliance_results = list(results)
        return {
            "compliance": len(results),
            "snapshot": snapshot.hash() if snapshot else "",
        }

    def _candidate_hypotheses(self, snapshot, issues):
        """Materialize retained neighbors only when a verifier issue connects them."""
        from .canonicalize.reconcile import scope_conflict, signature_compatible
        from .core.records import PendingSemantic
        from .core.rewrite import rule_symbol_refs

        identity = (self.snapshot_k0.provenance.get("candidate_stats",{}).get("identity")
                    if self.snapshot_k0 else None)
        if not identity or not issues:
            return []
        payload = self.store.read_artifact("candidates", identity + ".json")
        if payload is None:
            return []
        rules = {r.rule_id:r for r in (*snapshot.i_norms,*snapshot.e_norms,*snapshot.unsupported_norms)}
        linked = {}
        for issue in issues:
            symbols = set(issue.symbol_ids)
            for rule_id in issue.rule_ids:
                rule = rules.get(rule_id)
                if rule:
                    symbols.update(rule_symbol_refs(rule))
            for a in symbols:
                linked.setdefault(a,set()).update(symbols-{a})
        canonical = {c.id:c for c in snapshot.canonical_symbols}
        local_to_current = {m.local_id:m.canonical_id for m in snapshot.local_to_canonical}
        already = {tuple(sorted(p.symbol_ids)) for p in snapshot.pending_semantics if len(p.symbol_ids)==2}
        out = []
        for source, rows in payload["candidates"].items():
            lhs = local_to_current.get(source)
            if lhs not in linked or lhs not in canonical:
                continue
            for row in rows:
                rhs = local_to_current.get(row["target_local_id"])
                if rhs not in linked[lhs] or rhs not in canonical or not row["kind_compatible"]:
                    continue
                key = tuple(sorted((lhs,rhs)))
                if key in already:
                    continue
                left, right = canonical[key[0]],canonical[key[1]]
                if scope_conflict(left,right) or not signature_compatible(left.signature,right.signature):
                    continue
                already.add(key)
                out.append(PendingSemantic(
                    id="pend:candidate:"+content_hash(key)[:20], kind="equivalent", symbol_ids=key,
                    candidate_interpretations=({"kind":"equivalent","lhs":key[0],"rhs":key[1],
                                                "reason":"unconfirmed retrieval hypothesis"},),
                    evidence=tuple(dict.fromkeys((*left.source_refs,*right.source_refs))),
                    depends_on=("candidates/"+identity+".json",),
                ))
        return out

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
            verifier.set_role_a(self.bundles_a)
            verifier.bundles_b = list(self.bundles_b)
            verifier.aligner = self._alignment_for
            if self.alignment is not None and self.alignment.snapshot_hash == snapshot.hash():
                verifier.set_alignment(
                    self.alignment.mapping, self.alignment.argument_mappings,
                    snapshot, self.bundles_b,
                )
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
        pending_bindings = self.alignment.pending if self.alignment and phase == "fidelity" else ()
        supplemental_pending = [*pending_bindings, *self._candidate_hypotheses(snapshot, issues)]
        outcomes = sensitivity.analyse(
            snapshot,
            snapshot.pending_semantics,
            previous,
            verifier=verifier,
            phase=phase,
            alignment_pending=supplemental_pending,
        )
        self.sensitivity_outcomes.extend(outcomes)
        new_snapshot, decisions, checks = optimizer.run_round(
            snapshot,
            issues,
            phase=phase,
            clauses=self.clauses,
            verifier=verifier,
            sensitivity=outcomes,
            previous_results=previous,
            alignment_pending=supplemental_pending,
        )
        self.patches.extend(decisions)
        self.rounds.extend(checks)
        # The decisions and the rounds of the phase are written, so that
        # a resumed run restores them instead of losing the record of
        # what the phase really did.
        self.store.write_artifact(
            "optimize",
            "decisions." + phase + ".json",
            [to_jsonable(decision) for decision in decisions],
        )
        self.store.write_artifact(
            "optimize",
            "rounds." + phase + ".json",
            [round.model_dump(mode="json") for round in checks],
        )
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
        # The report is written with the same contract as every other
        # artefact, so that a dataclass of the optimiser can never
        # crash it.
        report = to_jsonable(report)
        self.store.write_artifact("reports", "report.json", report)
        lines = "\n".join(
            json.dumps(record, ensure_ascii=False) for record in report["review_packet"]
        )
        from .io.run_store import atomic_write_text

        atomic_write_text(self.store.run_dir / "reports" / "review_packet.jsonl", lines)
        self.store.write_artifact(
            "reports", "correspondence.json", report["correspondence"]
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

        states = [r.status for r in self.stage_results]
        if STAGE_BLOCKED in states:
            overall = STAGE_BLOCKED
        elif STAGE_PARTIAL in states:
            overall = STAGE_PARTIAL
        else:
            overall = STAGE_COMPLETE
        return {
            "run_id": self.store.run_id(),
            "status": overall,
            "elapsed_s": round(time.perf_counter() - started, 2),
            "stages": [r.to_dict() for r in self.stage_results],
            "usage": self._usage_summary(),
            "solver": (
                {"actual_checks": self._verifier_instance.solver.calls,
                 "reused_checks": self._verifier_instance.solver.reuses}
                if getattr(self, "_verifier_instance", None) is not None else {}
            ),
        }

    def _usage_summary(self) -> dict:
        """The real cost of the run, per role.

        The numbers come from the clients themselves, so a replayed
        answer and a fresh answer are counted apart.
        """
        out: dict = {}
        for role, client in self._clients.items():
            out[role] = client.usage.to_dict()
        return out

    @staticmethod
    def _prompt_hash() -> str:
        from .formalize.prompts import prompt_hash

        return prompt_hash()
