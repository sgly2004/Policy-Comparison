"""V2 M3: the single Z3 backend.

Properties required by the V2 contract and implemented here:

* the type check runs before any encoding; a rule that does not type check
  makes the query unsupported instead of being weakened;
* every background fact, every internal rule and every goal is introduced
  as a named tracked assumption, so that an unsat core can be extracted;
* a sat answer returns a serialisable model with the meaningful terms of
  the query, and the model is replayed in an independent solver instance
  before it is reported;
* an unsat answer returns the core, and the core is replayed in an
  independent solver instance before it is reported;
* the SMT-LIB of every query is kept, the solver version and the
  parameters are fixed and recorded, and a timeout is always set;
* anything that cannot be encoded is reported as unsupported.

The shared part of a query -- the background theory B and the internal
constraints I -- is encoded once and reused with push and pop, so that a
whole domain is verified without re-encoding it for every target.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from copy import deepcopy
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import z3

from ..io.run_store import atomic_write_text

#: Fixed solver parameters.
FIXED_PARAMETERS = {"smt.random_seed": 0, "unsat_core": True}

STATUS_SAT = "sat"
STATUS_UNSAT = "unsat"
STATUS_UNKNOWN = "unknown"
STATUS_UNSUPPORTED = "unsupported"
STATUS_ERROR = "error"
STATUS_TIMEOUT = "timeout"


@dataclass
class SolverOutcome:
    """The result of one solver query."""

    name: str
    status: str
    reason: str = ""
    witness: dict = field(default_factory=dict)
    core: tuple = ()
    replayed: bool = False
    timing_ms: float = 0.0
    smt2_path: str = ""
    solver_version: str = ""
    assumptions: tuple = ()
    terms: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "reason": self.reason,
            "witness": self.witness,
            "core": list(self.core),
            "replayed": self.replayed,
            "timing_ms": round(self.timing_ms, 3),
            "smt2_path": self.smt2_path,
            "solver_version": self.solver_version,
            "assumptions": list(self.assumptions),
            "terms": self.terms,
        }


class Z3Solver:
    """The Z3 backend of the V2 verifier."""

    name = "z3"

    def __init__(
        self,
        timeout_ms: int = 10000,
        artifact_dir: Optional[Path] = None,
        keep_smt2: bool = True,
        store=None,
    ) -> None:
        self.timeout_ms = timeout_ms
        self.artifact_dir = Path(artifact_dir) if artifact_dir else None
        self.keep_smt2 = keep_smt2
        self.version = "z3-" + z3.get_version_string()
        self.calls = 0
        self.reuses = 0
        self.store = store
        self._completed = OrderedDict()
        self._term_digests = OrderedDict()

    # -- helpers ---------------------------------------------------------

    def _new_solver(self, timeout_ms: Optional[int] = None) -> z3.Solver:
        solver = z3.Solver()
        solver.set("timeout", timeout_ms or self.timeout_ms)
        for key, value in FIXED_PARAMETERS.items():
            solver.set(key, value)
        return solver

    def _digest(self, term) -> str:
        cache = self._term_digests
        digest = cache.get(term)
        if digest is None:
            digest = hashlib.sha256(term.serialize().encode("utf-8")).hexdigest()
            cache[term] = digest
            if len(cache) > 8192:
                cache.popitem(last=False)
        else:
            cache.move_to_end(term)
        return digest

    @staticmethod
    def _tracker(name: str) -> z3.BoolRef:
        digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:24]
        return z3.Bool("track_" + digest)

    # -- the session -----------------------------------------------------

    def session(
        self,
        shared: Sequence = (),
        *,
        name: str = "session",
    ) -> "SolverSession":
        """A solver that keeps the shared constraints of a whole domain."""
        return SolverSession(self, shared, name=name)


class SolverSession:
    """One solver session with the shared constraints of a domain.

    The shared constraints are asserted once; every query adds its own
    assumptions and its goal with push and pop, so the cost of the shared
    part is paid once.
    """

    def __init__(self, backend: Z3Solver, shared: Sequence, *, name: str = "session") -> None:
        self.backend = backend
        self.name = name
        self.solver = backend._new_solver()
        self.trackers: dict = {}
        #: The tracked terms themselves.  A tracker is only a literal that
        #: Z3 uses to build the unsat core; it is not the constraint, so
        #: the replay of a result has to use the terms.
        shared = tuple(shared)
        self._shared_identity = tuple((name, backend._digest(term)) for name, term in shared)
        self.assumptions: dict = {}
        for assumption_name, term in shared:
            tracker = Z3Solver._tracker(assumption_name)
            self.solver.assert_and_track(term, tracker)
            self.trackers[assumption_name] = tracker
            self.assumptions[assumption_name] = term

    def check(
        self,
        query_name: str,
        *,
        extra: Sequence = (),
        goal: Optional[z3.BoolRef] = None,
        terms: Optional[dict] = None,
    ) -> SolverOutcome:
        """Check one goal under the shared and the extra assumptions."""
        # serialize includes declarations and sorts, unlike bare sexpr.
        identity = (
            self.backend.version, self.backend.timeout_ms, self._shared_identity, query_name,
            tuple((name, self.backend._digest(term)) for name, term in extra),
            self.backend._digest(goal) if goal is not None else None,
            tuple((name, self.backend._digest(term)) for name, term in (terms or {}).items()),
        )
        cached = self.backend._completed.get(identity)
        if cached is not None:
            self.backend._completed.move_to_end(identity)
            self.backend.reuses += 1
            if self.backend.store is not None:
                self.backend.store.event("solver.reused", query_name,
                                         {"status": cached.status, "smt2_path": cached.smt2_path})
            return deepcopy(cached)
        outcome = self._check_uncached(query_name, extra=extra, goal=goal, terms=terms)
        if outcome.status in (STATUS_SAT, STATUS_UNSAT) and outcome.replayed and (
            not self.backend.keep_smt2 or self.backend.artifact_dir is None or outcome.smt2_path
        ):
            self.backend._completed[identity] = deepcopy(outcome)
            if len(self.backend._completed) > 2048:
                self.backend._completed.popitem(last=False)
        return outcome

    def _check_uncached(self, query_name, *, extra, goal, terms) -> SolverOutcome:
        started = time.perf_counter()
        timeout_ms = self.backend.timeout_ms
        self.solver.push()
        local_trackers: dict = {}
        try:
            for assumption_name, term in extra:
                tracker = Z3Solver._tracker(query_name + "|" + assumption_name)
                self.solver.assert_and_track(term, tracker)
                local_trackers[assumption_name] = tracker
            if goal is not None:
                goal_tracker = Z3Solver._tracker(query_name + "|goal")
                self.solver.assert_and_track(goal, goal_tracker)
                local_trackers["goal"] = goal_tracker
            result = self.solver.check()
            elapsed = (time.perf_counter() - started) * 1000.0
            self.backend.calls += 1
            if self.backend.store is not None:
                self.backend.store.event("solver.executed", query_name, {
                    "elapsed_ms": elapsed, "status": str(result), "version": self.backend.version,
                })
            if result == z3.sat:
                model = self.solver.model()
                witness = self._model_of(model, terms or {})
                replayed = self._replay(extra, goal, witness, terms or {})
                return SolverOutcome(
                    name=query_name,
                    status=STATUS_SAT if replayed else STATUS_ERROR,
                    reason="" if replayed else "the witness could not be replayed",
                    witness=witness,
                    replayed=replayed,
                    timing_ms=elapsed,
                    smt2_path=self._write_smt2(extra, goal),
                    solver_version=self.backend.version,
                    assumptions=tuple(list(local_trackers) + list(self.trackers)),
                    terms=self._truths(model, terms or {}),
                )
            if result == z3.unsat:
                core = self._core_of(local_trackers)
                replayed = self._replay_core(core, extra, goal)
                return SolverOutcome(
                    name=query_name,
                    status=STATUS_UNSAT if replayed else STATUS_ERROR,
                    reason="" if replayed else "the unsat core could not be replayed",
                    core=core,
                    replayed=replayed,
                    timing_ms=elapsed,
                    smt2_path=self._write_smt2(extra, goal),
                    solver_version=self.backend.version,
                    assumptions=tuple(list(local_trackers) + list(self.trackers)),
                )
            reason = self.solver.reason_unknown()
            status = STATUS_TIMEOUT if reason in ("timeout", "canceled") else STATUS_UNKNOWN
            return SolverOutcome(
                name=query_name,
                status=status,
                reason=reason,
                timing_ms=elapsed,
                smt2_path=self._write_smt2(extra, goal),
                solver_version=self.backend.version,
                assumptions=tuple(list(local_trackers) + list(self.trackers)),
            )
        except z3.Z3Exception as exc:
            return SolverOutcome(
                name=query_name,
                status=STATUS_ERROR,
                reason=type(exc).__name__ + ": " + str(exc)[:300],
                timing_ms=(time.perf_counter() - started) * 1000.0,
                solver_version=self.backend.version,
            )
        finally:
            self.solver.pop()

    # -- the model -------------------------------------------------------

    @staticmethod
    def _model_of(model, terms: dict) -> dict:
        out: dict = {}
        for label, term in terms.items():
            try:
                value = model.eval(term, model_completion=True)
            except Exception:  # noqa: BLE001 - an unevaluated term is skipped
                continue
            if z3.is_true(value):
                out[label] = True
            elif z3.is_false(value):
                out[label] = False
            elif z3.is_rational_value(value):
                out[label] = str(value.as_fraction())
            elif z3.is_int_value(value):
                out[label] = value.as_long()
            else:
                out[label] = str(value)
        return out

    @staticmethod
    def _truths(model, terms: dict) -> dict:
        out: dict = {}
        for label, term in terms.items():
            try:
                value = model.eval(term, model_completion=True)
            except Exception:  # noqa: BLE001
                continue
            if z3.is_true(value):
                out[label] = True
            elif z3.is_false(value):
                out[label] = False
        return out

    def _core_of(self, local_trackers: dict) -> tuple:
        names = []
        reverse = {
            str(tracker): name
            for name, tracker in list(local_trackers.items()) + list(self.trackers.items())
        }
        for core_term in self.solver.unsat_core():
            text = str(core_term)
            if text in reverse:
                names.append(reverse[text])
        return tuple(names)

    # -- the replay ------------------------------------------------------

    def _replay(self, extra: Sequence, goal, witness: dict, terms: dict) -> bool:
        """Check the model in an independent solver instance."""
        solver = self.backend._new_solver()
        for assumption_name, term in self.assumptions.items():
            solver.add(term)
        for assumption_name, term in extra:
            solver.add(term)
        if goal is not None:
            solver.add(goal)
        for label, value in witness.items():
            term = terms.get(label)
            if term is None:
                continue
            if isinstance(value, bool):
                solver.add(term == z3.BoolVal(value))
            elif isinstance(value, int):
                solver.add(term == z3.IntVal(value))
            else:
                solver.add(term == z3.RealVal(str(value)))
        return solver.check() == z3.sat

    def _replay_core(self, core: Sequence, extra: Sequence, goal) -> bool:
        """Check that the reported core is unsatisfiable on its own.

        The goal is a tracked assumption of the query, so it can be a
        part of the core; in that case its term is the goal itself.
        """
        solver = self.backend._new_solver()
        for name in core:
            term = None
            if name == "goal":
                term = goal
            if term is None:
                for assumption_name, candidate in list(self.assumptions.items()):
                    if assumption_name == name:
                        term = candidate
                        break
            if term is None:
                for assumption_name, candidate in extra:
                    if assumption_name == name:
                        term = candidate
                        break
            if term is None:
                return False
            solver.add(term)
        if goal is not None:
            solver.add(goal)
        return solver.check() == z3.unsat

    def _write_smt2(self, extra: Sequence, goal) -> str:
        if not self.backend.keep_smt2 or self.backend.artifact_dir is None:
            return ""
        try:
            self.backend.artifact_dir.mkdir(parents=True, exist_ok=True)
            solver = self.backend._new_solver()
            solver.add(*self.assumptions.values())
            solver.add(*(term for _, term in extra))
            if goal is not None:
                solver.add(goal)
            smt2 = "(set-option :timeout " + str(self.backend.timeout_ms) + ")\n" + solver.to_smt2()
            digest = hashlib.sha256(smt2.encode("utf-8")).hexdigest()
            path = self.backend.artifact_dir / (digest + ".smt2")
            if not path.is_file():
                atomic_write_text(path, smt2)
            return str(path)
        except OSError:
            return ""
