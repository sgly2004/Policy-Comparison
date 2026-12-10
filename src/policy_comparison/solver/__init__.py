"""M4 solver backends: a Z3 backend and a Lean 4 backend.

The two backends implement the *same* semantics (Doc/02) over the shared
typed IR (policy_comparison.schemas).  The parts that describe the
semantics live in policy_comparison.solver.protocol; the parts that
*decide* them are two independent implementations:

* policy_comparison.solver.z3_backend -- SMT solving with named tracked
  assumptions, replayable models and replayable unsat cores.
* policy_comparison.solver.lean_backend -- exhaustive finite enumeration
  discharged by Lean own kernel (decide), producing checkable proofs and
  counterexample certificates.

Neither backend may silently weaken an unsupported fragment: an
unencodable fragment is reported as unsupported, never as a verdict.
"""
from __future__ import annotations

from typing import Any

from .protocol import (
    CheckOutcome,
    CheckSpec,
    SolverBackend,
    SolverQuery,
    SolverRun,
    build_specs,
    classify,
    compare,
    compare_with_run,
)
from .ir import IR_VERSION, SlotTable, UnsupportedFragment, collect_slots

__all__ = [
    "CheckOutcome",
    "CheckSpec",
    "IR_VERSION",
    "SlotTable",
    "SolverBackend",
    "SolverQuery",
    "SolverRun",
    "UnsupportedFragment",
    "build_specs",
    "classify",
    "collect_slots",
    "compare",
    "compare_with_run",
]


def __getattr__(name: str) -> Any:
    """Import the backends lazily so that a missing z3 only breaks Z3."""
    if name == "Z3Backend":
        from .z3_backend import Z3Backend

        return Z3Backend
    if name == "LeanBackend":
        from .lean_backend import LeanBackend

        return LeanBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
