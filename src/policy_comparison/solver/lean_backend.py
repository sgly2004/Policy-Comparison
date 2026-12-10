"""Lean 4 backend for the M4 solver (Doc/02 backend contract).

The Lean backend decides the *same* semantics as the Z3 backend, but with a
completely different procedure: it translates the IR fragment into a finite
structure (one Boolean per propositional atom, one Int per numeric slot),
enumerates the whole model space and lets Lean own kernel discharge the
result.

What Lean produces per check:

* a **proof of unsatisfiability**: the theorem
  ``anySat phi models = false`` proved by ``decide`` -- the enumeration and
  the formula are evaluated by the kernel, not by this backend;
* a **counterexample certificate**: the theorem ``phi witness = true`` for a
  concrete model, proved by ``decide``;
* an **unsat core**: a minimal subset of the named assumptions that is
  already unsatisfiable with the goal, again proved by ``decide``.

Rules that this backend obeys:

* no ``sorry``, no ``axiom``: every artefact is a theorem Lean checks;
* the goal is never assumed: the goal is the proposition being proved;
* "no proof found" is never reported as a counterexample -- an unsupported
  or undecided fragment is reported as such;
* a finite enumeration only proves the statement *inside the enumerated
  domain*, which is stated in the report and in the code;
* the backend never fabricates a verdict: a fragment outside the supported
  subset (an unbounded numeric slot, an entity comparison, a model space
  above the budget) is reported as unsupported.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from fractions import Fraction
from math import lcm
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from policy_comparison.schemas import Expr, ExprTypeKind

from .background import background_assumptions
from .ir import (
    UnsupportedFragment,
    collect_slots,
    enum_index,
    render_term,
    type_gate,
)
from policy_comparison.timepoints import parse_time_point

from .protocol import (
    CheckOutcome,
    CheckSpec,
    SolverBackend,
    SolverQuery,
    SolverRun,
    admitted_facts,
    rule_constraint_expr,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LEAN_DIR = REPO_ROOT / "lean"
DEFAULT_WORK_DIR = REPO_ROOT / "artifacts" / "local" / "solver" / "lean"

#: default budget for the enumerated model space of one check
DEFAULT_MAX_MODELS = 4096

_EVAL_RE = re.compile(r"M4\|([A-Za-z0-9_]+)\|(\d+)\|(sat|unsat)\|([^\"]*)")
_CORE_RE = re.compile(r"M4CORE\|([A-Za-z0-9_]+)\|(\d+)\|([01,]*)")

_LEAN_VERSION_CACHE = ""


def _lean_version(lean_dir: Path) -> str:
    """The version of the Lean toolchain, recorded in every result."""
    global _LEAN_VERSION_CACHE
    if _LEAN_VERSION_CACHE:
        return _LEAN_VERSION_CACHE
    env = os.environ.copy()
    elan_bin = Path.home() / ".elan" / "bin"
    env["PATH"] = f"{elan_bin}{os.pathsep}{env.get('PATH', '')}"
    try:
        proc = subprocess.run(
            ["lean", "--version"], cwd=lean_dir, env=env, capture_output=True, text=True, timeout=60
        )
        lines = (proc.stdout or proc.stderr or "unknown").strip().splitlines()
        _LEAN_VERSION_CACHE = lines[0] if lines else "unknown"
    except Exception:  # pragma: no cover - the toolchain check must not break a run
        _LEAN_VERSION_CACHE = "unknown"
    return _LEAN_VERSION_CACHE


class _LeanEncoder:
    """Translate the IR fragment into Lean Bool / Int expressions."""

    def __init__(self, table, scales) -> None:
        self.table = table
        self.scales = scales

    def _slot(self, expr: Expr) -> str:
        key = render_term(expr)
        kind = expr.type.kind
        if kind is ExprTypeKind.BOOL:
            return f"m.getB {self.table.bit_index[key]}"
        if kind in (
            ExprTypeKind.ENUM,
            ExprTypeKind.INT,
            ExprTypeKind.RATIONAL,
            ExprTypeKind.DURATION,
            ExprTypeKind.TIME_POINT,
        ):
            return f"m.getN {self.table.num_index[key]}"
        raise UnsupportedFragment(f"cannot encode a term of type {kind.value}")

    def bool_expr(self, expr: Expr) -> str:
        op = expr.op
        if op == "literal":
            if isinstance(expr.value, bool):
                return "true" if expr.value else "false"
            raise UnsupportedFragment("a non boolean literal in a boolean position")
        if op in ("var", "apply"):
            if expr.type.kind is not ExprTypeKind.BOOL:
                raise UnsupportedFragment("a non boolean term in a boolean position")
            return self._slot(expr)
        if op == "not":
            return f"(!({self.bool_expr(expr.args[0])}))"
        if op == "and":
            parts = [self.bool_expr(a) for a in expr.args]
            return "(" + " && ".join(f"({p})" for p in parts) + ")"
        if op == "or":
            parts = [self.bool_expr(a) for a in expr.args]
            return "(" + " || ".join(f"({p})" for p in parts) + ")"
        if op == "implies":
            left = self.bool_expr(expr.args[0])
            right = self.bool_expr(expr.args[1])
            return f"((!({left})) || ({right}))"
        if op == "eq":
            left_expr, right_expr = expr.args[0], expr.args[1]
            if left_expr.type.kind is ExprTypeKind.BOOL:
                left = self.bool_expr(left_expr)
                right = self.bool_expr(right_expr)
                return f"(({left}) == ({right}))"
            if left_expr.type.kind is ExprTypeKind.ENTITY_TYPE:
                if render_term(left_expr) == render_term(right_expr):
                    return "true"
                raise UnsupportedFragment(
                    "the identity of two distinct entity terms is not decidable"
                )
            left, right = self.comparable(left_expr, right_expr)
            return f"(decide (({left}) = ({right})))"
        if op in ("lt", "le", "gt", "ge"):
            left, right = self.comparable(*expr.args)
            symbol = {"lt": "<", "le": "<=", "gt": ">", "ge": ">="}[op]
            return f"(decide ({left} {symbol} {right}))"
        raise UnsupportedFragment(f"unsupported operator {op!r} in a boolean position")

    def comparable(self, *args: Expr) -> list[str]:
        terms = [self.numeric_expr(arg) for arg in args]
        scale = lcm(*(denominator for _, denominator in terms))
        return [f"({term}) * ({scale // denominator} : Int)" for term, denominator in terms]

    def numeric_expr(self, expr: Expr) -> tuple[str, int]:
        op = expr.op
        if op == "literal":
            if isinstance(expr.value, bool):
                raise UnsupportedFragment("a boolean literal in a numeric position")
            if isinstance(expr.value, int):
                return f"({expr.value} : Int)", 1
            if expr.type.kind is ExprTypeKind.TIME_POINT:
                # 与 Z3 端共用同一编码: 自 1970-01-01 起的整数天
                return f"({parse_time_point(expr.value)} : Int)", 1
            domain = expr.type.domain or ()
            return f"({enum_index(domain, expr.value)} : Int)", 1
        if op in ("var", "apply"):
            return self._slot(expr), self.scales.get(render_term(expr), 1)
        if op in ("add", "sub"):
            terms = [self.numeric_expr(arg) for arg in expr.args]
            scale = lcm(*(denominator for _, denominator in terms))
            normalized = [f"(({term}) * ({scale // denominator} : Int))" for term, denominator in terms]
            operator = " + " if op == "add" else " - "
            return "(" + operator.join(normalized) + ")", scale
        if op == "mul_const":
            constant = expr.args[1].value
            if not isinstance(constant, int) or isinstance(constant, bool):
                raise UnsupportedFragment("mul_const needs an integer literal constant")
            left, scale = self.numeric_expr(expr.args[0])
            return f"(({left}) * ({constant} : Int))", scale
        raise UnsupportedFragment(f"unsupported operator {op!r} in a numeric position")


def _slot_bounds(query: SolverQuery, table) -> Dict[str, Tuple[int, int]]:
    """The finite domain of every numeric slot of a query.

    An enum slot is bounded by its domain; every other numeric slot must
    carry an explicit finite bound, otherwise the fragment is not bounded
    and the backend must not answer (Doc/02: a finite quantification needs
    an explicit finite domain).
    """
    out = {}
    for key, scale in query.rational_scales.items():
        if key not in table.rational_slots or type(scale) is not int or scale <= 0:
            raise UnsupportedFragment(f"invalid rational scale for slot {key!r}")
    unknown = query.bounds.numeric_bounds.keys() - table.num_index.keys()
    if unknown:
        raise UnsupportedFragment(f"numeric bounds declared for unknown slots: {sorted(unknown)}")
    for key in table.nums:
        domain = table.enum_domains.get(key)
        if domain is not None:
            lower, upper = query.bounds.numeric_bounds.get(key, (None, None))
            lo = max(lower, 0) if lower is not None else 0
            hi = min(upper, len(domain) - 1) if upper is not None else len(domain) - 1
            out[key] = (lo, hi)
            continue
        declared = query.bounds.numeric_bounds.get(key)
        if declared is None:
            raise UnsupportedFragment(f"numeric slot {key} has no finite bound")
        lo, hi = declared
        if lo is None or hi is None:
            raise UnsupportedFragment(f"numeric slot {key} has an open bound")
        if int(hi) < int(lo):
            raise UnsupportedFragment(f"numeric slot {key} has an empty domain")
        scale = query.rational_scales.get(key)
        if key in table.rational_slots and scale is None:
            raise UnsupportedFragment(f"rational slot {key!r} has no discrete scale")
        out[key] = (lo * (scale or 1), hi * (scale or 1))
    return out


def _model_space_size(table, bounds) -> int:
    size = 2 ** len(table.bits)
    for lo, hi in bounds.values():
        size *= max(0, hi - lo + 1)
    return size


def _ns_name(query_id: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in query_id)
    return f"M4_{safe}"


@dataclass
class _Sub:
    """One concrete Lean question of one check."""

    check: str
    index: int
    assumption_indices: Tuple[int, ...]
    goal: Expr


@dataclass
class _Prepared:
    """Everything the code generator needs for one query."""

    assumption_list: List[Tuple[str, Expr]]
    subs: List[_Sub]
    table: object
    bounds: Dict[str, Tuple[int, int]]
    scales: dict[str, int]
    namespace: str
    bit_count: int
    bounds_literal: str


class LeanBackend(SolverBackend):
    """The Lean 4 backend of the M4 solver."""

    name = "lean"

    def __init__(
        self,
        lean_dir: Optional[Path] = None,
        work_dir: Optional[Path] = None,
        max_models: int = DEFAULT_MAX_MODELS,
        timeout_s: int = 900,
        keep_artifacts: bool = True,
        jobs: int = 4,
    ) -> None:
        self.lean_dir = Path(lean_dir).resolve() if lean_dir else DEFAULT_LEAN_DIR
        self.work_dir = Path(work_dir).resolve() if work_dir else DEFAULT_WORK_DIR
        self.max_models = max_models
        self.timeout_s = timeout_s
        self.keep_artifacts = keep_artifacts
        self.jobs = jobs
        self.version = f"lean-{_lean_version(self.lean_dir)}"

    # -- process helpers -----------------------------------------------

    def _run(self, argv: Sequence[str], cwd: Path, timeout_s: Optional[float] = None) -> Tuple[int, str]:
        env = os.environ.copy()
        elan_bin = Path.home() / ".elan" / "bin"
        env["PATH"] = f"{elan_bin}{os.pathsep}{env.get('PATH', '')}"
        try:
            proc = subprocess.run(
                list(argv),
                cwd=str(cwd),
                env=env,
                capture_output=True,
                text=True,
                timeout=min(self.timeout_s, timeout_s) if timeout_s else self.timeout_s,
            )
        except subprocess.TimeoutExpired:
            return 124, "timeout"
        except OSError as exc:
            return 127, str(exc)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")

    def ensure_built(self) -> Tuple[int, str]:
        """Build the Lean library (the backend only needs Lean core)."""
        return self._run(["lake", "build"], self.lean_dir)

    # -- preparation ---------------------------------------------------

    def _prepare(self, query: SolverQuery, specs: Sequence[CheckSpec]) -> _Prepared:
        gate = type_gate(
            [query.target] + list(query.rules),
            admitted_facts(query),
            query.snapshot,
        )
        if gate:
            raise UnsupportedFragment(gate)
        table = collect_slots(
            [query.target, *query.rules],
            admitted_facts(query),
            extra=tuple(background_assumptions(query).values()),
        )
        bounds = _slot_bounds(query, table)
        size = _model_space_size(table, bounds)
        if size > self.max_models:
            raise UnsupportedFragment(
                f"the model space of {size} models exceeds the budget of {self.max_models}"
            )
        assumption_list: List[Tuple[str, Expr]] = []
        index: Dict[str, int] = {}
        for fact in admitted_facts(query):
            aid = f"fact:{fact.id}"
            index[aid] = len(assumption_list)
            assumption_list.append((aid, fact.expr))
        for rule in query.rules:
            aid = f"rule:{rule.rule_id}"
            index[aid] = len(assumption_list)
            assumption_list.append((aid, rule_constraint_expr(rule)))
        # the background axioms (validated registry relations)
        for aid, expr in background_assumptions(query).items():
            index[aid] = len(assumption_list)
            assumption_list.append((aid, expr))
        subs: List[_Sub] = []
        for spec in specs:
            for sub_index, sub in enumerate(spec.subs):
                indices = tuple(index[a] for a in sub.assumptions)
                subs.append(_Sub(spec.name, sub_index, indices, sub.goal))
        items = []
        for key in table.nums:
            lo, hi = bounds[key]
            items.append(f"({lo}, {hi})")
        return _Prepared(
            assumption_list=assumption_list,
            subs=subs,
            table=table,
            bounds=bounds,
            scales=query.rational_scales,
            namespace=_ns_name(query.query_id),
            bit_count=len(table.bits),
            bounds_literal="[" + ", ".join(items) + "]",
        )

    # -- code generation -----------------------------------------------

    def _encoder_for(self, prepared: _Prepared) -> _LeanEncoder:
        return _LeanEncoder(prepared.table, prepared.scales)

    def _eval_source(self, prepared: _Prepared) -> str:
        encoder = self._encoder_for(prepared)
        ns = prepared.namespace
        lines = [
            "import PolicyM4.Core",
            "",
            "set_option maxRecDepth 1000000",
            "set_option linter.unusedVariables false",
            "",
            f"namespace {ns}",
            "",
            f"def ms : List PolicyM4.Model := PolicyM4.models {prepared.bit_count} {prepared.bounds_literal}",
            "",
        ]
        for i, (aid, expr) in enumerate(prepared.assumption_list):
            lines.append(f"def A{i} (m : PolicyM4.Model) : Bool := {encoder.bool_expr(expr)}")
        for i, sub in enumerate(prepared.subs):
            lines.append(f"def G{i} (m : PolicyM4.Model) : Bool := {encoder.bool_expr(sub.goal)}")
        for i, sub in enumerate(prepared.subs):
            parts = [f"(A{a} m)" for a in sub.assumption_indices] + [f"(G{i} m)"]
            lines.append(f"def P{i} (m : PolicyM4.Model) : Bool := " + " && ".join(parts))
        lines.append("")
        for i, sub in enumerate(prepared.subs):
            lines.append(
                f'#eval "M4|{sub.check}|{sub.index}|" ++ (if PolicyM4.anySat P{i} ms '
                'then "sat" else "unsat") ++ "|" ++ PolicyM4.renderOption '
                f'(PolicyM4.firstSat P{i} ms)'
            )
            aid_list = ", ".join(f"A{a}" for a in sub.assumption_indices)
            lines.append(
                f'#eval if PolicyM4.anySat P{i} ms then "" else '
                f'"M4CORE|{sub.check}|{sub.index}|" ++ PolicyM4.renderFlags '
                f'(PolicyM4.minimizeFlags [{aid_list}] G{i} ms '
                f'(PolicyM4.allTrue {len(sub.assumption_indices)}))'
            )
        lines.append("")
        lines.append(f"end {ns}")
        return "\n".join(lines) + "\n"

    def _certificate_source(
        self,
        prepared: _Prepared,
        results: Dict[Tuple[str, int], Dict[str, object]],
    ) -> Tuple[str, List[Tuple[int, str, int]]]:
        """The file whose theorems Lean must check.

        Returns the source and the map from source line to (check, sub)
        so that a failing theorem can be attributed to its check.
        """
        ns = prepared.namespace
        lines = [
            "import PolicyM4.Core",
            "",
            "set_option maxRecDepth 1000000",
            "set_option linter.unusedVariables false",
            "",
            f"namespace {ns}",
            "",
            f"def ms : List PolicyM4.Model := PolicyM4.models {prepared.bit_count} {prepared.bounds_literal}",
            "",
        ]
        for i, (aid, expr) in enumerate(prepared.assumption_list):
            lines.append(f"def A{i} (m : PolicyM4.Model) : Bool := {self._encoder_for(prepared).bool_expr(expr)}")
        for i, sub in enumerate(prepared.subs):
            lines.append(f"def G{i} (m : PolicyM4.Model) : Bool := {self._encoder_for(prepared).bool_expr(sub.goal)}")
        for i, sub in enumerate(prepared.subs):
            parts = [f"(A{a} m)" for a in sub.assumption_indices] + [f"(G{i} m)"]
            lines.append(f"def P{i} (m : PolicyM4.Model) : Bool := " + " && ".join(parts))
        lines.append("")
        attribution: List[Tuple[int, str, int]] = []
        theorem_names: list[str] = []
        for i, sub in enumerate(prepared.subs):
            info = results.get((sub.check, sub.index))
            if not info:
                continue
            status = str(info.get("status"))
            if status == "sat":
                lines.append(
                    f"theorem sub{i}_sat : PolicyM4.anySat P{i} ms = true := rfl"
                )
                attribution.append((len(lines), sub.check, sub.index))
                theorem_names.append(f"sub{i}_sat")
                model = str(info.get("model", ""))
                if model:
                    lines.append(
                        f"theorem sub{i}_witness : P{i} {model} = true := rfl"
                    )
                    attribution.append((len(lines), sub.check, sub.index))
                    theorem_names.append(f"sub{i}_witness")
            elif status == "unsat":
                lines.append(
                    f"theorem sub{i}_unsat : PolicyM4.anySat P{i} ms = false := rfl"
                )
                attribution.append((len(lines), sub.check, sub.index))
                theorem_names.append(f"sub{i}_unsat")
                flags = str(info.get("core", ""))
                aid_list = ", ".join(f"A{a}" for a in sub.assumption_indices)
                flag_list = ", ".join(
                    "true" if part.strip() == "1" else "false"
                    for part in flags.split(",")
                    if part.strip() != ""
                )
                lines.append(
                    f"theorem sub{i}_core : PolicyM4.anySatAssumptions [{aid_list}] "
                    f"[{flag_list}] G{i} ms = false := rfl"
                )
                attribution.append((len(lines), sub.check, sub.index))
                theorem_names.append(f"sub{i}_core")
        lines.append("")
        for name in theorem_names:
            lines.append(f"#print axioms {name}")
        lines.append(f"end {ns}")
        return "\n".join(lines) + "\n", attribution

    # -- the two Lean phases -------------------------------------------

    def run(self, query: SolverQuery, specs: Sequence[CheckSpec]) -> SolverRun:
        return self.run_batch([(query, specs)])[query.query_id]

    def run_batch(self, items) -> Dict[str, SolverRun]:
        started = time.perf_counter()
        prepared_items = []
        runs: Dict[str, SolverRun] = {}
        for query, specs in items:
            try:
                prepared = self._prepare(query, specs)
            except UnsupportedFragment as exc:
                reason = f"{exc.reason} {exc.detail}".strip()
                runs[query.query_id] = SolverRun(
                    backend=self.name,
                    version=self.version,
                    checks={
                        spec.name: CheckOutcome(
                            name=spec.name,
                            status="unsupported",
                            reason=reason,
                        )
                        for spec in specs
                    },
                    diagnostics=(reason,),
                )
                continue
            prepared_items.append((query, specs, prepared))
        if not prepared_items:
            return runs

        build_code, build_log = self.ensure_built()
        if build_code != 0:
            for query, specs, prepared in prepared_items:
                runs[query.query_id] = SolverRun(
                    backend=self.name,
                    version=self.version,
                    checks={
                        spec.name: CheckOutcome(
                            name=spec.name,
                            status="error",
                            reason=f"lake build failed: {build_log.strip()[:400]}",
                        )
                        for spec in specs
                    },
                    diagnostics=("lake build failed",),
                )
            return runs

        # phase 1: Lean evaluates the enumeration and reports the status
        eval_jobs = []
        for query, specs, prepared in prepared_items:
            path = self.work_dir / query.query_hash / "eval.lean"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(self._eval_source(prepared), encoding="utf-8")
            eval_jobs.append((query, specs, prepared, path))
        with ThreadPoolExecutor(max_workers=self.jobs) as pool:
            outputs = list(
                pool.map(
                    lambda job: self._run(
                        ["lake", "env", "lean", str(job[3])], self.lean_dir, job[0].timeout_ms / 1000
                    ),
                    eval_jobs,
                )
            )

        parsed: Dict[str, Tuple[Dict, Dict, str, int]] = {}
        for (query, specs, prepared, path), (code, out) in zip(eval_jobs, outputs):
            path.with_suffix(".log").write_text(out, encoding="utf-8")
            statuses: Dict[Tuple[str, int], Tuple[str, str]] = {}
            cores: Dict[Tuple[str, int], str] = {}
            for match in _EVAL_RE.finditer(out):
                statuses[(match.group(1), int(match.group(2)))] = (
                    match.group(3),
                    match.group(4),
                )
            for match in _CORE_RE.finditer(out):
                cores[(match.group(1), int(match.group(2)))] = match.group(3)
            parsed[query.query_id] = (statuses, cores, out, code)

        # phase 2: Lean checks the certificates of the reported answers
        cert_jobs = []
        for query, specs, prepared in prepared_items:
            statuses, cores, eval_output, eval_code = parsed[query.query_id]
            results: Dict[Tuple[str, int], Dict[str, object]] = {}
            for sub in prepared.subs:
                if eval_code:
                    status, model = ("timeout" if eval_code == 124 else "error"), ""
                else:
                    status, model = statuses.get((sub.check, sub.index), ("unknown", ""))
                results[(sub.check, sub.index)] = {
                    "status": status,
                    "model": _model_literal(model),
                    "render": model,
                    "core": cores.get((sub.check, sub.index), ""),
                }
            source, attribution = self._certificate_source(prepared, results)
            path = self.work_dir / query.query_hash / "certificate.lean"
            path.write_text(source, encoding="utf-8")
            cert_jobs.append((query, specs, prepared, path, results, attribution))
        with ThreadPoolExecutor(max_workers=self.jobs) as pool:
            cert_outputs = list(
                pool.map(
                    lambda job: self._run(
                        ["lake", "env", "lean", str(job[3])], self.lean_dir, job[0].timeout_ms / 1000
                    ),
                    cert_jobs,
                )
            )

        for (query, specs, prepared, path, results, attribution), (code, out) in zip(
            cert_jobs, cert_outputs
        ):
            path.with_suffix(".log").write_text(out, encoding="utf-8")
            runs[query.query_id] = self._assemble(
                query,
                specs,
                prepared,
                results,
                attribution,
                code,
                out,
            )
            runs[query.query_id].timing_ms = (time.perf_counter() - started) * 1000
        return runs

    def _assemble(
        self,
        query: SolverQuery,
        specs: Sequence[CheckSpec],
        prepared: _Prepared,
        results: Dict[Tuple[str, int], Dict[str, object]],
        attribution: List[Tuple[int, str, int]],
        code: int,
        out: str,
    ) -> SolverRun:
        """Turn the Lean answers and the certificate report into a run."""
        failed_lines = _failed_lines(out)
        sub_map = {(sub.check, sub.index): sub for sub in prepared.subs}
        failed_checks: Dict[str, str] = {}
        for line, check, _sub_index in attribution:
            if line in failed_lines and check not in failed_checks:
                failed_checks[check] = "the Lean certificate did not compile"

        checks: Dict[str, CheckOutcome] = {}
        diagnostics = []
        if "depends on axioms:" in out:
            code = 1
            diagnostics.append("a generated certificate has unresolved axiom dependencies")
        if code != 0:
            diagnostics.append("the Lean certificate file did not compile")
            diagnostics.append(out.strip()[:800])
        for spec in specs:
            statuses = []
            witness: Dict[str, object] = {}
            core: Tuple[str, ...] = ()
            reason = ""
            sub_results = []
            for index in range(len(spec.subs)):
                info = results.get((spec.name, index))
                if not info:
                    statuses.append("unknown")
                    continue
                status = str(info.get("status"))
                statuses.append(status)
                sub_result: dict = {"index": index, "status": status}
                sub_results.append(sub_result)
                sub = sub_map[(spec.name, index)]
                if status == "sat":
                    sub_result.update(witness=_witness_from(prepared, str(info.get("render", ""))),
                                      witness_replayed=code == 0)
                elif status == "unsat":
                    sub_result.update(core=_core_from(prepared, str(info.get("core", "")), sub.assumption_indices),
                                      core_replayed=code == 0)
                if status == "sat" and not witness:
                    witness = _witness_from(prepared, str(info.get("render", "")))
                if status == "unsat" and not core:
                    sub = sub_map[(spec.name, index)]
                    core = _core_from(prepared, str(info.get("core", "")), sub.assumption_indices)
            status = _combine_statuses(statuses)
            if code == 124:
                status = "timeout"
                reason = "Lean certificate check timed out"
            elif spec.name in failed_checks:
                status = "error"
                reason = failed_checks[spec.name]
            elif code != 0 and status != "unknown":
                status = "error"
                reason = "the Lean certificate file did not compile"
            checks[spec.name] = CheckOutcome(
                name=spec.name,
                status=status,
                reason=reason,
                witness=witness,
                core=core,
                core_replayed=(status == "unsat" and code == 0),
                witness_replayed=(status == "sat" and code == 0),
                artifacts={
                    "lean_certificate": str(self.work_dir / query.query_hash / "certificate.lean"),
                    "lean_certificate_log": str(self.work_dir / query.query_hash / "certificate.log"),
                    "lean_evaluation": str(self.work_dir / query.query_hash / "eval.lean"),
                    "lean_evaluation_log": str(self.work_dir / query.query_hash / "eval.log"),
                },
                sub_results=tuple(sub_results),
            )
        return SolverRun(
            backend=self.name,
            version=self.version,
            checks=checks,
            diagnostics=tuple(diagnostics),
        )


def _combine_statuses(statuses: Sequence[str]) -> str:
    """Combine the answers of the sub-questions of one check."""
    if not statuses:
        return "unknown"
    if "sat" in statuses:
        return "sat"
    if "unsupported" in statuses:
        return "unsupported"
    if all(status == "unsat" for status in statuses):
        return "unsat"
    if "error" in statuses:
        return "error"
    if "timeout" in statuses:
        return "timeout"
    return "unknown"


def _failed_lines(output: str) -> set:
    """Source lines of a Lean file that carry an error."""
    return {int(match.group(1)) for match in re.finditer(r":(\d+):(\d+): error:", output)}


def _model_literal(rendering: str) -> str:
    """Turn the rendering of a model into a Lean literal."""
    bits: List[str] = []
    nums: List[str] = []
    for part in rendering.split(";"):
        if part.startswith("bits="):
            bits = [b for b in part[len("bits="):].split(",") if b != ""]
        elif part.startswith("nums="):
            nums = [n for n in part[len("nums="):].split(",") if n != ""]
    bit_literal = ", ".join("true" if b.strip() == "1" else "false" for b in bits)
    num_literal = ", ".join(n.strip() for n in nums)
    return "\u27e8[" + bit_literal + "], [" + num_literal + "]\u27e9"


def _witness_from(prepared: _Prepared, rendering: str) -> Dict[str, object]:
    """The model of a Lean answer, keyed by the structural slot keys."""
    bits: List[str] = []
    nums: List[str] = []
    for part in rendering.split(";"):
        if part.startswith("bits="):
            bits = [b for b in part[len("bits="):].split(",") if b != ""]
        elif part.startswith("nums="):
            nums = [n for n in part[len("nums="):].split(",") if n != ""]
    out: Dict[str, object] = {}
    for index, key in enumerate(prepared.table.bits):
        if index < len(bits):
            out[key] = bits[index].strip() == "1"
    for index, key in enumerate(prepared.table.nums):
        if index < len(nums):
            raw = int(nums[index].strip())
            if key in prepared.table.enum_domains:
                out[key] = prepared.table.enum_domains[key][raw]
            else:
                number = Fraction(raw, prepared.scales.get(key, 1))
                out[key] = number.numerator if number.denominator == 1 else str(number)
    return out


def _core_from(prepared: _Prepared, flags: str, indices: Sequence[int]) -> Tuple[str, ...]:
    """The assumption ids that survive in the Lean unsat core."""
    if not flags:
        return ()
    parts = [f for f in flags.split(",")]
    out = []
    for position, flag in enumerate(parts):
        if flag.strip() == "1" and position < len(indices):
            out.append(prepared.assumption_list[indices[position]][0])
    return tuple(out)
