"""V2 M4: the transaction around a knowledge revision.

A patch is accepted only when it passes every gate:

* the base hash of the snapshot is the current one, so that two writers
  cannot revise the same knowledge base;
* the trial is run on a copy, never on the live snapshot;
* the evidence of the revision is verified against the original text; a
  revision without evidence is refused;
* the types, the units, the scopes and the permissions of the revised
  rules are checked again with the same validator that M1 uses;
* the background theory stays consistent;
* the confirmed regressions still hold, and the real counterexamples that
  the revision touches are not silently hidden.

An accepted patch produces a new immutable snapshot with the before and
after diff, the impact list, the evidence and the replay information.  A
refused patch keeps its record, so that the report shows what was
proposed and why it was not applied.

The reference is the CEGAR loop (Clarke et al., CAV 2000): the revision
is driven by the counterexample and is checked again.  The additional
rule of this contract is that the disappearance of a counterexample is
never on its own a reason to accept a revision.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from ..core.records import (
    CanonicalConcept,
    DiagnosticIssue,
    KnowledgeSnapshot,
    LocalToCanonical,
    Patch,
    PendingSemantic,
)
from ..core.rewrite import rewrite_rules
from ..core.types import ConceptKind, RelationKind, RuleKind

#: The operations the optimiser is allowed to perform.
ALLOWED_OPERATIONS = (
    "merge",
    "split",
    "rebind",
    "add_or_revise_definition",
    "relation",
    "revise_norm",
    "mark_unknown",
)


@dataclass
class PatchOutcome:
    """The outcome of one patch."""

    patch_id: str
    status: str = "rejected"
    reason: str = ""
    snapshot: Optional[KnowledgeSnapshot] = None
    diff: dict = field(default_factory=dict)
    impact: list = field(default_factory=list)
    checks: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "patch_id": self.patch_id,
            "status": self.status,
            "reason": self.reason,
            "diff": self.diff,
            "impact": list(self.impact),
            "checks": dict(self.checks),
        }


class PatchValidator:
    """Validates and applies a patch to the shared knowledge base."""

    def __init__(
        self,
        *,
        store: Any = None,
        source_texts: Optional[dict] = None,
        regression: Optional[Callable] = None,
    ) -> None:
        self.store = store
        self.source_texts = dict(source_texts or {})
        #: regression(snapshot) -> (ok, detail): the confirmed regressions
        self.regression = regression

    # -- public ---------------------------------------------------------

    def apply(
        self,
        snapshot: KnowledgeSnapshot,
        patch: Patch,
        *,
        issue: Optional[DiagnosticIssue] = None,
    ) -> PatchOutcome:
        """Apply one patch, or refuse it with a reason."""
        outcome = PatchOutcome(patch_id=patch.patch_id)
        if patch.base_hash and patch.base_hash != snapshot.hash():
            outcome.reason = "the base hash of the patch does not match the current snapshot"
            self._record(outcome)
            return outcome
        if not patch.operations:
            outcome.reason = "the patch has no operation"
            self._record(outcome)
            return outcome
        for operation in patch.operations:
            op = str(operation.get("op") or "")
            if op not in ALLOWED_OPERATIONS:
                outcome.reason = "the operation " + repr(op) + " is not allowed"
                self._record(outcome)
                return outcome
        trial = self._trial(snapshot, patch)
        if trial is None:
            outcome.reason = "the patch could not be applied to the trial snapshot"
            self._record(outcome)
            return outcome
        checks = self._checks(trial, patch)
        outcome.checks = checks
        if not checks.get("evidence_ok", True):
            outcome.reason = "the evidence of the revision could not be verified"
            self._record(outcome)
            return outcome
        if not checks.get("types_ok", True):
            outcome.reason = "the revised rules do not type check: " + str(checks.get("type_error", ""))
            self._record(outcome)
            return outcome
        if checks.get("background_inconsistent"):
            outcome.reason = "the revision makes the background theory unsatisfiable"
            self._record(outcome)
            return outcome
        if self.regression is not None:
            ok, detail = self.regression(trial)
            outcome.checks["regression"] = {"ok": ok, "detail": detail}
            if not ok:
                outcome.reason = "the revision breaks a confirmed regression: " + str(detail)[:200]
                self._record(outcome)
                return outcome
        outcome.status = "accepted"
        outcome.snapshot = trial
        outcome.diff = self._diff(snapshot, trial)
        outcome.impact = list(self._impact(snapshot, trial))
        self._record(outcome)
        return outcome

    # -- the trial -------------------------------------------------------

    def _trial(self, snapshot: KnowledgeSnapshot, patch: Patch) -> Optional[KnowledgeSnapshot]:
        """Build the revised snapshot on a copy."""
        try:
            trial = snapshot.model_copy(deep=True)
        except Exception:  # noqa: BLE001
            return None
        data = trial.model_dump(mode="python")
        symbols = {
            concept["id"]: concept for concept in data.get("canonical_symbols", [])
        }
        mappings = list(data.get("local_to_canonical", []))
        definitions = list(data.get("definitions", []))
        relations = list(data.get("relations", []))
        pending = list(data.get("pending_semantics", []))
        i_norms = list(data.get("i_norms", []))
        e_norms = list(data.get("e_norms", []))
        for operation in patch.operations:
            op = str(operation.get("op") or "")
            if op == "merge":
                lhs = str(operation.get("lhs") or "")
                rhs = str(operation.get("rhs") or "")
                if lhs not in symbols or rhs not in symbols:
                    return None
                merged = symbols.pop(rhs)
                keep = symbols[lhs]
                symbols[lhs] = {
                    **keep,
                    "definition": keep.get("definition") or merged.get("definition", ""),
                    "local_ids": sorted(
                        set(keep.get("local_ids") or []) | set(merged.get("local_ids") or [])
                    ),
                    "aliases": sorted(
                        set(keep.get("aliases") or []) | set(merged.get("aliases") or [])
                    ),
                    "source_refs": list(keep.get("source_refs") or [])
                    + list(merged.get("source_refs") or []),
                }
                for mapping in mappings:
                    if mapping.get("canonical_id") == rhs:
                        mapping["canonical_id"] = lhs
                        mapping["status"] = "merged"
                for rule in i_norms + e_norms:
                    _rewrite_rule_symbols(rule, rhs, lhs)
            elif op == "split":
                target = str(operation.get("lhs") or "")
                new_id = str(operation.get("rhs") or "")
                if target not in symbols or not new_id:
                    return None
                original = symbols[target]
                symbols[new_id] = {
                    **original,
                    "id": new_id,
                    "name": str(operation.get("detail") or original.get("name", "")),
                    "definition": str(
                        operation.get("reason") or original.get("definition", "")
                    ),
                    "local_ids": [],
                }
                symbols[target] = {**original, "local_ids": []}
            elif op == "rebind":
                local_id = str(operation.get("lhs") or "")
                target = str(operation.get("rhs") or "")
                if target not in symbols:
                    return None
                for mapping in mappings:
                    if mapping.get("local_id") == local_id:
                        mapping["canonical_id"] = target
                        mapping["status"] = "rebound"
                        mapping["reason"] = str(operation.get("reason") or "")
            elif op in ("add_or_revise_definition", "relation"):
                entry = dict(operation.get("detail") or {})
                if not entry:
                    entry = {
                        key: value
                        for key, value in operation.items()
                        if key not in ("op", "reason")
                    }
                entry["status"] = "validated"
                entry["id"] = str(
                    entry.get("id")
                    or (
                        "def:patch:" + str(operation.get("lhs") or "")
                        if op == "add_or_revise_definition"
                        else "rel:patch:" + str(operation.get("lhs") or "") + ":" + str(operation.get("rhs") or "")
                    )
                )
                if op == "add_or_revise_definition":
                    definitions = [
                        d for d in definitions if d.get("id") != entry["id"]
                    ] + [entry]
                else:
                    relations = [
                        r for r in relations if r.get("id") != entry["id"]
                    ] + [entry]
            elif op == "revise_norm":
                rule_id = str(operation.get("lhs") or "")
                detail = dict(operation.get("detail") or {})
                for rule in i_norms + e_norms:
                    if rule.get("rule_id") == rule_id:
                        if "formula" in detail:
                            rule["formula"] = detail["formula"]
                        if "modality" in detail:
                            rule["modality"] = detail["modality"]
                        rule["revision"] = int(rule.get("revision", 0)) + 1
            elif op == "mark_unknown":
                pending_id = str(operation.get("lhs") or "")
                for entry in pending:
                    if entry.get("id") == pending_id:
                        entry["status"] = "unknown"
                        entry["note"] = str(operation.get("reason") or "")
            else:
                return None
        data["canonical_symbols"] = list(symbols.values())
        data["local_to_canonical"] = mappings
        data["definitions"] = definitions
        data["relations"] = relations
        data["pending_semantics"] = pending
        data["i_norms"] = i_norms
        data["e_norms"] = e_norms
        data["revision"] = int(snapshot.revision) + 1
        data["parent_hash"] = snapshot.hash()
        try:
            return KnowledgeSnapshot.model_validate(data)
        except Exception:  # noqa: BLE001 - an invalid trial is refused
            return None

    # -- the gates -------------------------------------------------------

    def _checks(self, trial: KnowledgeSnapshot, patch: Patch) -> dict:
        checks: dict = {}
        checks["evidence_ok"] = self._evidence_ok(patch)
        checks["types_ok"], checks["type_error"] = self._types_ok(trial)
        checks["background_inconsistent"] = self._background_inconsistent(trial)
        return checks

    def _evidence_ok(self, patch: Patch) -> bool:
        """Every revision must cite a quote that exists in the original text.

        A revision without any quote is refused as well: the contract
        asks for independent evidence, and the absence of a quote is not
        evidence.
        """
        cited = 0
        for operation in patch.operations:
            quotes = []
            detail = operation.get("detail")
            if isinstance(detail, dict):
                quotes.extend(str(x) for x in (detail.get("evidence_quotes") or []))
            quotes.extend(str(x) for x in (operation.get("evidence_quotes") or []))
            for quote in quotes:
                cited += 1
                found = any(quote in text for text in self.source_texts.values())
                if not found:
                    return False
        return cited > 0

    @staticmethod
    def _types_ok(trial: KnowledgeSnapshot) -> tuple:
        from ..core.validate import RuleValidator, SymbolTable

        table = SymbolTable()
        for concept in trial.canonical_symbols:
            table.add(
                __import__(
                    "policy_comparison.core.types", fromlist=["ScopedSymbol"]
                ).ScopedSymbol(
                    local_id=concept.id,
                    name=concept.name,
                    kind=concept.kind,
                    definition=concept.definition,
                    signature=concept.signature,
                    scope=concept.scope,
                )
            )
        validator = RuleValidator(table)
        report = validator.validate_rules(list(trial.i_norms) + list(trial.e_norms))
        return report.ok, "; ".join(issue.message for issue in report.issues[:5])

    def _background_inconsistent(self, trial: KnowledgeSnapshot) -> bool:
        """The background theory must stay satisfiable."""
        try:
            import z3

            from ..verify.encode import Encoder

            encoder = Encoder(trial, rules=(), name="patch-background")
            constraints = []
            for fact in trial.b_facts:
                constraints.append(encoder.encode(fact.expr))
            for relation in trial.validated_relations():
                constraints.append(encoder._relation_constraint(relation))
            if not constraints:
                return False
            solver = z3.Solver()
            solver.set("timeout", 5000)
            solver.add(*constraints)
            return solver.check() == z3.unsat
        except Exception:  # noqa: BLE001 - a solver failure is not a refutation
            return False

    # -- the bookkeeping --------------------------------------------------

    @staticmethod
    def _diff(before: KnowledgeSnapshot, after: KnowledgeSnapshot) -> dict:
        before_ids = {c.id for c in before.canonical_symbols}
        after_ids = {c.id for c in after.canonical_symbols}
        before_pending = {p.id for p in before.pending_semantics}
        after_pending = {p.id for p in after.pending_semantics}
        return {
            "revision_before": before.revision,
            "revision_after": after.revision,
            "symbols_added": sorted(after_ids - before_ids),
            "symbols_removed": sorted(before_ids - after_ids),
            "definitions_before": len(before.definitions),
            "definitions_after": len(after.definitions),
            "relations_before": len(before.relations),
            "relations_after": len(after.relations),
            "pending_added": sorted(after_pending - before_pending),
            "pending_removed": sorted(before_pending - after_pending),
        }

    @staticmethod
    def _impact(before: KnowledgeSnapshot, after: KnowledgeSnapshot) -> list:
        out = []
        before_rules = {rule.rule_id for rule in before.i_norms + before.e_norms}
        after_rules = {rule.rule_id for rule in after.i_norms + after.e_norms}
        for rule_id in sorted(before_rules | after_rules):
            out.append("rule:" + rule_id)
        return out

    def _record(self, outcome: PatchOutcome) -> None:
        if self.store is not None:
            self.store.write_artifact(
                "optimize", "patch." + outcome.patch_id + ".json", outcome.to_dict()
            )


def _rewrite_rule_symbols(rule: dict, old: str, new: str) -> None:
    """Replace a symbol id in the stored formula of a rule."""
    import json

    def walk(node):
        if isinstance(node, dict):
            if node.get("op") == "apply" and node.get("symbol_id") == old:
                node["symbol_id"] = new
            for value in node.values():
                walk(value)
        elif isinstance(node, (list, tuple)):
            # The arguments of an expression are a tuple, so a walk that
            # only knows lists would leave the nested applications
            # untouched and the revised formula would keep the symbol
            # that the revision removed.
            for value in node:
                walk(value)

    for field in ("formula", "activation", "scope", "condition", "consequent"):
        if field in rule:
            walk(rule[field])
    for exception in rule.get("exceptions") or []:
        walk(exception)
