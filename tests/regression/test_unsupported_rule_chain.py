"""The chain of a rule that does not type check.

A rule that does not type check is admitted as unsupported: it is kept
in the knowledge base, it is part of the hash of the snapshot and it is
not a valid constraint of the solver.  The chain of the contract is
that such a rule can be found by the optimiser, that a revision of it
that passes the same type check brings it back into the valid set, that
the verification is computed again with it, and that the report says
that the domain was incomplete while it was missing.

The tests read the artefacts of the development preflight: the rule of
the expert fee clause carries the day/rational type error.  They skip
when the run is not in the checkout; they never invent a run.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from policy_comparison.core.records import DiagnosticIssue, KnowledgeSnapshot, Patch
from policy_comparison.core.validate import admit_rules, symbol_table
from policy_comparison.optimize.diagnose import allowed_vocabulary, rules_payload
from policy_comparison.optimize.patches import PatchValidator
from policy_comparison.reporting.report import build_report
from policy_comparison.verify.compliance import check_compliance
from policy_comparison.verify.encode import Encoder
from policy_comparison.verify.solver import Z3Solver

REPO = Path(__file__).resolve().parents[2]
#: The artefacts of the development preflight.
RUN = REPO / "artifacts/local/runs/v2-preflight-dev-20261211T205647-b3140713/artifacts"
#: The corpus of the documents of that run.
CORPUS = REPO / "data/第二轮-智网/解析与抽取结果/atoms-glm"

#: The rule of the expert fee clause that carries the day/rational error.
BROKEN = "5619421428082699:pro0004:entry0000:atom0000|A|r1"
ITEM = "5619421428082699:pro0004:entry0000:atom0000"
DOC = "5619421428082699"
#: The fee standard of the clause, the quote of the revision.
QUOTE = "院士3000-5000元/人·天，专家组长1500元/人·天，其他评审人员1000元/人·天"


def _admitted(snapshot: KnowledgeSnapshot) -> KnowledgeSnapshot:
    """The snapshot the canonicalisation stage builds now.

    The rule of the run was admitted before the type standard was one:
    the admission of today moves it into the unsupported rules.
    """
    table = symbol_table(snapshot.canonical_symbols)
    usable, refused = admit_rules(list(snapshot.i_norms) + list(snapshot.e_norms), table)
    refused_ids = {rule.rule_id for rule, _ in refused}
    return snapshot.model_copy(
        update={
            "i_norms": tuple(r for r in snapshot.i_norms if r.rule_id not in refused_ids),
            "e_norms": tuple(r for r in snapshot.e_norms if r.rule_id not in refused_ids),
            "unsupported_norms": tuple(rule for rule, _ in refused),
        }
    )


def _as_duration(node):
    """The number of days read as a duration and not as a rational."""
    if isinstance(node, dict):
        node = dict(node)
        if node.get("op") == "apply" and str(node.get("symbol_id", "")).endswith("|c5"):
            node["type"] = {"kind": "duration", "unit": "day"}
        if node.get("op") == "literal" and str(node.get("unit") or "") == "day":
            node["type"] = {"kind": "duration", "unit": "day"}
        node["args"] = [_as_duration(arg) for arg in node.get("args") or []]
    return node


def _operation(rule, formula) -> dict:
    """The revision of a rule, with the evidence of the frozen text."""
    return {
        "op": "revise_norm",
        "lhs": rule.rule_id,
        "detail": {"formula": formula, "modality": rule.modality.value},
        "reason": "the number of days of the session is a duration and not a rational",
        "evidence_quotes": [QUOTE],
        "source_item_ids": [ITEM],
        "scope": ITEM,
    }


@pytest.fixture(scope="module")
def real_run() -> dict:
    """The artefacts of the development preflight."""
    if not (RUN / "snapshot/K0.json").exists():
        pytest.skip("the development preflight run is not in this checkout")
    if not (RUN / "formalize/bundles.A.json").exists():
        pytest.skip("the formalisation of the run is not in this checkout")
    atoms = CORPUS / DOC / "atoms.json"
    if not atoms.exists():
        pytest.skip("the corpus of the run is not in this checkout")
    k0 = KnowledgeSnapshot.model_validate(
        json.loads((RUN / "snapshot/K0.json").read_text(encoding="utf-8"))
    )
    bundles = json.loads((RUN / "formalize/bundles.A.json").read_text(encoding="utf-8"))
    rows = json.loads(atoms.read_text(encoding="utf-8"))["rows"]
    texts = {row["id"]: row["source_text"] for row in rows}
    if ITEM not in texts:
        pytest.skip("the item of the rule is not in the corpus of the run")
    admitted = _admitted(k0)
    return {
        "k0": k0,
        "admitted": admitted,
        "rule": [r for r in admitted.unsupported_norms if r.rule_id == BROKEN][0],
        "text": texts[ITEM],
        "external": {
            bundle["item_id"]: bundle["status"]
            for bundle in bundles
            if bundle["side"] == "external"
        },
    }


# ------------------------------------------------------------------ the chain


def test_the_rule_that_does_not_type_check_is_not_a_constraint_of_the_solver(real_run):
    """The first link: the rule is kept, and it is not a valid constraint."""
    admitted = real_run["admitted"]
    usable = [rule.rule_id for rule in list(admitted.i_norms) + list(admitted.e_norms)]
    unsupported = [rule.rule_id for rule in admitted.unsupported_norms]
    assert BROKEN not in usable
    assert BROKEN in unsupported
    # the gap stays visible: the reason is kept with the rule
    reason = [rule.unresolved[-1] for rule in admitted.unsupported_norms if rule.rule_id == BROKEN][0]
    assert "day as a rational" in reason
    # the snapshot hash covers the rule that was kept
    assert admitted.hash() != real_run["k0"].hash()
    # the solver does not read it as a usable rule
    encoder = Encoder(
        admitted,
        rules=list(admitted.i_norms) + list(admitted.e_norms),
        name="regression-unsupported",
    )
    domain = encoder.domain_constraints(list(admitted.i_norms), side="internal")
    assert not any(BROKEN in label for label, _ in domain.constraints)


def test_the_diagnosis_can_name_the_unsupported_rule(real_run):
    """The second link: the vocabulary of the diagnosis carries the rule."""
    admitted = real_run["admitted"]
    issue = DiagnosticIssue(
        id="issue:eq:" + ITEM,
        kind="formalization",
        phase="fidelity",
        snapshot_hash=admitted.hash(),
        origin_query="eq:" + ITEM,
        rule_ids=(BROKEN,),
    )
    vocabulary = allowed_vocabulary(issue, admitted)
    assert BROKEN in vocabulary["rule_ids"]
    # the diagnosis sees the formula of the rule it may revise
    payload = rules_payload(issue, admitted)
    entry = [item for item in payload if item["rule_id"] == BROKEN]
    assert entry
    # and it sees why the rule does not type check
    assert any("day as a rational" in reason for reason in entry[0]["unresolved"])


def test_a_revision_that_type_checks_brings_the_rule_back(real_run):
    """The third link: the rule re-enters the valid set."""
    admitted = real_run["admitted"]
    rule = real_run["rule"]
    formula = _as_duration(rule.formula.model_dump(mode="json"))
    patch = Patch(
        patch_id="patch:issue:eq:" + ITEM,
        base_hash=admitted.hash(),
        operations=(_operation(rule, formula),),
        reason="the number of days of the session is a duration and not a rational",
        issue_ids=("issue:eq:" + ITEM,),
    )
    validator = PatchValidator(source_texts={ITEM: real_run["text"]})
    outcome = validator.apply(admitted, patch)
    assert outcome.status == "accepted", outcome.reason
    trial = outcome.snapshot
    usable = [r.rule_id for r in list(trial.i_norms) + list(trial.e_norms)]
    assert BROKEN in usable
    assert BROKEN not in [r.rule_id for r in trial.unsupported_norms]
    # the reason of the rule is not a gap of the knowledge base any more
    assert not any("day as a rational" in entry for entry in trial.unresolved)
    # the solver reads something different now
    assert outcome.checks["smt2_changed"]
    assert BROKEN in outcome.diff["rules_changed"]


def test_a_revision_that_does_not_type_check_leaves_the_rule_unsupported(real_run):
    """The negative of the third link: the rule stays where it was."""
    admitted = real_run["admitted"]
    rule = real_run["rule"]
    formula = rule.formula.model_dump(mode="json")
    patch = Patch(
        patch_id="patch:issue:eq:" + ITEM + ":broken",
        base_hash=admitted.hash(),
        operations=(_operation(rule, formula),),
        reason="the revision of the run, unchanged",
        issue_ids=("issue:eq:" + ITEM,),
    )
    validator = PatchValidator(source_texts={ITEM: real_run["text"]})
    outcome = validator.apply(admitted, patch)
    assert outcome.status == "rejected", outcome.reason
    assert "do not type check" in outcome.reason
    assert outcome.snapshot is None


def test_the_verification_is_computed_again_with_the_promoted_rule(real_run):
    """The fourth link: the domain of the solver holds the rule again."""
    admitted = real_run["admitted"]
    rule = real_run["rule"]
    formula = _as_duration(rule.formula.model_dump(mode="json"))
    patch = Patch(
        patch_id="patch:issue:eq:" + ITEM,
        base_hash=admitted.hash(),
        operations=(_operation(rule, formula),),
        reason="the number of days of the session is a duration and not a rational",
    )
    validator = PatchValidator(source_texts={ITEM: real_run["text"]})
    trial = validator.apply(admitted, patch).snapshot
    assert trial is not None
    encoder = Encoder(
        trial,
        rules=list(trial.i_norms) + list(trial.e_norms),
        name="regression-promoted",
    )
    domain = encoder.domain_constraints(list(trial.i_norms), side="internal")
    assert any(BROKEN in label for label, _ in domain.constraints)
    # the verification runs on the revised knowledge base
    results = check_compliance(
        trial,
        solver=Z3Solver(timeout_ms=20000),
        items=real_run["external"],
    )
    assert results
    assert all(result.snapshot_hash == trial.hash() for result in results)


def test_the_report_marks_the_incomplete_domain(real_run):
    """The fourth link: the report says that the domain was incomplete."""
    admitted = real_run["admitted"]
    results = check_compliance(
        admitted,
        solver=Z3Solver(timeout_ms=20000),
        items=real_run["external"],
    )
    report = build_report(
        config=None,
        store=None,
        domain=None,
        clauses=[],
        bundles_a=[],
        bundles_b=[],
        k0=admitted,
        kf=None,
        kfinal=None,
        equivalence=results,
        compliance=results,
        issues=[],
        patches=[],
        rounds=[],
    )
    gap = report["incompleteness"]
    assert not gap["complete"]
    assert BROKEN in gap["unsupported_norms"]["K0"]
    assert "incomplete" in gap["marker"]
    assert "artefact of the omission" in gap["marker"]
    # the findings of that domain say so as well
    marked = [entry for entry in report["review_packet"] if entry.get("domain_incomplete")]
    assert marked
    assert all(entry["domain_incomplete_reason"] for entry in marked)
