"""The independent formalisation is a first class revision target.

Every test here uses the real artefacts of the run
v2-preflight-dev-20261211T205647-b3140713: the knowledge snapshot K0,
the independent formalisation of the clause and the diagnosis that the
optimiser really produced for it.  The tests are skipped when the run
is not in this checkout.

The review of the run found that the optimiser could diagnose a real
formalisation error and could not execute the revision: the rule of the
independent formalisation was not in the knowledge base, so a revision
of it was refused with the reason that the rule does not exist.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from policy_comparison.core.logic import Rule
from policy_comparison.core.records import KnowledgeSnapshot, LocalBundle, Patch
from policy_comparison.core.rewrite import render_term
from policy_comparison.core.source import AtomicClause
from policy_comparison.core.types import Side
from policy_comparison.optimize.patches import PatchValidator
from policy_comparison.optimize.service import Optimizer
from policy_comparison.verify.equivalence import check_equivalence
from policy_comparison.verify.service import Verifier
from policy_comparison.verify.solver import Z3Solver

RUN = "v2-preflight-dev-20261211T205647-b3140713"
ART = Path("artifacts/local/runs") / RUN / "artifacts"

#: The clause whose independent version the run diagnosed as a
#: formalisation error: the second version reads "not reviewed" where
#: the first version reads "not reviewed or not approved".
ITEM = "92aab4efafaede8a:pro0001:entry0004:atom0001"


def _artifacts() -> dict:
    if not (ART / "snapshot/K0.json").exists():
        pytest.skip("the preflight run of the 18 items is not in this checkout")
    if not (ART / "formalize" / (ITEM + ".B.json")).exists():
        pytest.skip("the independent formalisation of the clause is not in this checkout")
    return {
        "snapshot": json.loads((ART / "snapshot/K0.json").read_text(encoding="utf-8")),
        "bundle": json.loads(
            (ART / "formalize" / (ITEM + ".B.json")).read_text(encoding="utf-8")
        ).get("bundle")
        or {},
        "diagnose": json.loads(
            (ART / ("optimize/diagnose.issue:eq:" + ITEM + ".json")).read_text(
                encoding="utf-8"
            )
        ),
        "alignment": json.loads(
            (ART / "alignment/alignment.json").read_text(encoding="utf-8")
        ),
        "bundles_a": json.loads(
            (ART / "formalize/bundles.A.json").read_text(encoding="utf-8")
        ),
        "bundles_b": json.loads(
            (ART / "formalize/bundles.B.json").read_text(encoding="utf-8")
        ),
    }


def _snapshot() -> KnowledgeSnapshot:
    return KnowledgeSnapshot.model_validate(_artifacts()["snapshot"])


def _independent_rules() -> list:
    """The independent version of the clause, as the objects it is."""
    bundle = _artifacts()["bundle"]
    return [Rule.model_validate(rule) for rule in bundle.get("rules") or []]


def _operations() -> list:
    """The proposal of the run, unchanged."""
    operations = []
    for operation in _artifacts()["diagnose"].get("operations") or []:
        entry = dict(operation)
        entry["source_item_ids"] = [ITEM]
        operations.append(entry)
    return operations


def _quote() -> str:
    """The evidence the diagnosis of the run cites."""
    for operation in _artifacts()["diagnose"].get("operations") or []:
        quotes = operation.get("evidence_quotes") or []
        if quotes:
            return str(quotes[0])
    return ""


def _patch(base_hash: str = "", patch_id: str = "regression-independent") -> Patch:
    return Patch(
        patch_id=patch_id,
        base_hash=base_hash,
        operations=tuple(_operations()),
        reason="the independent version does not read the clause faithfully",
    )


def _validator() -> PatchValidator:
    return PatchValidator(
        source_texts={ITEM: _quote()},
        independent_rules=_independent_rules(),
        alignment_mapping=_artifacts()["alignment"]["mapping"],
    )


def test_the_independent_rule_is_a_revision_target():
    """A rule of the second version is a real rule of the clause.

    The revision of the run was refused because the rule of the
    independent formalisation was nowhere in the knowledge base.  It
    exists, it is the rule the diagnosis is about, and it is revised.
    """
    snapshot = _snapshot()
    outcome = _validator().apply(snapshot, _patch(snapshot.hash()))
    assert outcome.status == "accepted", outcome.reason
    assert outcome.checks["smt2_changed"] is True


def test_the_revision_is_carried_by_the_working_knowledge_state():
    """The revision is in the knowledge state and it changes its hash."""
    snapshot = _snapshot()
    outcome = _validator().apply(snapshot, _patch(snapshot.hash()))
    assert outcome.status == "accepted", outcome.reason
    revised = outcome.snapshot
    assert revised.hash() != snapshot.hash()
    assert [rule.rule_id for rule in revised.independent_norms] == [
        ITEM + "|B|r1",
        ITEM + "|B|r2",
    ]
    assert outcome.diff["independent_rules_changed"] == [
        ITEM + "|B|r1",
        ITEM + "|B|r2",
    ]


def test_the_formalisation_of_the_run_is_not_touched():
    """The artefact keeps the original formalisation of the clause."""
    bundle = _artifacts()["bundle"]
    rules = {rule["rule_id"]: rule for rule in bundle.get("rules") or []}
    original = rules[ITEM + "|B|r1"]["formula"]
    snapshot = _snapshot()
    outcome = _validator().apply(snapshot, _patch(snapshot.hash()))
    assert outcome.status == "accepted", outcome.reason
    after = {rule["rule_id"]: rule for rule in _artifacts()["bundle"].get("rules") or []}
    assert after[ITEM + "|B|r1"]["formula"] == original
    # the revised rule is in the working state, not in the artefact
    revised = outcome.snapshot.independent_norms[0]
    assert render_term(revised.formula) != render_term(
        Rule.model_validate(rules[ITEM + "|B|r1"]).formula
    )


def test_the_equivalence_recheck_reads_the_revised_independent_rule():
    """A corrected reading of the second version changes the result.

    The first pass finds the two versions distinguishable.  The
    revision of the run makes the second version read the clause like
    the first one, and the comparison is decided again on the revised
    knowledge state.
    """
    artifacts = _artifacts()
    snapshot = _snapshot()
    outcome = _validator().apply(snapshot, _patch(snapshot.hash()))
    assert outcome.status == "accepted", outcome.reason
    bundles_a = [LocalBundle.model_validate(b) for b in artifacts["bundles_a"]]
    bundles_b = [LocalBundle.model_validate(b) for b in artifacts["bundles_b"]]
    mapping = artifacts["alignment"]["mapping"]
    argument_maps = artifacts["alignment"]["argument_mappings"]
    solver = Z3Solver(timeout_ms=10000)
    before = check_equivalence(
        snapshot,
        bundles_a,
        bundles_b,
        mapping=mapping,
        argument_maps=argument_maps,
        solver=solver,
        only_items=[ITEM],
    )
    after = check_equivalence(
        outcome.snapshot,
        bundles_a,
        bundles_b,
        mapping=mapping,
        argument_maps=argument_maps,
        solver=solver,
        only_items=[ITEM],
    )
    first = [result for result in before if result.query_id == "eq:" + ITEM][0]
    second = [result for result in after if result.query_id == "eq:" + ITEM][0]
    assert (first.status, first.disposition) == ("sat", "not_equivalent")
    assert (second.status, second.disposition) == ("unsat", "equivalent")
    assert first.formula_hash != second.formula_hash


def test_a_rule_that_exists_nowhere_is_still_refused():
    """A rule that is in neither the knowledge base nor the formalisation."""
    snapshot = _snapshot()
    operation = dict(_operations()[0])
    operation["lhs"] = ITEM + "|B|r9"
    patch = Patch(
        patch_id="regression-unknown-rule",
        base_hash=snapshot.hash(),
        operations=(operation,),
        reason="a rule that does not exist",
    )
    outcome = _validator().apply(snapshot, patch)
    assert outcome.status == "rejected"
    assert "does not exist" in (outcome.reason or ""), outcome.reason


def test_a_revision_that_changes_nothing_is_still_refused():
    """The same formula again changes nothing that the solver reads."""
    snapshot = _snapshot()
    outcome = _validator().apply(snapshot, _patch(snapshot.hash()))
    assert outcome.status == "accepted", outcome.reason
    revised = outcome.snapshot
    again = _validator().apply(
        revised, _patch(revised.hash(), patch_id="regression-no-change")
    )
    assert again.status == "rejected"
    assert "does not change the encoded formula" in (again.reason or ""), again.reason


class _StubClient:
    """A client that answers with the diagnosis of the run."""

    def __init__(self, answer: dict) -> None:
        self.answer = answer
        self.calls = 0

    def chat(self, messages, temperature=0.0, schema=None, subject=""):
        self.calls += 1
        return {"parsed": self.answer, "replayed": True, "identity": "stub", "usage": {}}


def _text() -> str:
    """The original text of the clause, when the corpus is in this checkout."""
    data = Path("data/第二轮-智网/解析与抽取结果")
    if data.exists():
        from policy_comparison.io.corpus import CorpusReader

        for clause in CorpusReader(data).load_clauses([ITEM.split(":")[0]]):
            if clause.item_id == ITEM:
                return clause.text
    return _quote()


def _clause() -> AtomicClause:
    return AtomicClause(
        item_id=ITEM,
        side=Side.EXTERNAL,
        doc_id=ITEM.split(":")[0],
        doc_version="",
        article_path=(),
        text=_text(),
    )


def test_the_optimiser_executes_the_revision_and_checks_it_again():
    """The production path: the diagnosis, the revision and the recheck.

    The optimiser is driven with the diagnosis of the run and with the
    real solver.  The revision of the independent version is executed,
    it is carried by the knowledge state, and the recheck of the
    equivalence reads the revised rule.
    """
    artifacts = _artifacts()
    snapshot = _snapshot()
    bundles_a = [LocalBundle.model_validate(b) for b in artifacts["bundles_a"]]
    bundles_b = [LocalBundle.model_validate(b) for b in artifacts["bundles_b"]]
    mapping = artifacts["alignment"]["mapping"]
    argument_maps = artifacts["alignment"]["argument_mappings"]
    verifier = Verifier(solver_timeout_ms=10000)
    verifier.set_role_a(bundles_a)
    verifier.set_alignment(mapping, argument_maps, snapshot)
    results = verifier.check_equivalence(
        snapshot, bundles_b, artifact_name="regression.F0.json"
    )
    first = [result for result in results if result.query_id == "eq:" + ITEM][0]
    assert (first.status, first.disposition) == ("sat", "not_equivalent")
    issues = verifier.collect_issues(results, [], phase="fidelity")
    issue = [entry for entry in issues if entry.origin_query == "eq:" + ITEM][0]
    optimizer = Optimizer(store=None)
    optimizer._client = _StubClient(artifacts["diagnose"])
    snapshot_after, decisions, _rounds = optimizer.run_round(
        snapshot,
        [issue],
        phase="fidelity",
        clauses=[_clause()],
        verifier=verifier,
        previous_results=results,
    )
    accepted = [decision for decision in decisions if decision.action == "patch_accepted"]
    assert accepted, [(d.action, d.reason) for d in decisions]
    # the revision is carried by the working knowledge state
    assert [rule.rule_id for rule in snapshot_after.independent_norms] == [
        ITEM + "|B|r1",
        ITEM + "|B|r2",
    ]
    # and the recheck of the optimiser read the revised rule
    rechecks = accepted[0].detail.get("results") or []
    second = [result for result in rechecks if result.query_id == "eq:" + ITEM][0]
    assert (second.status, second.disposition) == ("unsat", "equivalent")

