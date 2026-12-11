"""The execution gaps the business review of the 18 item preflight found.

Every test here encodes a failure that really happened in the run
v2-preflight-dev-20261211T205647-b3140713 and that the external review
read out of the real artefacts:

* the diagnosis never saw the rule the issue was about, because the
  rule list was truncated at twelve entries;
* the vocabulary of the proposals never named the independent version,
  so a rebind could not bind a symbol that exists but has no binding;
* one type error of an unrelated clause blocked every revision.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from policy_comparison.core.records import KnowledgeSnapshot, Rule
from policy_comparison.optimize.diagnose import (
    DiagnosticIssue,
    allowed_vocabulary,
    rules_payload,
)
from policy_comparison.optimize.patches import Patch, PatchValidator

RUN = "v2-preflight-dev-20261211T205647-b3140713"
ART = Path("artifacts/local/runs") / RUN / "artifacts"

# The clause of the independent formalisation whose B side was never
# bound: the three rebind refusals of the run named exactly its
# symbols.
ITEM = "92aab4efafaede8a:pro0002:entry0001:atom0000"
LOCAL = ITEM + "|B|c0"
CANONICAL = "K:" + ITEM + "|A|c0"
QUOTE = "集团公司及所属单位业务部门对本部门经营管理行为的合规性负责"


def _artifacts() -> dict:
    if not (ART / "snapshot/K0.json").exists():
        pytest.skip("the preflight run of the 18 items is not in this checkout")
    snapshot = json.loads((ART / "snapshot/K0.json").read_text(encoding="utf-8"))
    formal = json.loads(
        (ART / "formalize" / (ITEM + ".B.json")).read_text(encoding="utf-8")
    )
    return {"snapshot": snapshot, "bundle": formal.get("bundle") or {}}


def _snapshot() -> KnowledgeSnapshot:
    return KnowledgeSnapshot.model_validate(_artifacts()["snapshot"])


def _independent() -> list:
    """The independent version of the clause, as the diagnosis reads it."""
    bundle = _artifacts()["bundle"]
    out = []
    for rule in bundle.get("rules") or []:
        out.append(
            {
                "rule_id": rule.get("rule_id"),
                "item_ids": rule.get("item_ids") or [],
                "binders": rule.get("binders") or [],
            }
        )
    return out


def _independent_rules() -> list:
    """The same rules, as the objects they are."""
    bundle = _artifacts()["bundle"]
    return [Rule.model_validate(rule) for rule in bundle.get("rules") or []]


def _issue(snapshot: KnowledgeSnapshot) -> DiagnosticIssue:
    return DiagnosticIssue(
        id="issue:cov:" + ITEM + "|A|r0",
        kind="cross_policy_counterexample",
        phase="compliance",
        origin_query="cov:" + ITEM + "|A|r0",
        rule_ids=[],
        symbol_ids=[],
        detail="a model exists in which the activated target is not entailed",
        snapshot_hash=snapshot.hash(),
    )


def test_the_diagnosis_sees_the_rule_the_issue_is_about():
    """The rule of the issue comes first and is never truncated away."""
    snapshot = _snapshot()
    issue = _issue(snapshot)
    payload = rules_payload(issue, snapshot, independent=_independent())
    assert payload, "the diagnosis has no rule at all"
    assert payload[0]["rule_id"] == ITEM + "|A|r0"


def test_the_vocabulary_names_the_independent_version_and_its_unbound_symbols():
    """The independent rules and their unbound symbols may be named."""
    snapshot = _snapshot()
    issue = _issue(snapshot)
    vocabulary = allowed_vocabulary(issue, snapshot, independent=_independent())
    assert ITEM + "|B|r0" in vocabulary["rule_ids"]
    assert LOCAL in vocabulary["bindable_local_ids"]
    # the bound symbols keep their own place
    assert vocabulary["local_ids"]
    assert "bindable_local_ids" not in {}


def _rebind(local: str, canonical: str, base_hash: str) -> Patch:
    operation = {
        "op": "rebind",
        "lhs": local,
        "rhs": canonical,
        "reason": "the independent version speaks about the same object",
        "evidence_quotes": [QUOTE],
        "scope": ITEM,
        "source_item_ids": [ITEM],
        "detail": {"rule_ids": [ITEM + "|B|r0"]},
    }
    return Patch(
        patch_id="regression-rebind",
        base_hash=base_hash,
        reason="the independent symbol is not bound yet",
        operations=[operation],
    )


def test_a_rebind_can_bind_a_symbol_that_exists_but_has_no_binding():
    """The symbol is real: the transaction must not call it unknown."""
    snapshot = _snapshot()
    validator = PatchValidator(
        source_texts={ITEM: QUOTE},
        known_local_ids=[LOCAL],
        independent_rules=_independent_rules(),
    )
    outcome = validator.apply(snapshot, _rebind(LOCAL, CANONICAL, snapshot.hash()))
    assert "not bound" not in (outcome.reason or ""), outcome.reason


def test_a_rebind_of_a_symbol_that_does_not_exist_is_still_refused():
    """A symbol the domain does not contain stays refused."""
    snapshot = _snapshot()
    validator = PatchValidator(source_texts={ITEM: QUOTE}, known_local_ids=[])
    outcome = validator.apply(snapshot, _rebind(LOCAL, CANONICAL, snapshot.hash()))
    assert "not bound" in (outcome.reason or ""), outcome.reason


def test_a_type_error_of_another_clause_does_not_block_a_revision():
    """The type error of the expert fee clause is in the snapshot already.

    It may not be reported as an error of a revision that touches
    another clause.
    """
    snapshot = _snapshot()
    validator = PatchValidator(
        source_texts={ITEM: QUOTE},
        known_local_ids=[LOCAL],
        independent_rules=_independent_rules(),
    )
    outcome = validator.apply(snapshot, _rebind(LOCAL, CANONICAL, snapshot.hash()))
    assert "do not type check" not in (outcome.reason or ""), outcome.reason
    assert outcome.checks.get("type_error_is_preexisting") is True
    assert outcome.checks.get("preexisting_type_error")
