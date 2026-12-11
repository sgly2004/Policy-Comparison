"""The regression tests of the inputs of the optimiser.

The external review named six defects of the optimiser.  These tests
cover the five that are about what the optimiser reads and decides:

* the evidence of an issue is the original text of the clause it is
  about, and not the result of a search for an identifier;
* the diagnosis receives the rule it is about and the two versions of it;
* the prompt states the structure of an operation that the transaction
  really applies;
* a business counterexample without evidence is an undecided candidate and
  not a confirmed difference;
* a difference that cites no verified evidence is an undecided candidate;
* a missing binding is investigated and not deferred.

The model is replaced by a stub: the subject of these tests is what the
optimiser reads and decides, and not the model itself.
"""

from __future__ import annotations

import json

from policy_comparison.core.logic import ApplyExpr, ImpliesExpr, Rule, VarExpr
from policy_comparison.core.records import (
    CanonicalConcept,
    DiagnosticIssue,
    KnowledgeSnapshot,
    LocalToCanonical,
)
from policy_comparison.core.source import AtomicClause
from policy_comparison.core.types import (
    BOOL_TYPE,
    Binder,
    ConceptKind,
    ExprTypeKind,
    Modality,
    ParamSpec,
    RuleKind,
    Side,
    Signature,
    ValueType,
)
from policy_comparison.optimize.diagnose import DIAGNOSE_SYSTEM, Diagnoser
from policy_comparison.optimize.evidence import EvidenceProvider
from policy_comparison.optimize.patches import operation_schema_text
from policy_comparison.optimize.service import Optimizer
from policy_comparison.verify.service import Verifier

ENTITY = ValueType(kind=ExprTypeKind.ENTITY_TYPE)

TEXT = "采购金额在100万元以上的项目，应当报总经理审批，也可以公开招标。"


def _var(name: str = "x") -> VarExpr:
    return VarExpr(name=name, type=ENTITY)


def _apply(symbol_id: str, *args) -> ApplyExpr:
    if not args:
        args = (_var(),)
    return ApplyExpr(symbol_id=symbol_id, args=tuple(args), type=BOOL_TYPE)


def _concept(symbol_id: str, name: str) -> CanonicalConcept:
    return CanonicalConcept(
        id=symbol_id,
        name=name,
        kind=ConceptKind.PREDICATE,
        signature=Signature(
            params=(ParamSpec(name="x", type=ENTITY),),
            returns=BOOL_TYPE,
        ),
    )


def _rule(rule_id: str, *, side: Side, consequent: str = "K:approve") -> Rule:
    return Rule(
        rule_id=rule_id,
        kind=RuleKind.NORM,
        modality=Modality.OBLIGATION,
        side=side,
        item_ids=("i1",),
        binders=(Binder(name="x", type=ENTITY),),
        formula=ImpliesExpr(args=(_apply("K:p"), _apply(consequent)), type=BOOL_TYPE),
    )


def _snapshot(*, clauses=()) -> KnowledgeSnapshot:
    return KnowledgeSnapshot(
        revision=0,
        canonical_symbols=(
            _concept("K:p", "采购项目"),
            _concept("K:approve", "审批"),
            _concept("K:tender", "公开招标"),
        ),
        local_to_canonical=(
            LocalToCanonical(local_id="i1|A|c0", canonical_id="K:approve", status="merged"),
        ),
        i_norms=(_rule("i1|internal|r0", side=Side.INTERNAL),),
        e_norms=(
            _rule("i1|external|r0", side=Side.EXTERNAL),
            _rule("i1|external|r1", side=Side.EXTERNAL, consequent="K:tender"),
        ),
    )


def _clause(item_id: str = "i1") -> AtomicClause:
    return AtomicClause(
        item_id=item_id,
        side=Side.EXTERNAL,
        doc_id="d1",
        doc_version="v1",
        article_path=("第二章 采购方式", "第十条"),
        text=TEXT,
        brief_summary="采购金额",
        mandatory_obligations=("应当报总经理审批",),
        content_hash="h" * 64,
        doc_title="测试管理办法",
    )


def _issue(**kwargs) -> DiagnosticIssue:
    base = dict(
        id="issue:cov:i1|external|r0",
        kind="cross_policy_counterexample",
        phase="compliance",
        snapshot_hash="h" * 64,
        origin_query="cov:i1|external|r0",
        rule_ids=("i1|external|r0",),
        symbol_ids=("K:approve",),
        detail="the requirement is not entailed",
        status="open",
    )
    base.update(kwargs)
    return DiagnosticIssue(**base)


class _StubClient:
    """A client that answers with a fixed diagnosis and records the input."""

    def __init__(self, answer: dict) -> None:
        self.answer = answer
        self.calls = 0
        self.messages: list = []

    def chat(self, messages, temperature=0.0, schema=None, subject=""):
        self.calls += 1
        self.messages.append(messages)
        return {
            "parsed": self.answer,
            "replayed": True,
            "identity": "stub",
            "usage": {},
        }


def _optimizer(answer: dict) -> Optimizer:
    optimizer = Optimizer(store=None)
    optimizer._client = _StubClient(answer)
    return optimizer


# -- the evidence --------------------------------------------------------


def test_the_evidence_of_an_issue_carries_the_original_text_of_its_clause():
    """The evidence of an issue is the text of the clause it is about.

    An identifier is not a text: the original text of the disputed clause
    is read from the frozen domain, and not searched for.
    """
    issue = _issue()
    bundle = EvidenceProvider([_clause()], snapshot=_snapshot()).gather(issue)
    texts = [item.snippet for item in bundle.items]
    assert any(TEXT in text for text in texts), texts
    kinds = {item.kind for item in bundle.items}
    assert "original_text" in kinds


def test_the_evidence_carries_the_source_clause_even_without_a_search_hit():
    """The clause of the rule is the evidence, search or not."""
    issue = _issue(rule_ids=("i1|external|r0",))
    bundle = EvidenceProvider([_clause()], snapshot=_snapshot()).gather(issue)
    assert any(item.source_item_id == "i1" for item in bundle.items)


# -- the input of the diagnosis -------------------------------------------


def test_the_diagnosis_receives_the_rule_it_is_about():
    """The model has to see what the rule says, and not only its id."""
    client = _StubClient({"classification": "unresolved", "reason": "no"})
    diagnoser = Diagnoser(client)
    diagnoser.diagnose(
        _issue(),
        evidence_text="原文",
        snapshot=_snapshot(),
    )
    payload = json.loads(client.messages[0][1]["content"].split("：\n", 1)[1])
    assert payload["rules"], payload
    assert payload["rules"][0]["rule_id"] == "i1|external|r0"
    assert "K:approve" in payload["rules"][0]["formula"]


def test_the_diagnosis_receives_the_two_versions_of_the_clause():
    """The diagnosis compares two readings: both of them have to be there."""
    client = _StubClient({"classification": "unresolved", "reason": "no"})
    diagnoser = Diagnoser(client)
    diagnoser.diagnose(
        _issue(),
        evidence_text="原文",
        snapshot=_snapshot(),
        formalisations={"current": [{"rule_id": "i1|external|r0"}], "independent": []},
    )
    payload = json.loads(client.messages[0][1]["content"].split("：\n", 1)[1])
    assert payload["formalisations"]["current"]


def test_the_prompt_states_the_structure_the_patch_applies():
    """One definition of the operation, read by the prompt and by the gate."""
    schema = operation_schema_text()
    assert schema in DIAGNOSE_SYSTEM
    assert "detail" in schema
    assert "revise_norm" in schema
    # the prompt asks for a structure and not for a sentence
    assert '"detail": {}' in DIAGNOSE_SYSTEM


# -- the decisions -------------------------------------------------------


def test_a_business_counterexample_without_evidence_stays_undecided():
    """A counterexample without evidence is not a confirmed difference."""
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _snapshot()
    results = verifier.check_compliance(snapshot)
    issues = verifier.collect_issues([], results, phase="compliance")
    assert issues
    optimizer = _optimizer(
        {
            "classification": "real_difference",
            "reason": "内外规确实存在差异",
            "evidence_quotes": ["应当报总经理审批"],
            "operations": [],
        }
    )
    _after, decisions, _rounds = optimizer.run_round(
        snapshot,
        issues,
        phase="compliance",
        clauses=[],
        verifier=verifier,
        previous_results=results,
    )
    assert decisions
    assert all(decision.classification != "real_difference" for decision in decisions)
    assert all(decision.status == "unresolved" for decision in decisions)


def test_a_difference_without_verified_evidence_stays_undecided():
    """A difference that cites no quote of the source text is undecided."""
    verifier = Verifier(solver_timeout_ms=10000)
    snapshot = _snapshot()
    results = verifier.check_compliance(snapshot)
    issues = verifier.collect_issues([], results, phase="compliance")
    assert issues
    optimizer = _optimizer(
        {
            "classification": "real_difference",
            "reason": "内外规确实存在差异",
            "evidence_quotes": ["这句话不在原文里"],
            "operations": [],
        }
    )
    _after, decisions, _rounds = optimizer.run_round(
        snapshot,
        issues,
        phase="compliance",
        clauses=[_clause()],
        verifier=verifier,
        previous_results=results,
    )
    assert decisions
    assert all(decision.classification == "insufficient_evidence" for decision in decisions)
    assert all(decision.status == "unresolved" for decision in decisions)


def test_a_missing_binding_is_investigated_and_not_deferred():
    """A missing binding is a question about the modelling."""
    issue = _issue(kind="formalization_disagreement")
    dispositions = {"cov:i1|external|r0": "not_aligned"}
    assert Optimizer._deferrable(issue, dispositions) is False
