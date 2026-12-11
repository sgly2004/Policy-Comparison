"""The regression tests of the vocabulary of the diagnosis.

The model may only use the identifiers that exist and the operators the
knowledge base can hold.  The diagnosis is told which ones they are,
and a proposal that names a local symbol where a canonical symbol
belongs is translated deterministically and the translation is recorded.

The cases are the ones the review of the rejected proposals named: a
proposal that points at a symbol that does not exist, a proposal that
points at a rule that does not exist, and a proposal that uses an
operator the intermediate representation does not have.
"""

from __future__ import annotations

from policy_comparison.core.logic import ApplyExpr, ImpliesExpr, Rule, VarExpr
from policy_comparison.core.records import (
    CanonicalConcept,
    DiagnosticIssue,
    KnowledgeSnapshot,
    LocalToCanonical,
)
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
from policy_comparison.optimize.diagnose import (
    Diagnoser,
    _translate_ids,
    allowed_vocabulary,
)
from policy_comparison.optimize.patches import parse_expr

ENTITY = ValueType(kind=ExprTypeKind.ENTITY_TYPE)


def _var(name: str = "x") -> VarExpr:
    return VarExpr(name=name, type=ENTITY)


def _apply(symbol_id: str, *args) -> ApplyExpr:
    return ApplyExpr(symbol_id=symbol_id, args=tuple(args) or (_var(),), type=BOOL_TYPE)


def _concept(symbol_id: str, name: str) -> CanonicalConcept:
    return CanonicalConcept(
        id=symbol_id,
        name=name,
        kind=ConceptKind.PREDICATE,
        signature=Signature(params=(ParamSpec(name="x", type=ENTITY),), returns=BOOL_TYPE),
    )


def _rule(rule_id: str, *, side: Side) -> Rule:
    return Rule(
        rule_id=rule_id,
        kind=RuleKind.NORM,
        modality=Modality.OBLIGATION,
        side=side,
        item_ids=(rule_id.split("|")[0],),
        binders=(Binder(name="x", type=ENTITY, concept_id="K:approve"),),
        formula=ImpliesExpr(args=(_apply("K:p"), _apply("K:approve")), type=BOOL_TYPE),
        activation=_apply("K:p"),
        consequent=_apply("K:approve"),
    )


def _snapshot() -> KnowledgeSnapshot:
    return KnowledgeSnapshot(
        revision=0,
        canonical_symbols=(_concept("K:p", "采购项目"), _concept("K:approve", "审批")),
        local_to_canonical=(
            LocalToCanonical(local_id="i1|A|c0", canonical_id="K:approve", status="mapped"),
        ),
        i_norms=(_rule("i1|internal|r0", side=Side.INTERNAL),),
        e_norms=(_rule("i1|external|r0", side=Side.EXTERNAL),),
    )


def _issue() -> DiagnosticIssue:
    return DiagnosticIssue(
        id="issue:1",
        kind="cross_policy_counterexample",
        phase="compliance",
        snapshot_hash="",
        origin_query="cov:i1|external|r0",
        rule_ids=("i1|external|r0",),
        symbol_ids=("K:approve",),
    )


def test_the_diagnosis_is_told_what_exists():
    """The proposal is given the identifiers and the operators it may use."""
    vocabulary = allowed_vocabulary(_issue(), _snapshot())
    assert vocabulary["rule_ids"] == ["i1|internal|r0", "i1|external|r0"]
    assert "K:approve" in vocabulary["canonical_ids"]
    assert "i1|A|c0" in vocabulary["local_ids"]
    assert vocabulary["symbol_bindings"] == [
        {"local_id": "i1|A|c0", "canonical_id": "K:approve"}
    ]
    assert "relation" in vocabulary["operations"]
    assert "equivalent" in vocabulary["relation_kinds"]
    assert "implies" in vocabulary["expression_ops"]
    assert "iff" not in vocabulary["expression_ops"]
    assert "bool" in vocabulary["expression_types"]


def test_a_local_symbol_is_translated_into_the_canonical_one():
    """A proposal that names the local symbol is written in the vocabulary
    of the transaction, and the translation is recorded."""
    snapshot = _snapshot()
    operation = {
        "op": "relation",
        "lhs": "i1|A|c0",
        "rhs": "K:p",
    }
    translated, notes = _translate_ids(operation, snapshot)
    assert translated["lhs"] == "K:approve"
    assert notes == ["i1|A|c0 -> K:approve"]


def test_a_canonical_symbol_of_a_rebind_is_translated_into_the_local_one():
    """A rebind names the local symbol it moves and the canonical symbol it
    is bound to."""
    snapshot = _snapshot()
    operation = {
        "op": "rebind",
        "lhs": "K:approve",
        "rhs": "i1|A|c0",
    }
    translated, notes = _translate_ids(operation, snapshot)
    assert translated["lhs"] == "i1|A|c0"
    assert translated["rhs"] == "K:approve"
    assert len(notes) == 2


def test_an_identifier_that_does_not_exist_is_left_alone():
    """A name that is not in the knowledge base is not translated into one.

    The transaction refuses it with its reason; the diagnosis does not
    invent a symbol.
    """
    snapshot = _snapshot()
    operation = {"op": "relation", "lhs": "K:unknown", "rhs": "K:p"}
    translated, notes = _translate_ids(operation, snapshot)
    assert translated["lhs"] == "K:unknown"
    assert notes == []


def test_a_biconditional_is_read_as_the_two_implications_it_stands_for():
    """The intermediate representation has no biconditional node.

    A proposal that states one is read the way the formaliser reads
    it, so that the revision is applied and not refused because of a
    node that does not exist.
    """
    formula, error = parse_expr(
        {
            "op": "iff",
            "args": [
                {"op": "apply", "symbol_id": "K:approve", "args": [], "type": {"kind": "bool"}},
                {"op": "apply", "symbol_id": "K:p", "args": [], "type": {"kind": "bool"}},
            ],
            "type": {"kind": "bool"},
        }
    )
    assert not error, error
    assert formula is not None
    assert formula.op == "and"
    assert [arg.op for arg in formula.args] == ["implies", "implies"]


def test_the_diagnosis_records_the_translations_it_made():
    """The decision says which identifiers it rewrote."""
    snapshot = _snapshot()

    class _Client:
        def chat(self, messages, temperature=0.0, schema=None, subject=""):
            return {
                "parsed": {
                    "classification": "missing_relation",
                    "reason": "缺少一个关系",
                    "evidence_quotes": ["原文片段"],
                    "affected_rule_ids": ["i1|external|r0"],
                    "affected_symbol_ids": ["K:approve"],
                    "operations": [
                        {
                            "op": "relation",
                            "lhs": "i1|A|c0",
                            "rhs": "K:p",
                            "detail": {"kind": "equivalent"},
                            "reason": "同一件事",
                            "evidence_quotes": ["原文片段"],
                            "scope": "全部",
                        }
                    ],
                    "confidence": "medium",
                    "needs_user_confirmation": True,
                },
                "replayed": True,
                "identity": "stub",
                "usage": {},
            }

    decision = Diagnoser(_Client()).diagnose(
        _issue(),
        evidence_text="原文片段",
        snapshot=snapshot,
    )
    assert decision.operations
    assert decision.operations[0]["lhs"] == "K:approve"
    assert decision.translations == ["i1|A|c0 -> K:approve"]
