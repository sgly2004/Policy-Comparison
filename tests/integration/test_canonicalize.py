"""The integration tests of M2: the safe reconciliation.

The first half is the safe reconciliation of the candidate relations.
The second half is the V2.1 repair contract (issue #10, C-R2 and C-R3):

* a relation between two symbols that both carry an explicit definition
  is decided with the real Z3 backend, and an unproven relation never
  becomes a merge;
* a composite definition is not dropped;
* the alignment view of the second formalisation uses the same candidate
  retrieval and the same judgement as the first snapshot, so a same name
  with a different meaning is not bound automatically.
"""

from __future__ import annotations

import json

from policy_comparison.canonicalize.candidates import CandidateGenerator, kind_compatible
from policy_comparison.canonicalize.judge import Judgement, RelationJudge
from policy_comparison.canonicalize.reconcile import Reconciler
from policy_comparison.canonicalize.service import Alignment, Canonicalizer
from policy_comparison.core.logic import (
    AndExpr,
    ApplyExpr,
    CmpExpr,
    ImpliesExpr,
    LiteralExpr,
    Rule,
    VarExpr,
)
from policy_comparison.core.records import LocalBundle, LocalConcept
from policy_comparison.core.types import (
    Binder,
    ConceptKind,
    ExprTypeKind,
    Modality,
    ParamSpec,
    RelationKind,
    RuleKind,
    Side,
    Signature,
    SourceRef,
    SourceSpan,
    ValueType,
)


def _concept(local_id, name, definition="", kind=ConceptKind.PREDICATE, arity=1, scope=""):
    return LocalConcept(
        local_id=local_id,
        item_id=local_id.split("|")[0],
        role="A",
        name=name,
        kind=kind,
        definition=definition,
        signature=Signature(
            params=tuple(
                ParamSpec(name="x" + str(i), type=ValueType(kind=ExprTypeKind.ENTITY_TYPE))
                for i in range(arity)
            ),
            returns=ValueType(kind=ExprTypeKind.BOOL),
        ),
        scope=scope,
        source_refs=(
            SourceRef(
                doc_id="d",
                item_id="i",
                quote="原文片段",
                span=SourceSpan(start=0, end=4),
            ),
        ),
    )


def _judgement(a, b, relation="equivalent", **kwargs):
    payload = {
        "a": a,
        "b": b,
        "relation": relation,
        "direction": "symmetric",
        "guard": "",
        "argument_mapping": {},
        "canonical_name": "",
        "canonical_definition": "",
        "evidence_quote": "原文片段",
        "reason": "同义",
        "confidence": "high",
        "evidence_verified": True,
        "cluster": "c",
    }
    payload.update(kwargs)
    return Judgement(**payload)


# --------------------------------------------------------------------- the stubs


class StubJudge:
    """A deterministic judge.

    It speaks the protocol of the real LLM client: the answer is a JSON
    object with the judged pairs.  The relation of every pair comes from
    a table, so the test decides what the model says.
    """

    def __init__(self, relations=None) -> None:
        self.relations = dict(relations or {})
        self.requests: list = []

    def chat(self, messages, temperature=0.0, schema="", subject=""):
        self.requests.append(messages)
        content = messages[1]["content"]
        payload = json.loads(content.split("\n", 1)[1])
        concepts = payload["concepts"]
        pairs = []
        for i in range(len(concepts)):
            for j in range(i + 1, len(concepts)):
                a = concepts[i]["local_id"]
                b = concepts[j]["local_id"]
                relation = (
                    self.relations.get((a, b))
                    or self.relations.get((b, a))
                    or "unknown"
                )
                pairs.append(
                    {
                        "a": a,
                        "b": b,
                        "relation": relation,
                        "direction": "symmetric" if relation == "equivalent" else "na",
                        "guard": "",
                        "argument_mapping": {},
                        "canonical_name": "",
                        "canonical_definition": "",
                        "evidence_quote": "原文片段",
                        "reason": "stub judgement",
                        "confidence": "high",
                    }
                )
        return {"parsed": {"pairs": pairs, "no_match": []}, "replayed": False}


class FakeSemantic:
    """A deterministic stand-in for the real semantic service."""

    def __init__(self, synonyms=None, available=True) -> None:
        self.synonyms = dict(synonyms or {})
        self._available = available
        self.calls: list = []

    def available(self) -> bool:
        return self._available

    def retrieve(self, queries, documents, *, instruction="") -> dict:
        self.calls.append({"queries": list(queries)})
        hits: dict = {}
        for query in queries:
            rows: list = []
            for doc_id, text in documents:
                if text == query:
                    score = 0.99
                elif self.synonyms.get(query) == text or self.synonyms.get(text) == query:
                    score = 0.90
                else:
                    score = 0.0
                if score <= 0.0:
                    continue
                rows.append({"doc_id": doc_id, "score": score, "rank": len(rows) + 1})
            rows.sort(key=lambda row: (-row["score"], row["doc_id"]))
            hits[query] = rows
        return {"hits": hits, "elapsed_ms": 1.0, "model": "fake"}


# --------------------------------------------------------------------- the builders


def _var(name="x"):
    return VarExpr(type=ValueType(kind=ExprTypeKind.ENTITY_TYPE), name=name)


def _bool():
    return ValueType(kind=ExprTypeKind.BOOL)


def _apply(symbol_id, *args, type=None):
    # The type of an application is the return type of the concept it
    # applies: an attribute that is compared with an amount is a
    # rational and not a truth value.
    return ApplyExpr(type=type or _bool(), symbol_id=symbol_id, args=tuple(args))


def _rational_fen():
    return ValueType(kind=ExprTypeKind.RATIONAL, unit="fen")


def _money(value):
    return LiteralExpr(
        type=ValueType(kind=ExprTypeKind.RATIONAL, unit="fen"), value=value, unit="fen"
    )


def _duration(value):
    return LiteralExpr(
        type=ValueType(kind=ExprTypeKind.DURATION, unit="day"), value=value, unit="day"
    )


def _gt(left, right):
    return CmpExpr(type=_bool(), op="gt", args=(left, right))


def _and(*args):
    return AndExpr(type=_bool(), args=tuple(args))


def _implies(left, right):
    return ImpliesExpr(type=_bool(), args=(left, right))


def _concept_with_returns(local_id, name, definition, returns, kind=ConceptKind.PREDICATE):
    concept = _concept(local_id, name, definition, kind=kind)
    return concept.model_copy(
        update={
            "signature": Signature(
                params=(
                    ParamSpec(name="x", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),
                ),
                returns=returns,
            )
        }
    )


def _definition_rule(rule_id, defined_symbol, formula, *, direction="equivalent"):
    return Rule(
        rule_id=rule_id,
        kind=RuleKind.DEFINITION,
        modality=Modality.CONSTITUTIVE,
        side=Side.INTERNAL,
        item_ids=("i1",),
        # the rule declares the variable it uses: a rule that uses a
        # variable it does not declare does not type check
        binders=(
            Binder(name="x", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),
        ),
        formula=formula,
        source_refs=(
            SourceRef(
                doc_id="d",
                item_id="i1",
                quote="原文片段",
                span=SourceSpan(start=0, end=4),
            ),
        ),
        defined_symbol=defined_symbol,
        definition_direction=direction,
    )


def _bundle(item_id, role, concepts, rules=()):
    return LocalBundle(
        item_id=item_id,
        side=Side.INTERNAL,
        role=role,
        status="complete",
        concepts=tuple(concepts),
        rules=tuple(rules),
    )


def _canonicalizer(judge_client, *, generator=None, reconciler=None):
    generator = generator or CandidateGenerator(top_k=8, semantic_client=None)
    judge = RelationJudge(judge_client, cluster_size=16)
    reconciler = reconciler or Reconciler()
    return Canonicalizer(generator=generator, judge=judge, reconciler=reconciler)


# --------------------------------------------------------------------- the safe merge


def test_an_unconditional_equivalence_is_merged():
    concepts = {
        "i1|A|c0": _concept("i1|A|c0", "审批"),
        "i2|A|c0": _concept("i2|A|c0", "批准"),
    }
    result = Reconciler().reconcile([_judgement("i1|A|c0", "i2|A|c0")], concepts)
    merged = [m for m in result.local_to_canonical if m.status == "merged"]
    assert len(merged) == 2
    assert merged[0].canonical_id == merged[1].canonical_id


def test_a_same_name_with_a_different_definition_is_not_merged():
    concepts = {
        "i1|A|c0": _concept("i1|A|c0", "审批", "向上级请示审批"),
        "i2|A|c0": _concept("i2|A|c0", "审批", "投标人审批资格"),
    }
    result = Reconciler().reconcile(
        [_judgement("i1|A|c0", "i2|A|c0", relation="related")], concepts
    )
    assert not [m for m in result.local_to_canonical if m.status == "merged"]
    assert result.pending


def test_a_conditional_equivalence_stays_pending():
    concepts = {
        "i1|A|c0": _concept("i1|A|c0", "审批"),
        "i2|A|c0": _concept("i2|A|c0", "批准"),
    }
    result = Reconciler().reconcile(
        [_judgement("i1|A|c0", "i2|A|c0", guard="仅在工程类项目时")], concepts
    )
    assert not [m for m in result.local_to_canonical if m.status == "merged"]
    assert any("guard" in r.get("reason", "") for r in result.rejected)


def test_an_unverified_evidence_is_not_merged():
    concepts = {
        "i1|A|c0": _concept("i1|A|c0", "审批"),
        "i2|A|c0": _concept("i2|A|c0", "批准"),
    }
    result = Reconciler().reconcile(
        [_judgement("i1|A|c0", "i2|A|c0", evidence_verified=False)], concepts
    )
    assert not [m for m in result.local_to_canonical if m.status == "merged"]


def test_the_cluster_conflict_is_refused():
    concepts = {
        "i1|A|c0": _concept("i1|A|c0", "A"),
        "i2|A|c0": _concept("i2|A|c0", "B"),
        "i3|A|c0": _concept("i3|A|c0", "C"),
    }
    judgements = [
        _judgement("i1|A|c0", "i2|A|c0"),
        _judgement("i2|A|c0", "i3|A|c0"),
        _judgement("i1|A|c0", "i3|A|c0", relation="disjoint"),
    ]
    result = Reconciler().reconcile(judgements, concepts)
    assert any("disjoint" in r.get("reason", "") for r in result.rejected)


def test_an_unknown_symbol_is_never_merged():
    concepts = {
        "i1|A|c0": _concept("i1|A|c0", "审批"),
        "i2|A|c0": _concept("i2|A|c0", "审议"),
    }
    result = Reconciler().reconcile(
        [_judgement("i1|A|c0", "i2|A|c0", relation="unknown")], concepts
    )
    assert not [m for m in result.local_to_canonical if m.status == "merged"]


def test_the_kinds_are_filtered():
    # The dangerous case is the same name with a different kind: the pair
    # is always a candidate (V2-C03), and the kind filter has to drop it.
    concepts = {
        "i1|A|c0": _concept("i1|A|c0", "审批", kind=ConceptKind.ACTION),
        "i2|A|c0": _concept("i2|A|c0", "审批", kind=ConceptKind.ATTRIBUTE),
    }
    generator = CandidateGenerator(top_k=8, semantic_client=None)
    result = generator.build(list(concepts.values()))
    assert result.stats["kind_incompatible_pairs"] >= 1
    assert not kind_compatible("action", "attribute")
    # the cross kind pair is never a merge candidate
    for entries in result.candidates.values():
        for entry in entries:
            assert entry.kind_compatible
    pairs = {
        (c.local_id, c.target_local_id)
        for entries in result.candidates.values()
        for c in entries
    }
    assert ("i1|A|c0", "i2|A|c0") not in pairs
    assert ("i2|A|c0", "i1|A|c0") not in pairs


# --------------------------------------------------------------------- C-R2


def _major_and_important():
    """The two definitions of the acceptance check of issue #10."""
    concepts = [
        _concept("i1|A|c0", "重大项目", "采购金额在一百万元以上的货物和服务项目"),
        _concept("i1|A|c1", "重要项目", "采购金额在二百万元以上的货物和服务项目"),
        _concept("i1|A|c2", "采购项目", "以货物和服务为标的的采购项目"),
        _concept_with_returns(
            "i1|A|c3",
            "采购金额",
            "项目的采购金额",
            ValueType(kind=ExprTypeKind.RATIONAL, unit="fen"),
            kind=ConceptKind.ATTRIBUTE,
        ),
    ]

    def condition(threshold):
        return _and(
            _apply("i1|A|c2", _var()),
            _gt(_apply("i1|A|c3", _var(), type=_rational_fen()), _money(threshold)),
        )

    rules = [
        _definition_rule(
            "i1|A|r0", "i1|A|c0", _implies(_apply("i1|A|c0", _var()), condition(1000000))
        ),
        _definition_rule(
            "i1|A|r1", "i1|A|c1", _implies(_apply("i1|A|c1", _var()), condition(2000000))
        ),
    ]
    return _bundle("i1", "A", concepts, rules)


def test_the_solver_proves_a_one_way_inclusion_and_refuses_the_merge():
    # The model says the two symbols are the same; the solver says that
    # the important project implies the major one, but not the other way
    # round.  The merge is refused and the relation stays a fact.
    judge = StubJudge({("i1|A|c0", "i1|A|c1"): "equivalent"})
    canonicalizer = _canonicalizer(judge)
    snapshot = canonicalizer.build([_major_and_important()])
    assert not [m for m in snapshot.local_to_canonical if m.status == "merged"]
    verdicts = snapshot.provenance["verdicts"]
    computed = [
        v for v in verdicts if v["lhs"] == "i1|A|c0" and v["rhs"] == "i1|A|c1"
    ]
    assert len(computed) == 1
    verdict = computed[0]
    assert verdict["kind"] == "implies"
    assert verdict["direction"] == "rhs_to_lhs"
    assert verdict["proven"] is True
    queries = {q["name"]: q["status"] for q in verdict["queries"]}
    assert queries["lhs_to_rhs"] == "sat"
    assert queries["rhs_to_lhs"] == "unsat"
    assert queries["disjoint"] == "sat"
    # the proven relation is a fact of the background, with canonical ids
    validated = [r for r in snapshot.relations if r.status == "validated"]
    assert len(validated) == 1
    relation = validated[0]
    assert relation.kind is RelationKind.IMPLIES
    assert relation.status == "validated"
    assert relation.lhs == snapshot.mapping_for("i1|A|c1").canonical_id
    assert relation.rhs == snapshot.mapping_for("i1|A|c0").canonical_id
    # and the hypothesis stays pending
    assert snapshot.pending_semantics


def test_shared_relation_solver_refuses_empty_or_unencodable_background():
    from dataclasses import replace

    from policy_comparison.canonicalize.definitions import definition_specs_of
    from policy_comparison.canonicalize.relations import Z3RelationChecker

    bundle = _major_and_important()
    concepts = {concept.local_id:concept for concept in bundle.concepts}
    left, right = definition_specs_of([bundle]).values()
    false = LiteralExpr(type=ValueType(kind=ExprTypeKind.BOOL), value=False)
    empty = replace(right, formula=_implies(_apply(right.symbol_id, _var()), false))
    checker = Z3RelationChecker()
    checker.bind(symbols=concepts)
    verdict = checker.check(left, empty)
    assert not verdict.proven
    assert {query["name"]:query["status"] for query in verdict.queries}["rhs_non_empty"] == "unsat"

    unsupported = LiteralExpr(type=ValueType(kind=ExprTypeKind.UNKNOWN), value="unsupported")
    checker.bind(symbols=concepts, background=[unsupported])
    calls = checker.calls
    verdict = checker.check(left, right)
    assert not verdict.proven and verdict.kind == "unknown"
    assert "cannot encode" in verdict.detail
    assert checker.calls == calls


def test_two_symbols_with_the_same_definition_are_merged():
    concepts = [
        _concept("i1|A|c0", "重大项目", "采购金额在一百万元以上的货物和服务项目"),
        _concept("i1|A|c1", "大额项目", "采购金额在一百万元以上的货物和服务项目"),
        _concept("i1|A|c2", "采购项目", "以货物和服务为标的的采购项目"),
        _concept_with_returns(
            "i1|A|c3",
            "采购金额",
            "项目的采购金额",
            ValueType(kind=ExprTypeKind.RATIONAL, unit="fen"),
            kind=ConceptKind.ATTRIBUTE,
        ),
    ]
    condition = _and(
        _apply("i1|A|c2", _var()),
        _gt(_apply("i1|A|c3", _var(), type=_rational_fen()), _money(1000000)),
    )
    rules = [
        _definition_rule(
            "i1|A|r0", "i1|A|c0", _implies(_apply("i1|A|c0", _var()), condition)
        ),
        _definition_rule(
            "i1|A|r1", "i1|A|c1", _implies(_apply("i1|A|c1", _var()), condition)
        ),
    ]
    judge = StubJudge({("i1|A|c0", "i1|A|c1"): "equivalent"})
    canonicalizer = _canonicalizer(judge)
    snapshot = canonicalizer.build([_bundle("i1", "A", concepts, rules)])
    merged = [m for m in snapshot.local_to_canonical if m.status == "merged"]
    assert len(merged) == 2
    assert merged[0].canonical_id == merged[1].canonical_id
    verdicts = snapshot.provenance["verdicts"]
    assert verdicts[0]["kind"] == "equivalent"
    assert verdicts[0]["proven"] is True


def test_an_unproven_relation_is_never_a_merge():
    concepts = [
        _concept("i1|A|c0", "重大项目", "采购金额在一百万元以上的货物和服务项目"),
        _concept("i1|A|c1", "重要项目", "采购金额在二百万元以上的货物和服务项目"),
    ]
    rules = [
        _definition_rule(
            "i1|A|r0", "i1|A|c0", _implies(_apply("i1|A|c0", _var()), _apply("i1|A|c2", _var()))
        ),
        _definition_rule(
            "i1|A|r1", "i1|A|c1", _implies(_apply("i1|A|c1", _var()), _apply("i1|A|c2", _var()))
        ),
    ]
    judge = StubJudge({("i1|A|c0", "i1|A|c1"): "equivalent"})
    reconciler = Reconciler(
        relation_checker=lambda left, right: ("unknown", "the solver could not decide")
    )
    canonicalizer = _canonicalizer(judge, reconciler=reconciler)
    snapshot = canonicalizer.build([_bundle("i1", "A", concepts, rules)])
    assert not [m for m in snapshot.local_to_canonical if m.status == "merged"]
    assert snapshot.pending_semantics
    assert not [r for r in snapshot.relations if r.status == "validated"]


def test_the_injected_checker_receives_the_two_definitional_formulas():
    # The checker is injected; a plain callable receives the two
    # definitional formulas of the two concepts.
    seen: list = []

    def check(lhs_formula, rhs_formula):
        seen.append((lhs_formula, rhs_formula))
        return ("equivalent", "the fake checker proved the equivalence")

    concepts = [
        _concept("i1|A|c0", "重大项目", "采购金额在一百万元以上的货物和服务项目"),
        _concept("i1|A|c1", "重要项目", "采购金额在二百万元以上的货物和服务项目"),
    ]
    rules = [
        _definition_rule(
            "i1|A|r0", "i1|A|c0", _implies(_apply("i1|A|c0", _var()), _apply("i1|A|c2", _var()))
        ),
        _definition_rule(
            "i1|A|r1", "i1|A|c1", _implies(_apply("i1|A|c1", _var()), _apply("i1|A|c2", _var()))
        ),
    ]
    judge = StubJudge({("i1|A|c0", "i1|A|c1"): "equivalent"})
    reconciler = Reconciler(relation_checker=check)
    canonicalizer = _canonicalizer(judge, reconciler=reconciler)
    snapshot = canonicalizer.build([_bundle("i1", "A", concepts, rules)])
    assert len(seen) == 1
    lhs_formula, rhs_formula = seen[0]
    assert lhs_formula.op == "implies"
    assert rhs_formula.op == "implies"
    assert lhs_formula is not rhs_formula
    # the verdict of the checker decided the merge
    merged = [m for m in snapshot.local_to_canonical if m.status == "merged"]
    assert len(merged) == 2
    verdicts = snapshot.provenance["verdicts"]
    computed = [
        v for v in verdicts if v["lhs"] == "i1|A|c0" and v["rhs"] == "i1|A|c1"
    ]
    assert len(computed) == 1
    assert computed[0]["kind"] == "equivalent"
    assert computed[0]["proven"] is True
    assert computed[0]["consulted"] is True


def test_a_missing_definitional_formula_is_an_explicit_unknown():
    # Neither symbol carries a definitional formula, so the question
    # cannot be put to the checker.  The computed relation is an explicit
    # unknown with a reason; it is never a silent equivalence.
    seen: list = []

    def check(lhs_formula, rhs_formula):
        seen.append((lhs_formula, rhs_formula))
        return ("equivalent", "the fake checker")

    concepts = [
        _concept("i1|A|c0", "审批", "向上级请示并取得批准"),
        _concept("i1|A|c1", "批准", "上级对申请作出批准"),
    ]
    judge = StubJudge({("i1|A|c0", "i1|A|c1"): "equivalent"})
    reconciler = Reconciler(relation_checker=check)
    canonicalizer = _canonicalizer(judge, reconciler=reconciler)
    snapshot = canonicalizer.build([_bundle("i1", "A", concepts, rules=())])
    assert seen == []
    verdicts = snapshot.provenance["verdicts"]
    assert len(verdicts) == 1
    assert verdicts[0]["kind"] == "unknown"
    assert verdicts[0]["consulted"] is False
    assert "no definitional formula" in verdicts[0]["detail"]
    # no relation claims an equivalence that was never computed
    assert not [r for r in snapshot.relations if r.status == "validated"]


def test_a_composite_definition_survives_with_its_defined_symbol():
    # The definition mentions three symbols; the symbol it defines is
    # stated by the rule, so the definition is not dropped.
    concepts = [
        _concept("i1|A|c0", "重大项目", "采购金额在一百万元以上的货物和服务项目"),
        _concept("i1|A|c1", "采购项目", "以货物和服务为标的的采购项目"),
        _concept_with_returns(
            "i1|A|c2",
            "采购金额",
            "项目的采购金额",
            ValueType(kind=ExprTypeKind.RATIONAL, unit="fen"),
            kind=ConceptKind.ATTRIBUTE,
        ),
    ]
    formula = _implies(
        _apply("i1|A|c0", _var()),
        _and(
            _apply("i1|A|c1", _var()),
            _gt(_apply("i1|A|c2", _var(), type=_rational_fen()), _money(1000000)),
        ),
    )
    rules = [_definition_rule("i1|A|r0", "i1|A|c0", formula)]
    judge = StubJudge()
    canonicalizer = _canonicalizer(judge)
    snapshot = canonicalizer.build([_bundle("i1", "A", concepts, rules)])
    assert len(snapshot.definitions) == 1
    definition = snapshot.definitions[0]
    canonical_id = snapshot.mapping_for("i1|A|c0").canonical_id
    assert definition.symbol_id == canonical_id
    assert definition.direction == "equivalent"
    assert definition.formula.op == "implies"
    assert definition.item_id == "i1"
    # the local id of the defined symbol stays in the provenance
    index = snapshot.provenance["definitions"][0]
    assert index["local_symbol"] == "i1|A|c0"
    assert index["symbol_id"] == canonical_id


def test_a_scope_difference_is_never_a_global_equivalence():
    concepts = {
        "i1|A|c0": _concept("i1|A|c0", "审批", scope="货物和服务采购"),
        "i2|A|c0": _concept("i2|A|c0", "审批", scope="工程类项目"),
    }
    result = Reconciler().reconcile([_judgement("i1|A|c0", "i2|A|c0")], concepts)
    assert not [m for m in result.local_to_canonical if m.status == "merged"]
    assert any("scope" in r.get("reason", "") for r in result.rejected)
    assert result.pending


# --------------------------------------------------------------------- C-R3


def _role_a_bundle():
    return _bundle(
        "i1",
        "A",
        [_concept("i1|A|c0", "审批", "向上级请示并取得批准")],
    )


def _role_b_bundle(name="审批", definition="投标人审批资格"):
    return _bundle(
        "i1",
        "B",
        [_concept("i1|B|c0", name, definition).model_copy(update={"role": "B"})],
    )


def _alignment_canonicalizer(relations):
    generator = CandidateGenerator(
        top_k=8,
        semantic_top_k=8,
        pool_size=64,
        query_batch=16,
        semantic_client=FakeSemantic(synonyms={"审批许可": "审批"}),
    )
    return _canonicalizer(StubJudge(relations), generator=generator)


def test_a_same_name_with_a_different_meaning_is_not_bound():
    judge_relations = {("i1|B|c0", "K:i1|A|c0"): "related"}
    canonicalizer = _alignment_canonicalizer(judge_relations)
    snapshot = canonicalizer.build([_role_a_bundle()])
    alignment = canonicalizer.extend_readonly(snapshot, [_role_b_bundle()])
    assert alignment.mapping["i1|B|c0"] is None
    assert len(alignment.pending) == 1
    pending = alignment.pending[0]
    assert pending.kind == "binding"
    assert pending.candidate_interpretations
    assert pending.evidence
    assert pending.status == "pending"
    # the candidate interpretations carry the canonical candidate
    interpretations = pending.candidate_interpretations
    assert interpretations[0]["canonical_id"] == "K:i1|A|c0"
    assert interpretations[0]["kind"] == "related"


def test_a_synonym_with_a_different_name_is_bound():
    judge_relations = {("i1|B|c0", "K:i1|A|c0"): "equivalent"}
    canonicalizer = _alignment_canonicalizer(judge_relations)
    snapshot = canonicalizer.build([_role_a_bundle()])
    alignment = canonicalizer.extend_readonly(
        snapshot, [_role_b_bundle(name="审批许可", definition="向上级请示并取得批准")]
    )
    assert alignment.mapping["i1|B|c0"] == "K:i1|A|c0"
    assert alignment.argument_mappings["i1|B|c0"] == {}
    assert alignment.evidence["i1|B|c0"]
    assert not alignment.pending


def test_an_unknown_symbol_becomes_a_pending_semantic():
    canonicalizer = _alignment_canonicalizer({})
    snapshot = canonicalizer.build([_role_a_bundle()])
    alignment = canonicalizer.extend_readonly(
        snapshot, [_role_b_bundle(name="重新评审", definition="对评审结果重新评审")]
    )
    assert alignment.mapping["i1|B|c0"] is None
    assert len(alignment.pending) == 1
    assert alignment.pending[0].id == "pend:align:i1|B|c0"
    assert alignment.stats["unbound"] == 1
    assert alignment.stats["bound"] == 0


def test_the_alignment_does_not_change_the_snapshot():
    canonicalizer = _alignment_canonicalizer({("i1|B|c0", "K:i1|A|c0"): "equivalent"})
    snapshot = canonicalizer.build([_role_a_bundle()])
    before = snapshot.hash()
    before_norms = len(snapshot.i_norms) + len(snapshot.e_norms)
    alignment = canonicalizer.extend_readonly(
        snapshot, [_role_b_bundle(name="审批许可", definition="向上级请示并取得批准")]
    )
    assert alignment.mapping["i1|B|c0"] == "K:i1|A|c0"
    assert snapshot.hash() == before
    assert len(snapshot.i_norms) + len(snapshot.e_norms) == before_norms
    assert not snapshot.pending_semantics


def test_the_alignment_is_persisted_and_read_back():
    canonicalizer = _alignment_canonicalizer({("i1|B|c0", "K:i1|A|c0"): "related"})
    snapshot = canonicalizer.build([_role_a_bundle()])
    alignment = canonicalizer.extend_readonly(snapshot, [_role_b_bundle()])
    restored = Alignment.from_dict(alignment.to_dict())
    assert restored.snapshot_hash == alignment.snapshot_hash
    assert restored.mapping == alignment.mapping
    assert restored.argument_mappings == alignment.argument_mappings
    assert restored.evidence == alignment.evidence
    assert len(restored.pending) == len(alignment.pending)
    assert restored.pending[0].id == alignment.pending[0].id
    assert restored.pending[0].evidence == alignment.pending[0].evidence
    assert restored.candidate_stats == alignment.candidate_stats

def test_a_rule_that_does_not_type_check_does_not_enter_the_shared_knowledge_base():
    """The admission keeps the rule, but it is not a rule of the library.

    A rule that does not type check is not discovered later, when an
    unrelated revision trips over it: it is admitted as unsupported,
    with the reason, and the solver does not read it.
    """
    concepts = [
        _concept("i1|A|c0", "重大项目", "采购金额在一百万元以上的货物和服务项目"),
        _concept_with_returns(
            "i1|A|c1",
            "评审标准",
            "评审的标准",
            ValueType(kind=ExprTypeKind.RATIONAL, unit="fen"),
            kind=ConceptKind.ATTRIBUTE,
        ),
    ]
    formula = _implies(
        _apply("i1|A|c0", _var()),
        _gt(_apply("i1|A|c1", _var(), type=_rational_fen()), _duration(20)),
    )
    rules = [_definition_rule("i1|A|r0", "i1|A|c0", formula)]
    canonicalizer = _canonicalizer(StubJudge())
    snapshot = canonicalizer.build([_bundle("i1", "A", concepts, rules)])
    assert snapshot.i_norms == ()
    assert snapshot.definitions == ()
    assert [rule.rule_id for rule in snapshot.unsupported_norms] == ["i1|A|r0"]
    assert "duration" in snapshot.unsupported_norms[0].unresolved[-1]
    # the gap stays visible in the snapshot
    assert any("duration" in entry for entry in snapshot.unresolved)

