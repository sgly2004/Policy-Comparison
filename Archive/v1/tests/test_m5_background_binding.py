"""R5-02 / Issue #6: D 臂必须使用 #4 编译的同一背景理论 B.

回归对象: Issue #6 审查发现 "M5 D 臂未使用 #4 的背景理论 B"。此前
evaluation/ablation.py::run_solver_arm 调 CompareProtocol.compare 时不传
snapshot, 注册表里的 validated Relation 从未进入求解, 于是
"E=A / I=B / validated A≡B" 会被误判成 model_gap。

这些测试走真实路径: 真实 RegistrySnapshot -> compile_background -> 真实
Oracle 编码, 不手写等价 Fact 代替注册表关系。
"""
from __future__ import annotations

from policy_comparison.evaluation.ablation import (
    ArmTask,
    Corpus,
    run_solver_arm,
)
from policy_comparison.evaluation.classify import classify
from policy_comparison.evaluation.protocol import CompareProtocol
from policy_comparison.hashing import snapshot_hash
from policy_comparison.schemas import (
    Binder,
    Concept,
    ConceptKind,
    ExprTypeKind,
    InterpretationStatus,
    Modality,
    Norm,
    ParamSpec,
    Relation,
    RelationType,
    RegistrySnapshot,
    Side,
    Signature,
    ValueType,
)
from policy_comparison.solver.background import compile_background

BOOL = ValueType(kind=ExprTypeKind.BOOL)
ENTITY = ValueType(kind=ExprTypeKind.ENTITY_TYPE)


def _ev(item_id: str, start: int, end: int):
    from policy_comparison.schemas import EvidenceRef, SourceSpan

    return EvidenceRef(item_id=item_id, span=SourceSpan(start=start, end=end))


def _concept(cid: str, name: str) -> Concept:
    return Concept(
        id=cid,
        kind=ConceptKind.PREDICATE,
        canonical_name=name,
        signature=Signature(
            params=(ParamSpec(name="p", type=ENTITY),),
            returns=BOOL,
        ),
        status=InterpretationStatus.VALIDATED,
    )


CONCEPTS = (
    _concept("C_APPROVED_BY_GM", "总经理审批"),
    _concept("C_GM_SIGNOFF", "总经理签批"),
)


def _snapshot(relations=()) -> RegistrySnapshot:
    snap = RegistrySnapshot(
        revision=1,
        concepts=CONCEPTS,
        relations=tuple(relations),
    )
    return snap.model_copy(update={"snapshot_hash": snapshot_hash(snap)})


def _relation(
    rid: str,
    type_: RelationType,
    lhs: str,
    rhs: str,
    *,
    status: InterpretationStatus = InterpretationStatus.VALIDATED,
    evidence=(),
) -> Relation:
    return Relation(
        id=rid,
        type=type_,
        lhs=lhs,
        rhs=rhs,
        status=status,
        evidence=tuple(evidence),
    )


def _rule(rule_id: str, side: Side, symbol: str, item_id: str) -> Norm:
    from policy_comparison.builder import apply, var

    binders = (Binder(name="p", type=ENTITY, evidence=(_ev(item_id, 0, 5),)),)
    args = (var("p", ENTITY, [_ev(item_id, 40, 45)]),)
    return Norm(
        rule_id=rule_id,
        item_ids=(item_id,),
        side=side,
        modality=Modality.OBLIGATION,
        binders=binders,
        scope=None,
        condition=None,
        consequent=apply(symbol, args, BOOL, [_ev(item_id, 40, 55)]),
        evidence=(_ev(item_id, 0, 60),),
    )


def _target() -> Norm:
    return _rule("E_REL", Side.EXTERNAL, "C_APPROVED_BY_GM", "EXT-REL-1")


def _internal() -> Norm:
    return _rule("I_REL", Side.INTERNAL, "C_GM_SIGNOFF", "INT-REL-1")


def test_background_compiler_produces_the_equivalence_axiom():
    """前提: 真实注册表关系确实能编译出公理。"""
    relation = _relation(
        "REL-1",
        RelationType.EQUIVALENT,
        "C_APPROVED_BY_GM",
        "C_GM_SIGNOFF",
        evidence=[_ev("INT-REL-1", 0, 20)],
    )
    background = compile_background(
        _snapshot([relation]), (), (_target(), _internal())
    )
    assert len(background.axioms) == 1
    assert background.axioms[0].relation_id == "REL-1"
    assert background.axioms[0].kind == "equivalence"


def test_protocol_with_snapshot_covers_and_without_snapshot_gaps():
    """同一对规则: 有 validated 关系 -> 覆盖, 无关系 -> 缺口。"""
    target, internal = _target(), _internal()
    relation = _relation(
        "REL-1",
        RelationType.EQUIVALENT,
        "C_APPROVED_BY_GM",
        "C_GM_SIGNOFF",
        evidence=[_ev("INT-REL-1", 0, 20)],
    )
    protocol = CompareProtocol()

    with_bg = protocol.compare(
        target, (internal,), snapshot=_snapshot([relation])
    )
    assert with_bg.background_axiom_ids, "背景公理必须真的进入协议"
    assert with_bg.counterexample.status == "unsat"
    assert (
        classify(with_bg).disposition.value == "covered_in_model"
    ), with_bg.counterexample.reason

    without_bg = protocol.compare(target, (internal,), snapshot=_snapshot([]))
    assert without_bg.background_axiom_ids == ()
    assert without_bg.counterexample.status == "sat"
    assert classify(without_bg).disposition.value == "model_gap"


def test_solver_arm_d_uses_the_registry_background():
    """D 臂 (run_solver_arm) 必须把注册表关系带进求解。"""
    target, internal = _target(), _internal()
    relation = _relation(
        "REL-1",
        RelationType.EQUIVALENT,
        "C_APPROVED_BY_GM",
        "C_GM_SIGNOFF",
        evidence=[_ev("INT-REL-1", 0, 20)],
    )
    task = ArmTask(
        id="T-REL-1",
        target=target,
        scenario_rule_ids=("I_REL",),
        pool_rule_ids=("I_REL",),
        facts=(),
        expected="covered_in_model",
        gold_support_rule_ids=("I_REL",),
    )
    corpus = Corpus(rules=(internal,), snapshot=_snapshot([relation]))
    arm = run_solver_arm([task], corpus)
    assert arm.dispositions["T-REL-1"] == "covered_in_model", arm.reasons.get(
        "T-REL-1"
    )

    corpus_no_rel = Corpus(rules=(internal,), snapshot=_snapshot([]))
    arm_no_rel = run_solver_arm([task], corpus_no_rel)
    assert arm_no_rel.dispositions["T-REL-1"] == "model_gap"


def test_candidate_relation_produces_no_axiom_in_the_arm():
    """非 validated 的边不得进入 B, 也不得被当作覆盖依据。"""
    target, internal = _target(), _internal()
    relation = _relation(
        "REL-1",
        RelationType.EQUIVALENT,
        "C_APPROVED_BY_GM",
        "C_GM_SIGNOFF",
        status=InterpretationStatus.CANDIDATE,
        evidence=[_ev("INT-REL-1", 0, 20)],
    )
    task = ArmTask(
        id="T-REL-2",
        target=target,
        scenario_rule_ids=("I_REL",),
        pool_rule_ids=("I_REL",),
        facts=(),
        expected="model_gap",
        gold_support_rule_ids=("I_REL",),
    )
    corpus = Corpus(rules=(internal,), snapshot=_snapshot([relation]))
    arm = run_solver_arm([task], corpus)
    assert arm.dispositions["T-REL-2"] == "model_gap"


def test_background_unresolved_propagates_to_the_outcome():
    """没有证据的逻辑边不能进入 B, 且该未决必须传播到最终处置。"""
    target, internal = _target(), _internal()
    relation = _relation(
        "REL-1",
        RelationType.EQUIVALENT,
        "C_APPROVED_BY_GM",
        "C_GM_SIGNOFF",
        evidence=(),
    )
    protocol = CompareProtocol()
    result = protocol.compare(target, (internal,), snapshot=_snapshot([relation]))
    assert result.background_axiom_ids == ()
    assert result.background_unresolved, "未决关系必须被记录"
