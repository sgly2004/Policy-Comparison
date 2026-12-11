"""M2 行为评价器的三级判定测试 (Issue #3, R2-01).

这些测试直接针对旧评分器的缺陷: "多条生成规范中有一条符合预期, 就判定整条
条款语义正确"。每个用例都给出旧判定会判错的输入。
"""
from __future__ import annotations

from policy_comparison.builder import BOOL, apply, gt, lit, var
from policy_comparison.compiler.behavior_eval import (
    check_entailment,
    evaluate_case,
)
from policy_comparison.schemas import (
    Binder,
    EvidenceRef,
    ExprTypeKind,
    Modality,
    Norm,
    Side,
    SourceSpan,
    ValueType,
)

ENTITY = ValueType(kind=ExprTypeKind.ENTITY_TYPE)
FEN = ValueType(kind=ExprTypeKind.RATIONAL, unit="fen")
EV = EvidenceRef(item_id="I1", span=SourceSpan(start=0, end=10))


def _norm(rule_id: str, consequent, *, modality=Modality.OBLIGATION, condition=None,
          scope=None, binder_name="p") -> Norm:
    return Norm(
        rule_id=rule_id,
        item_ids=("I1",),
        side=Side.INTERNAL,
        modality=modality,
        binders=(Binder(name=binder_name, type=ENTITY),),
        scope=scope,
        condition=condition,
        consequent=consequent,
        evidence=(EV,),
    )


def _pred(symbol_id: str) -> object:
    return apply(symbol_id, [var("p", ENTITY, [EV])], BOOL, [EV])


FACTS = {
    "A_APPROVED_BY_GM": {"P1": True},
    "A_APPROVED_BY_DEPT_HEAD": {"P1": False},
}
BINDINGS = {"p": "P1"}


def test_a_single_correct_norm_is_a_match():
    norm = _norm("R1", _pred("A_APPROVED_BY_GM"))
    verdict = evaluate_case(
        [norm],
        case_id="c1",
        item_id="M2G01",
        expected="satisfaction",
        facts=FACTS,
        bindings=BINDINGS,
    )
    assert verdict.verdict == "match"
    assert verdict.atomic[0].relation == "match"
    assert verdict.joint is not None and verdict.joint.actual == "satisfaction"


def test_one_correct_norm_does_not_make_a_partially_correct_clause_correct():
    """核心缺陷: 一条符合预期 + 另一条相反, 不能判整条正确。"""
    good = _norm("R_OK", _pred("A_APPROVED_BY_GM"))
    bad = _norm("R_BAD", _pred("A_APPROVED_BY_DEPT_HEAD"))
    verdict = evaluate_case(
        [good, bad],
        case_id="c2",
        item_id="M2G01",
        expected="satisfaction",
        facts=FACTS,
        bindings=BINDINGS,
    )
    assert verdict.verdict == "mismatch"
    assert [a.relation for a in verdict.atomic] == ["match", "contradiction"]
    assert verdict.joint is not None and verdict.joint.actual == "violation"
    assert "矛盾" in verdict.reason or "不一致" in verdict.reason


def test_the_old_any_match_rule_would_have_passed_the_partial_clause():
    """反向证明: 旧评分器的判定与新判定确实不同。"""
    good = _norm("R_OK", _pred("A_APPROVED_BY_GM"))
    bad = _norm("R_BAD", _pred("A_APPROVED_BY_DEPT_HEAD"))
    values = []
    from policy_comparison.compiler.evaluate import ground_case, norm_status

    for norm in (good, bad):
        base = ground_case(norm, FACTS, BINDINGS)
        values.append(norm_status(norm, base).satisfied)
    assert True in values  # 旧规则: 任一条满足即整条通过
    verdict = evaluate_case(
        [good, bad],
        case_id="c3",
        item_id="M2G01",
        expected="satisfaction",
        facts=FACTS,
        bindings=BINDINGS,
    )
    assert verdict.verdict == "mismatch"


def test_an_inactive_rule_is_neutral_not_a_match():
    """条件明确为假 -> 规则未激活 -> 中性, 不是符合预期。"""
    norm = _norm("R_INACTIVE", _pred("A_APPROVED_BY_GM"),
                 condition=apply("A_APPROVED_BY_DEPT_HEAD", [var("p", ENTITY, [EV])], BOOL, [EV]))
    verdict = evaluate_case(
        [norm],
        case_id="c4",
        item_id="M2G01",
        expected="satisfaction",
        facts=FACTS,
        bindings=BINDINGS,
    )
    assert verdict.verdict == "mismatch"
    assert verdict.atomic[0].relation == "neutral"


def test_missing_facts_produce_unknown_not_a_failure():
    norm = _norm("R_UNKNOWN", _pred("A_NOT_IN_FACTS"))
    verdict = evaluate_case(
        [norm],
        case_id="c5",
        item_id="M2G01",
        expected="satisfaction",
        facts=FACTS,
        bindings=BINDINGS,
    )
    assert verdict.verdict == "unknown"
    assert verdict.atomic[0].relation == "unknown"


# ---------------------------------------------------------------- 蕴含验证


def test_an_identical_generation_is_equivalent_to_the_gold_ir():
    gold = _norm("GOLD", _pred("A_APPROVED_BY_GM"))
    generated = _norm("GEN", _pred("A_APPROVED_BY_GM"), binder_name="x")
    result = check_entailment([gold], [generated])
    assert result.equivalent
    assert result.gold_to_generated == "entailed"
    assert result.generated_to_gold == "entailed"


def test_a_generation_that_drops_the_threshold_does_not_entail_the_gold():
    gold = _norm(
        "GOLD",
        _pred("A_APPROVED_BY_GM"),
        condition=gt(apply("C_AMOUNT", [var("p", ENTITY, [EV])], FEN, [EV]),
                     lit(200000000, FEN, [EV])),
    )
    generated = _norm("GEN", _pred("A_APPROVED_BY_GM"), binder_name="x")
    result = check_entailment([gold], [generated])
    assert result.gold_to_generated == "counterexample"
    assert not result.equivalent


def test_a_generation_that_is_stronger_does_not_get_entailed_by_the_gold():
    gold = _norm("GOLD", _pred("A_APPROVED_BY_GM"))
    generated = _norm(
        "GEN",
        _pred("A_APPROVED_BY_GM"),
        condition=gt(apply("C_AMOUNT", [var("p", ENTITY, [EV])], FEN, [EV]),
                     lit(200000000, FEN, [EV])),
        binder_name="x",
    )
    result = check_entailment([gold], [generated])
    assert result.generated_to_gold == "counterexample"
    assert not result.equivalent


def test_the_symbol_alias_is_applied_before_the_comparison():
    """自由抽取组的概念名不在共享词表里, 对齐后应当与 gold 等价。"""
    gold = _norm("GOLD", _pred("A_APPROVED_BY_GM"))
    generated = _norm("GEN", _pred("prop_abc"), binder_name="x")
    without = check_entailment([gold], [generated])
    assert not without.equivalent
    with_alias = check_entailment([gold], [generated],
                                  symbol_alias={"prop_abc": "A_APPROVED_BY_GM"})
    assert with_alias.equivalent


def test_an_empty_generation_cannot_entail_the_gold():
    gold = _norm("GOLD", _pred("A_APPROVED_BY_GM"))
    result = check_entailment([gold], [])
    assert result.gold_to_generated == "counterexample"
    assert not result.equivalent
