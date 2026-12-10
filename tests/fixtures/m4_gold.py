"""Frozen gold queries for the M4 solver (Issue #5).

Every query is **hand written and hand derived**: the expected statuses
below were reasoned out from the Doc/02 semantics, they were never copied
from the output of the program under test.  The reasoning of each query is
recorded in the `reasoning` field so that a disagreement can be settled by
argument and not by re-running the solver.

The queries are synthetic: no customer text is used.  The universe is a
purchase approval scenario with the entities

* `amount(p)`  -- 采购金额, RATIONAL, unit 万元, bounded to [0, 10];
* `days(p)`    -- 办理时限, INT, unit 天, bounded to [0, 40];
* `role`       -- 审批角色, ENUM(gm, finance, director).

Each query states the expected status of every named check of the Doc/02
protocol plus the expected disposition and applicability.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple

from policy_comparison.builder import (
    and_,
    add,
    apply,
    cmp,
    eq,
    ge,
    gt,
    implies,
    le,
    lt,
    mul_const,
    lit,
    not_,
    or_,
    sub,
    time_point,
    var,
)
from policy_comparison.schemas import (
    Binder,
    Carrier,
    Concept,
    ConceptKind,
    EvidenceRef,
    ExceptionSpec,
    Expr,
    ExprTypeKind,
    Fact,
    InterpretationStatus,
    Modality,
    ModelBounds,
    Norm,
    ParamSpec,
    RegistrySnapshot,
    Side,
    Signature,
    SourceSpan,
    Unresolved,
    ValueType,
)

from policy_comparison.solver import SolverQuery
from policy_comparison.solver.ir import collect_slots

# ------------------------------------------------------------------ types

BOOL = ValueType(kind=ExprTypeKind.BOOL)
ENT = ValueType(kind=ExprTypeKind.ENTITY_TYPE)
MONEY = ValueType(kind=ExprTypeKind.RATIONAL, unit="wan_yuan")
DAYS = ValueType(kind=ExprTypeKind.INT)
ROLE_TYPE = ValueType(
    kind=ExprTypeKind.ENUM,
    domain=("gm", "finance", "director"),
)
#: 时间点 (整日) 与由时间点之差得到的时长
TP = ValueType(kind=ExprTypeKind.TIME_POINT, unit="day")
DUR = ValueType(kind=ExprTypeKind.DURATION, unit="day")

EV = (EvidenceRef(item_id="M4", span=SourceSpan(start=0, end=1)),)
# --------------------------------------------------------------- concepts


def _concept(cid, name, kind, params=(), returns=BOOL) -> Concept:
    return Concept(
        id=cid,
        kind=kind,
        canonical_name=name,
        signature=Signature(
            params=tuple(ParamSpec(name=n, type=t) for n, t in params),
            returns=returns,
        ),
        status=InterpretationStatus.VALIDATED,
    )


CONCEPTS = (
    _concept("C_PURCHASE", "采购项目", ConceptKind.ENTITY_TYPE, (("p", ENT),)),
    _concept("C_AMOUNT", "采购金额", ConceptKind.ATTRIBUTE, (("p", ENT),), MONEY),
    _concept("C_DAYS", "办理时限", ConceptKind.ATTRIBUTE, (("p", ENT),), DAYS),
    _concept("C_ROLE", "审批角色", ConceptKind.ATTRIBUTE, (("p", ENT),), ROLE_TYPE),
    _concept("C_RECEIVED", "受理日", ConceptKind.ATTRIBUTE, (("p", ENT),), TP),
    _concept("C_APPROVED_AT", "审批完成日", ConceptKind.ATTRIBUTE, (("p", ENT),), TP),
    _concept("C_APPROVED_BY_GM", "经分管总经理批准", ConceptKind.ACTION, (("p", ENT),)),
    _concept("C_GM_SIGNOFF", "总经理签批", ConceptKind.ACTION, (("p", ENT),)),
    _concept("C_APPROVED_BY_FINANCE", "经财务负责人审核", ConceptKind.ACTION, (("p", ENT),)),
    _concept("C_DEPT_APPROVED", "经部门负责人批准", ConceptKind.ACTION, (("p", ENT),)),
    _concept("C_PUBLICITY_DONE", "完成内部公示", ConceptKind.ACTION, (("p", ENT),)),
    _concept("C_FILING_DONE", "完成备案登记", ConceptKind.ACTION, (("p", ENT),)),
    _concept("C_SINGLE_SOURCE", "采用单一来源采购", ConceptKind.ACTION, (("p", ENT),)),
    _concept("C_TENDERED", "采用公开招标", ConceptKind.ACTION, (("p", ENT),)),
    _concept("C_LARGE_PURCHASE", "属于大型采购项目", ConceptKind.ATTRIBUTE, (("p", ENT),)),
    _concept("C_EMERGENCY", "属于紧急采购情形", ConceptKind.PREDICATE, (("p", ENT),)),
    _concept("C_EMERGENCY_APPROVED", "紧急采购已获批准", ConceptKind.PREDICATE, (("p", ENT),)),
    _concept("C_ORG_HAS_FINANCE", "设有财务负责人", ConceptKind.PREDICATE),
    _concept("C_PAYMENT_MADE", "已对外付款", ConceptKind.ACTION, (("p", ENT),)),
    _concept("C_PAYMENT_APPROVED", "付款已获批准", ConceptKind.ACTION, (("p", ENT),)),
    _concept("C_CARRIER_APPROVAL", "由审批管理办法承接", ConceptKind.ACTION, (("p", ENT),)),
    _concept("C_CARRIER_PROCUREMENT", "由采购管理办法承接", ConceptKind.ACTION, (("p", ENT),)),
)

SNAPSHOT = RegistrySnapshot(
    revision=1,
    concepts=CONCEPTS,
    snapshot_hash="m4-synthetic-snapshot",
)


# ------------------------------------------------------------- expressions


def A(symbol_id: str, *args) -> Expr:
    """Apply a boolean concept."""
    return apply(symbol_id, list(args), BOOL, EV)


def AMT(*args) -> Expr:
    return apply("C_AMOUNT", list(args), MONEY, EV)


def DYS(*args) -> Expr:
    return apply("C_DAYS", list(args), DAYS, EV)


def ROL(*args) -> Expr:
    return apply("C_ROLE", list(args), ROLE_TYPE, EV)


def REC(*args) -> Expr:
    """受理日 (时间点)。"""
    return apply("C_RECEIVED", list(args), TP, EV)


def ATP(*args) -> Expr:
    """审批完成日 (时间点)。"""
    return apply("C_APPROVED_AT", list(args), TP, EV)


def TPLIT(text: str) -> Expr:
    """独立的时间点字面量 (ISO 日期)。"""
    return time_point(text, EV)


def D(value: int) -> Expr:
    """整日时长字面量。"""
    return lit(value, DUR, EV)


def DIFF(left: Expr, right: Expr) -> Expr:
    """两个时间点之差 (整日时长)。"""
    return sub(left, right, type_=DUR, evidence=EV)


def V(name: str, type_: ValueType = ENT) -> Expr:
    return var(name, type_, EV)


def N(value: int, type_: ValueType = MONEY) -> Expr:
    return lit(value, type_, EV)


def B(value: bool) -> Expr:
    return lit(value, BOOL, EV)


def ROLE(value: str) -> Expr:
    return lit(value, ROLE_TYPE, EV)


def binders(*names: str) -> Tuple[Binder, ...]:
    return tuple(
        Binder(name=name, type=ENT, concept_id="C_PURCHASE", evidence=EV)
        for name in names
    )


def role_binder() -> Tuple[Binder, ...]:
    return (
        Binder(name="role", type=ROLE_TYPE, concept_id="C_ROLE", evidence=EV),
    )


def with_evidence(expr: Optional[Expr], item_id: str) -> Optional[Expr]:
    if expr is None:
        return None
    updates = {"evidence": (EvidenceRef(item_id=item_id, span=SourceSpan(start=0, end=1)),)}
    if hasattr(expr, "args"):
        updates["args"] = tuple(with_evidence(arg, item_id) for arg in expr.args)
    return expr.model_copy(update=updates)
# ------------------------------------------------------------------ norms


def norm(
    rule_id: str,
    modality: Modality,
    consequent: Expr,
    condition: Optional[Expr] = None,
    scope: Optional[Expr] = None,
    side: Side = Side.INTERNAL,
    names: Sequence[str] = ("p",),
    exceptions: Sequence[ExceptionSpec] = (),
    carrier: Optional[str] = None,
    status: InterpretationStatus = InterpretationStatus.VALIDATED,
    unresolved: Sequence[str] = (),
) -> Norm:
    """Build one norm of the synthetic universe."""
    unresolved_objects = tuple(
        Unresolved(id=f"U{index + 1}", reason=reason)
        for index, reason in enumerate(unresolved)
    )
    return Norm(
        rule_id=rule_id,
        item_ids=(rule_id,),
        side=side,
        modality=modality,
        binders=binders(*names),
        scope=with_evidence(scope, rule_id),
        condition=with_evidence(condition, rule_id),
        consequent=with_evidence(consequent, rule_id),
        exceptions=tuple(
            exc.model_copy(update={
                "condition": with_evidence(exc.condition, rule_id),
                "authorization": with_evidence(exc.authorization, rule_id),
            })
            for exc in exceptions
        ),
        carrier=(
            Carrier(concept_id=carrier, item_ids=(rule_id,), evidence=EV)
            if carrier
            else None
        ),
        unresolved=unresolved_objects,
        interpretation_status=InterpretationStatus.CANDIDATE if unresolved else status,
        evidence=(EvidenceRef(item_id=rule_id, span=SourceSpan(start=0, end=1)),),
    )


def exception(
    exception_id: str,
    condition: Expr,
    authorization: Optional[Expr] = None,
    covers: Sequence[str] = (),
) -> ExceptionSpec:
    return ExceptionSpec(
        id=exception_id,
        condition=condition,
        authorization=authorization,
        covers_rule_ids=tuple(covers),
        evidence=EV,
    )


def fact(fact_id: str, expr: Expr) -> Fact:
    return Fact(id=fact_id, expr=with_evidence(expr, fact_id), evidence=(
        EvidenceRef(item_id=fact_id, span=SourceSpan(start=0, end=1)),
    ))


# ------------------------------------------------------------- expectations


ALL_CHECKS = (
    "background",
    "target_active",
    "internal_consistent",
    "target_internal_consistent",
    "counterexample",
    "conflict",
    "permission_conflict",
    "internal_entails_target",
    "content_stricter",
    "target_scope_subset",
    "internal_scope_subset",
)


def checks(
    background: str = "sat",
    target_active: str = "sat",
    internal_consistent: str = "sat",
    target_internal_consistent: str = "sat",
    counterexample: str = "sat",
    conflict: str = "unsat",
    permission_conflict: str = "unsat",
    internal_entails_target: str = "skip",
    content_stricter: str = "skip",
    target_scope_subset: str = "skip",
    internal_scope_subset: str = "skip",
) -> Dict[str, str]:
    """The expected status of every named check."""
    return {
        "background": background,
        "target_active": target_active,
        "internal_consistent": internal_consistent,
        "target_internal_consistent": target_internal_consistent,
        "counterexample": counterexample,
        "conflict": conflict,
        "permission_conflict": permission_conflict,
        "internal_entails_target": internal_entails_target,
        "content_stricter": content_stricter,
        "target_scope_subset": target_scope_subset,
        "internal_scope_subset": internal_scope_subset,
    }


@dataclass(frozen=True)
class Expect:
    """The hand derived expectation of one query."""

    disposition: str
    applicability: str = "unknown"
    checks: Mapping[str, str] = field(default_factory=dict)
    background_complete: bool = False
    missing_facts: Tuple[str, ...] = ()


@dataclass(frozen=True)
class M4Query:
    """One frozen gold query."""

    id: str
    category: str
    title: str
    target: Norm
    rules: Tuple[Norm, ...] = ()
    facts: Tuple[Fact, ...] = ()
    expect: Expect = field(default_factory=lambda: Expect(disposition="unknown"))
    shared: bool = False
    reasoning: str = ""
    lean_exclusion: str = ""
    options: dict = field(default_factory=dict)

    def solver_query(self) -> SolverQuery:
        table = collect_slots((self.target, *self.rules), self.facts)
        default_bounds = {
            key: (0, 10) if key in table.rational_slots else (0, 40)
            for key in table.nums if key not in table.enum_domains
        }
        # 逐查询覆盖数值槽边界 (时间点槽需要靠近被比较的日期才有意义)
        default_bounds.update(self.options.get("numeric_bounds") or {})
        bounds = ModelBounds(numeric_bounds=default_bounds)
        options = {
            "slice_complete": True,
            "aligned_model_slots": ("p",),
            "rational_scales": {key: 1 for key in table.rational_slots},
            **{k: v for k, v in self.options.items() if k != "numeric_bounds"},
        }
        return SolverQuery(
            query_id=self.id, target=self.target, rules=self.rules, facts=self.facts,
            snapshot=SNAPSHOT, bounds=bounds, background_complete=self.expect.background_complete,
            missing_facts=self.expect.missing_facts, **options,
        )


def ACT(symbol_id: str) -> Expr:
    """The action of the purchase project p."""
    return A(symbol_id, V("p"))


Q01 = M4Query(
    id="M4Q01",
    category="covered",
    title="外规与内规同门槛同动作：内规蕴含外规要求",
    target=norm("E01", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
                condition=le(AMT(V("p")), N(5)), side=Side.EXTERNAL),
    rules=(norm("I01", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
                condition=le(AMT(V("p")), N(5))),),
    expect=Expect(
        disposition="covered_in_model",
        applicability="applicable",
        checks=checks(counterexample="unsat", internal_entails_target="unsat",
                      content_stricter="unsat", target_scope_subset="unsat",
                      internal_scope_subset="unsat"),
    ),
    shared=True,
    reasoning=(
        "A = 金额<=5; I = (金额<=5 -> 总经理批准)。反例问句要求金额<=5 且未批准;"
        "内规在该范围内强制批准, 故无解 -> 覆盖。内规的激活条件与外规相同, 内容也相同,"
        "因此既不更严也无遗漏 -> covered_in_model。"
    ),
)

Q02 = M4Query(
    id="M4Q02",
    category="covered",
    title="同义概念经背景等价式覆盖：批准 与 签批 等价",
    target=norm("E02", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
                condition=le(AMT(V("p")), N(5)), side=Side.EXTERNAL),
    rules=(norm("I02", Modality.OBLIGATION, ACT("C_GM_SIGNOFF"),
                condition=le(AMT(V("p")), N(5))),),
    facts=(fact("F_SYN_GM", and_(
        implies(ACT("C_APPROVED_BY_GM"), ACT("C_GM_SIGNOFF")),
        implies(ACT("C_GM_SIGNOFF"), ACT("C_APPROVED_BY_GM")),
    )),),
    expect=Expect(
        disposition="covered_in_model",
        applicability="applicable",
        checks=checks(counterexample="unsat"),
    ),
    shared=True,
    reasoning=(
        "背景给出 批准 <=> 签批。内规在 金额<=5 范围内要求 签批, 由等价式可得 批准,"
        "故反例问句无解 -> 覆盖。内规的动作概念不同, 不构成同动作匹配, 强度检查不适用。"
    ),
)

Q03 = M4Query(
    id="M4Q03",
    category="gap",
    title="内规完全缺失：外规要求无任何内规承接",
    target=norm("E03", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
                condition=le(AMT(V("p")), N(5)), side=Side.EXTERNAL),
    expect=Expect(
        disposition="model_gap",
        applicability="applicable",
        checks=checks(counterexample="sat"),
    ),
    shared=True,
    reasoning=("I 为空, 反例问句只需 金额<=5 且未批准, 有解 -> 缺口。背景与内规自身均无矛盾。"),
)
Q04 = M4Query(
    id="M4Q04",
    category="gap_threshold",
    title="阈值收紧方向(内规门槛更高)：外规 5 万, 内规 3 万",
    target=norm("E04", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
                condition=le(AMT(V("p")), N(5)), side=Side.EXTERNAL),
    rules=(norm("I04", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
                condition=le(AMT(V("p")), N(3))),),
    expect=Expect(
        disposition="model_gap",
        applicability="applicable",
        checks=checks(counterexample="sat", internal_entails_target="unsat",
                      content_stricter="unsat", target_scope_subset="sat",
                      internal_scope_subset="unsat"),
    ),
    shared=True,
    reasoning=(
        "内规只在 金额<=3 时要求批准; 金额=4 时外规适用而内规不适用, 存在未批准的模型"
        "-> 缺口。内规激活条件不蕴含外规激活条件(target_scope_subset 有解), 内容相同,"
        "内规并非更严 -> model_gap。"
    ),
)

Q05 = M4Query(
    id="M4Q05",
    category="strengthened",
    title="内规附加额外义务：除批准外还要求备案",
    target=norm("E05", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
                condition=le(AMT(V("p")), N(5)), side=Side.EXTERNAL),
    rules=(norm("I05", Modality.OBLIGATION,
                and_(ACT("C_APPROVED_BY_GM"), ACT("C_FILING_DONE")),
                condition=le(AMT(V("p")), N(5))),),
    expect=Expect(
        disposition="strengthened_in_model",
        applicability="applicable",
        checks=checks(counterexample="unsat", internal_entails_target="unsat",
                      content_stricter="sat", target_scope_subset="unsat",
                      internal_scope_subset="unsat"),
    ),
    shared=True,
    reasoning=(
        "内规要求 批准 且 备案, 外规只要求 批准。内规蕴含外规(反例无解), 但满足外规要求"
        "(批准) 仍可能不满足内规(备案 为假) -> content_stricter 有解 -> 内规更严 ->"
        "strengthened_in_model。"
    ),
)

Q06 = M4Query(
    id="M4Q06",
    category="strengthened",
    title="阈值加严方向(内规门槛更低)：外规 5 万, 内规 10 万",
    target=norm("E06", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
                condition=le(AMT(V("p")), N(5)), side=Side.EXTERNAL),
    rules=(norm("I06", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
                condition=le(AMT(V("p")), N(10))),),
    expect=Expect(
        disposition="strengthened_in_model",
        applicability="applicable",
        checks=checks(counterexample="unsat", internal_entails_target="unsat",
                      content_stricter="unsat", target_scope_subset="unsat",
                      internal_scope_subset="sat"),
    ),
    shared=True,
    reasoning=(
        "内规在 金额<=10 时要求批准, 覆盖了外规的 金额<=5 且范围更宽。反例无解 -> 覆盖;"
        "内规在外规不适用处仍要求批准(internal_scope_subset 有解) -> 内规更严 ->"
        "strengthened_in_model。"
    ),
)

Q07 = M4Query(
    id="M4Q07",
    category="threshold_boundary",
    title="闭开边界：外规 金额<=5, 内规 金额<5, 边界值 5 落空",
    target=norm("E07", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
                condition=le(AMT(V("p")), N(5)), side=Side.EXTERNAL),
    rules=(norm("I07", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
                condition=lt(AMT(V("p")), N(5))),),
    expect=Expect(
        disposition="model_gap",
        applicability="applicable",
        checks=checks(counterexample="sat", internal_entails_target="unsat",
                      content_stricter="unsat", target_scope_subset="sat",
                      internal_scope_subset="unsat"),
    ),
    shared=True,
    reasoning=(
        "金额=5 时外规闭区间适用而内规开区间不适用, 内规不强制批准 -> 反例有解 -> 缺口。"
        "边界值必须落在枚举域内, 故金额上界取 10。"
    ),
)
Q08 = M4Query(
    id="M4Q08",
    category="threshold_boundary",
    title="时限边界：外规 办理时限<=30 天, 内规 <30 天",
    target=norm("E08", Modality.OBLIGATION, ACT("C_PUBLICITY_DONE"),
                condition=le(DYS(V("p")), N(30, DAYS)), side=Side.EXTERNAL),
    rules=(norm("I08", Modality.OBLIGATION, ACT("C_PUBLICITY_DONE"),
                condition=lt(DYS(V("p")), N(30, DAYS))),),
    expect=Expect(
        disposition="model_gap",
        applicability="applicable",
        checks=checks(counterexample="sat", internal_entails_target="unsat",
                      content_stricter="unsat", target_scope_subset="sat",
                      internal_scope_subset="unsat"),
    ),
    shared=True,
    reasoning=(
        "办理时限=30 天时外规闭区间适用而内规开区间不适用 -> 反例有解 -> 缺口。"
    ),
)

Q09 = M4Query(
    id="M4Q09",
    category="obligation_vs_prohibition",
    title="义务 vs 禁止：外规禁止单一来源, 内规反而要求单一来源",
    target=norm("E09", Modality.PROHIBITION, ACT("C_SINGLE_SOURCE"),
                condition=ge(AMT(V("p")), N(8)), side=Side.EXTERNAL),
    rules=(norm("I09", Modality.OBLIGATION, ACT("C_SINGLE_SOURCE"),
                condition=ge(AMT(V("p")), N(8))),),
    expect=Expect(
        disposition="explicit_conflict_candidate",
        applicability="applicable",
        checks=checks(counterexample="sat", conflict="sat"),
    ),
    shared=True,
    reasoning=(
        "同一动作上内规义务与外规禁止相反。冲突问句 = 外规激活 ∧ 内规激活 ∧ 违反外规要求,"
        "金额=8 时可满足 -> 冲突候选。义务类与禁止类不同, 不构成同动作匹配。"
    ),
)

Q10 = M4Query(
    id="M4Q10",
    category="obligation_vs_prohibition",
    title="义务 vs 禁止：外规要求付款获批, 内规禁止付款获批",
    target=norm("E10", Modality.OBLIGATION, ACT("C_PAYMENT_APPROVED"),
                condition=ge(AMT(V("p")), N(8)), side=Side.EXTERNAL),
    rules=(norm("I10", Modality.PROHIBITION, ACT("C_PAYMENT_APPROVED"),
                condition=ge(AMT(V("p")), N(8))),),
    expect=Expect(
        disposition="explicit_conflict_candidate",
        applicability="applicable",
        checks=checks(counterexample="sat", conflict="sat"),
    ),
    shared=True,
    reasoning=(
        "内规禁止 外规要求的 付款获批。冲突问句 = 金额>=8 ∧ 内规激活 ∧ 未付款获批,"
        "内规恰好强制未付款获批 -> 有解 -> 冲突候选。"
    ),
)

Q11 = M4Query(
    id="M4Q11",
    category="obligation_vs_prohibition",
    title="禁止区间不相交：外规 金额>=8 要求付款获批, 内规 金额<=3 禁止付款获批",
    target=norm("E11", Modality.OBLIGATION, ACT("C_PAYMENT_APPROVED"),
                condition=ge(AMT(V("p")), N(8)), side=Side.EXTERNAL),
    rules=(norm("I11", Modality.PROHIBITION, ACT("C_PAYMENT_APPROVED"),
                condition=le(AMT(V("p")), N(3))),),
    expect=Expect(
        disposition="model_gap",
        applicability="applicable",
        checks=checks(counterexample="sat", conflict="unsat"),
    ),
    shared=True,
    reasoning=(
        "冲突问句要求 金额>=8 与 金额<=3 同时成立, 无解 -> 不构成冲突。金额=8 时内规不激活,"
        "付款获批 可为假 -> 反例有解 -> 缺口而非冲突。"
    ),
)
Q12 = M4Query(
    id="M4Q12",
    category="permission_conflict",
    title="许可 vs 禁止(内规内部)：内规既许可又禁止紧急单一来源",
    target=norm("E12", Modality.PROHIBITION, ACT("C_SINGLE_SOURCE"),
                condition=ACT("C_EMERGENCY"), side=Side.EXTERNAL),
    rules=(
        norm("I12", Modality.PERMISSION, ACT("C_SINGLE_SOURCE"),
             condition=ACT("C_EMERGENCY")),
        norm("I13", Modality.PROHIBITION, ACT("C_SINGLE_SOURCE"),
             condition=ACT("C_EMERGENCY")),
    ),
    expect=Expect(
        disposition="explicit_conflict_candidate",
        applicability="applicable",
        checks=checks(counterexample="unsat", permission_conflict="sat",
                      internal_entails_target="unsat", content_stricter="unsat",
                      target_scope_subset="unsat", internal_scope_subset="unsat"),
    ),
    shared=True,
    reasoning=(
        "内规在 紧急情形 下既许可又禁止 单一来源。许可冲突问句 = 许可激活 ∧ 禁止激活,"
        "两者条件相同故有解 -> 冲突候选。反例问句无解(内规禁止项强制单一来源为假),"
        "说明覆盖结论不能掩盖该冲突。"
    ),
)

Q13 = M4Query(
    id="M4Q13",
    category="permission_conflict",
    title="许可 vs 禁止(外规禁止内规许可)：内规许可紧急单一来源",
    target=norm("E13", Modality.PROHIBITION, ACT("C_SINGLE_SOURCE"),
                condition=ACT("C_EMERGENCY"), side=Side.EXTERNAL),
    rules=(norm("I13", Modality.PERMISSION, ACT("C_SINGLE_SOURCE"),
             condition=ACT("C_EMERGENCY")),),
    expect=Expect(
        disposition="explicit_conflict_candidate",
        applicability="applicable",
        checks=checks(counterexample="sat", permission_conflict="sat"),
    ),
    shared=True,
    reasoning=(
        "外规在 紧急情形 禁止 单一来源, 内规却明确许可 单一来源。许可冲突问句要求外规激活、"
        "许可激活且许可内容成立 -> 有解 -> 冲突候选(权限优先待确认)。"
    ),
)

Q14 = M4Query(
    id="M4Q14",
    category="silence_is_not_permission",
    title="沉默非许可：外规授予紧急单一来源许可, 内规完全沉默",
    target=norm("E14", Modality.PERMISSION, ACT("C_SINGLE_SOURCE"),
                condition=ACT("C_EMERGENCY"), side=Side.EXTERNAL),
    expect=Expect(
        disposition="unknown",
        applicability="applicable",
        checks=checks(counterexample="skip", permission_conflict="unsat"),
    ),
    shared=True,
    reasoning=(
        "外规目标是许可, 不主张任何覆盖义务, 故反例检查不适用。内规未提及该行为,"
        "沉默不构成许可也不构成禁止 -> 无冲突线索 -> 结论只能是 unknown。"
    ),
)

Q15 = M4Query(
    id="M4Q15",
    category="silence_is_not_permission",
    title="外规许可被内规禁止限缩：内规禁止紧急单一来源",
    target=norm("E15", Modality.PERMISSION, ACT("C_SINGLE_SOURCE"),
                condition=ACT("C_EMERGENCY"), side=Side.EXTERNAL),
    rules=(norm("I15", Modality.PROHIBITION, ACT("C_SINGLE_SOURCE"),
             condition=ACT("C_EMERGENCY")),),
    expect=Expect(
        disposition="explicit_conflict_candidate",
        applicability="applicable",
        checks=checks(counterexample="skip", permission_conflict="sat"),
    ),
    shared=True,
    options={"protective_permission": True},
    reasoning=(
        "外规在 紧急情形 许可 单一来源, 内规在同一情形禁止之。许可冲突问句 = 外规激活 ∧"
        "禁止激活 -> 有解 -> 保障性许可被内规限缩, 冲突候选。"
    ),
)
Q16 = M4Query(
    id="M4Q16",
    category="exception",
    title="例外授权：授权的例外使外规在授权情形下不激活",
    target=norm(
        "E16", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
        condition=le(AMT(V("p")), N(5)),
        exceptions=(exception("X16", ACT("C_EMERGENCY"), ACT("C_EMERGENCY_APPROVED")),),
        side=Side.EXTERNAL),
    rules=(norm("I16", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
             condition=and_(le(AMT(V("p")), N(5)), not_(ACT("C_EMERGENCY")))),),
    expect=Expect(
        disposition="model_gap",
        applicability="applicable",
        checks=checks(counterexample="sat", internal_entails_target="unsat",
                      content_stricter="unsat", target_scope_subset="sat",
                      internal_scope_subset="unsat"),
    ),
    shared=True,
    reasoning=(
        "外规激活 = (金额<=5) 且 非(紧急 且 紧急已批准)。内规只在 非紧急 时要求批准。"
        "取 紧急 为真且 紧急已批准 为假: 外规仍激活而内规不激活, 未批准的模型存在 -> 缺口。"
    ),
)

Q17 = M4Query(
    id="M4Q17",
    category="exception",
    title="无授权的例外：紧急情形一律免除审批",
    target=norm(
        "E17", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
        condition=le(AMT(V("p")), N(5)),
        exceptions=(exception("X17", ACT("C_EMERGENCY")),),
        side=Side.EXTERNAL),
    rules=(norm("I17", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
             condition=and_(le(AMT(V("p")), N(5)), not_(ACT("C_EMERGENCY")))),),
    expect=Expect(
        disposition="covered_in_model",
        applicability="applicable",
        checks=checks(counterexample="unsat", internal_entails_target="unsat",
                      content_stricter="unsat", target_scope_subset="unsat",
                      internal_scope_subset="unsat"),
    ),
    shared=True,
    reasoning=(
        "例外无授权, 只要 紧急 成立即生效, 外规激活 = (金额<=5) 且 非紧急, 与内规激活条件"
        "完全一致 -> 反例无解 -> 覆盖。与 Q16 对照说明 授权 会改变例外是否生效。"
    ),
)
Q18 = M4Query(
    id="M4Q18",
    category="only_if",
    title="只有 A 才 B：未获批不得付款, 内规以 付款->已批准 表达同一要求",
    target=norm(
        "E18", Modality.PROHIBITION, ACT("C_PAYMENT_MADE"),
        scope=not_(ACT("C_PAYMENT_APPROVED")), side=Side.EXTERNAL),
    rules=(norm("I18", Modality.OBLIGATION, ACT("C_PAYMENT_APPROVED"),
             scope=ACT("C_PAYMENT_MADE")),),
    expect=Expect(
        disposition="covered_in_model",
        applicability="applicable",
        checks=checks(counterexample="unsat"),
    ),
    shared=True,
    reasoning=(
        "只有 已批准 才 付款 等价于 付款 -> 已批准。外规禁止 未获批时付款, 内规义务要求"
        "付款时必须已批准(逆否同解)。反例问句要求 未获批 且 已付款, 与内规义务冲突 ->"
        "无解 -> 覆盖。两者的动作概念不同, 不构成同动作匹配。"
    ),
)

Q19 = M4Query(
    id="M4Q19",
    category="only_if",
    title="只有 A 才 B 未被内规承接：内规只要求公示",
    target=norm(
        "E19", Modality.PROHIBITION, ACT("C_PAYMENT_MADE"),
        scope=not_(ACT("C_PAYMENT_APPROVED")), side=Side.EXTERNAL),
    rules=(norm("I19", Modality.OBLIGATION, ACT("C_PUBLICITY_DONE"),
             scope=ACT("C_PAYMENT_MADE")),),
    expect=Expect(
        disposition="model_gap",
        applicability="applicable",
        checks=checks(counterexample="sat"),
    ),
    shared=True,
    reasoning=("内规只要求公示, 未约束付款是否已获批。取 已付款 且 未获批准 即为反例 -> 缺口。"),
)
Q20 = M4Query(
    id="M4Q20",
    category="disjunction",
    title="析取不拆：外规 批准 或 财务审核 之一, 内规承接其中一项",
    target=norm(
        "E20", Modality.OBLIGATION,
        or_(ACT("C_APPROVED_BY_GM"), ACT("C_APPROVED_BY_FINANCE")),
        condition=le(AMT(V("p")), N(5)), side=Side.EXTERNAL),
    rules=(norm("I20", Modality.OBLIGATION, ACT("C_APPROVED_BY_FINANCE"),
             condition=le(AMT(V("p")), N(5))),),
    expect=Expect(
        disposition="covered_in_model",
        applicability="applicable",
        checks=checks(counterexample="unsat"),
    ),
    shared=True,
    reasoning=(
        "外规结论是析取式, 不得拆成两条义务。内规满足其中一项即满足整个析取结论, 反例无解"
        "-> 覆盖。内规动作与外规的析取结论不同, 不构成同动作匹配。"
    ),
)

Q21 = M4Query(
    id="M4Q21",
    category="disjunction",
    title="析取未承接：外规 批准 或 财务审核 之一, 内规只要求公示",
    target=norm(
        "E21", Modality.OBLIGATION,
        or_(ACT("C_APPROVED_BY_GM"), ACT("C_APPROVED_BY_FINANCE")),
        condition=le(AMT(V("p")), N(5)), side=Side.EXTERNAL),
    rules=(norm("I21", Modality.OBLIGATION, ACT("C_PUBLICITY_DONE"),
             condition=le(AMT(V("p")), N(5))),),
    expect=Expect(
        disposition="model_gap",
        applicability="applicable",
        checks=checks(counterexample="sat"),
    ),
    shared=True,
    reasoning=(
        "内规要求的公示与析取结论无关, 取 金额<=5 且 批准 为假 且 财务审核 为假 即反例 -> 缺口。"
    ),
)

Q22 = M4Query(
    id="M4Q22",
    category="missing_background",
    title="背景不完整：外规在紧急情形不适用, 背景非穷尽 -> 只能是 unknown",
    target=norm(
        "E22", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
        condition=and_(le(AMT(V("p")), N(5)), not_(ACT("C_EMERGENCY"))),
        side=Side.EXTERNAL),
    facts=(fact("F_EMERGENCY", ACT("C_EMERGENCY")),),
    expect=Expect(
        disposition="unknown",
        applicability="unknown",
        checks=checks(target_active="unsat", target_internal_consistent="unsat",
                      counterexample="unsat"),
    ),
    shared=True,
    reasoning=(
        "背景断言 紧急 为真, 故外规的激活条件 (金额<=5 且 非紧急) 在背景内不可满足。"
        "但背景并非穷尽(Doc/02: 世界默认不封闭), 不得据此断定不适用 -> unknown。"
    ),
)

Q23 = M4Query(
    id="M4Q23",
    category="not_applicable",
    title="背景穷尽：外规的激活条件在完整背景内不可满足 -> 不适用",
    target=norm(
        "E23", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
        condition=and_(le(AMT(V("p")), N(5)), not_(ACT("C_EMERGENCY"))),
        side=Side.EXTERNAL),
    facts=(fact("F_EMERGENCY", ACT("C_EMERGENCY")),),
    expect=Expect(
        disposition="not_applicable",
        applicability="not_applicable",
        background_complete=True,
        checks=checks(target_active="unsat", target_internal_consistent="unsat",
                      counterexample="unsat"),
    ),
    shared=True,
    reasoning=(
        "与 Q22 相同, 但背景被声明为穷尽, 故激活条件不可达可判定为不适用。"
    ),
)
Q24 = M4Query(
    id="M4Q24",
    category="missing_background",
    title="背景事实缺失：所需事实不在背景中, 结论只能是 unknown",
    target=norm(
        "E24", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
        condition=and_(le(AMT(V("p")), N(5)), not_(ACT("C_EMERGENCY"))),
        side=Side.EXTERNAL),
    facts=(fact("F_EMERGENCY", ACT("C_EMERGENCY")),),
    expect=Expect(
        disposition="unknown",
        applicability="unknown",
        missing_facts=("F_ORG_FINANCE",),
        checks=checks(target_active="unsat", target_internal_consistent="unsat",
                      counterexample="unsat"),
    ),
    shared=True,
    reasoning=(
        "背景缺少 组织是否设有财务负责人 这一事实, 背景范围不充分, 因此即使外规的激活条件"
        "在现有背景下不可达, 也不能判不适用 -> unknown, 且缺失事实进入未决列表。"
    ),
)

Q25 = M4Query(
    id="M4Q25",
    category="inconsistent",
    title="背景矛盾：同一金额既 >=5 又 <5",
    target=norm(
        "E25", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
        condition=le(AMT(V("p")), N(5)), side=Side.EXTERNAL),
    facts=(fact("F_LO", ge(AMT(V("p")), N(5))),
           fact("F_HI", lt(AMT(V("p")), N(5)))),
    expect=Expect(
        disposition="inconsistent",
        applicability="unknown",
        checks=checks(background="unsat", target_active="unsat",
                      internal_consistent="unsat", target_internal_consistent="unsat",
                      counterexample="unsat", conflict="unsat",
                      permission_conflict="unsat"),
    ),
    shared=True,
    reasoning=("背景自身矛盾, 任何与背景合取的问句都无解 -> inconsistent, 不得判覆盖。"),
)

Q26 = M4Query(
    id="M4Q26",
    category="inconsistent",
    title="局部激活区间内两条内规相抵触，但基线仍有模型",
    target=norm(
        "E26", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
        condition=le(AMT(V("p")), N(5)), side=Side.EXTERNAL),
    rules=(
        norm("I26a", Modality.OBLIGATION, ACT("C_APPROVED_BY_GM"),
             condition=ge(AMT(V("p")), N(5))),
        norm("I26b", Modality.PROHIBITION, ACT("C_APPROVED_BY_GM"),
             condition=ge(AMT(V("p")), N(5))),
    ),
    expect=Expect(
        disposition="model_gap",
        applicability="applicable",
        checks=checks(counterexample="sat", internal_entails_target="unsat",
                      content_stricter="unsat", internal_scope_subset="unsat",
                      target_scope_subset="sat"),
    ),
    shared=True,
    reasoning=(
        "金额小于5时，两条内规均不激活，因此存在未批准的基线模型，也构成外规反例。"
        "金额=5时两条内规强制相反结果，无模型。冲突查询包含全部I，故交叉区间冲突问句无解。"
    ),
)

APPROVE = ACT("C_APPROVED_BY_GM")
REVIEW = ACT("C_APPROVED_BY_FINANCE")
FILE = ACT("C_FILING_DONE")
EMERGENCY = ACT("C_EMERGENCY")
APPROVAL_CARRIER = "C_CARRIER_APPROVAL"
OTHER_CARRIER = "C_CARRIER_PROCUREMENT"

Q27 = M4Query(
    "M4Q27", "T32", "背景强制进入I的冲突区域",
    Q26.target, Q26.rules, (fact("F27", ge(AMT(V("p")), N(5))),),
    Expect("inconsistent", "applicable", checks(
        internal_consistent="unsat", target_internal_consistent="unsat",
        counterexample="unsat", internal_entails_target="unsat", content_stricter="unsat",
        target_scope_subset="unsat", internal_scope_subset="unsat",
    )), True,
    "背景给出金额至少5，两条内规强制批准且不批准。金额=5仍允许外规激活，B∧I无解。",
)
Q28 = M4Query(
    "M4Q28", "T24", "内规排除触发事件",
    norm("E28", Modality.OBLIGATION, APPROVE, scope=EMERGENCY, side=Side.EXTERNAL),
    (norm("I28", Modality.PROHIBITION, EMERGENCY),),
    expect=Expect("unknown", "applicable", checks(
        target_internal_consistent="unsat", counterexample="unsat",
    )), shared=True,
    reasoning="B允许紧急情形，I禁止紧急情形。I自身可满足，但不能据空真核验覆盖或认定外规保证发生紧急情形。",
)
Q29 = M4Query(
    "M4Q29", "T09", "合取只覆盖一个目标",
    norm("E29", Modality.OBLIGATION, and_(APPROVE, REVIEW), side=Side.EXTERNAL),
    (norm("I29", Modality.OBLIGATION, APPROVE),),
    expect=Expect("model_gap", "applicable", checks() | {"atom_0": "unsat", "atom_1": "sat"}),
    shared=True,
    reasoning="批准由内规强制，财务审核仍可为假。两个原子分别覆盖和缺口，总体有反例。",
)
Q30 = M4Query(
    "M4Q30", "T15", "两条内规联合覆盖",
    norm("E30", Modality.OBLIGATION, and_(APPROVE, FILE), side=Side.EXTERNAL),
    (norm("I30a", Modality.OBLIGATION, APPROVE), norm("I30b", Modality.OBLIGATION, FILE)),
    expect=Expect("covered_in_model", "applicable", checks(counterexample="unsat")
                  | {"atom_0": "unsat", "atom_1": "unsat"}),
    shared=True,
    reasoning="两条内规分别强制批准和备案。任一原子均不能为假，合取反例亦无解。",
)
Q31 = M4Query(
    "M4Q31", "T11", "多跳规则共同覆盖",
    norm("E31", Modality.OBLIGATION, FILE, side=Side.EXTERNAL),
    (norm("I31a", Modality.OBLIGATION, APPROVE),
     norm("I31b", Modality.CONSTITUTIVE, FILE, condition=APPROVE)),
    expect=Expect("covered_in_model", "applicable", checks(
        counterexample="unsat", internal_entails_target="unsat", content_stricter="unsat",
        target_scope_subset="unsat", internal_scope_subset="unsat",
    )), shared=True,
    reasoning="审批义务给出批准，构成规则从批准推出备案。两步蕴含后不存在未备案的模型。",
)
Q32 = M4Query(
    "M4Q32", "T22", "必须由指定制度承接",
    norm("E32", Modality.OBLIGATION, APPROVE, side=Side.EXTERNAL, carrier=APPROVAL_CARRIER),
    (norm("I32", Modality.OBLIGATION, APPROVE, carrier=OTHER_CARRIER),),
    expect=Expect("omission_candidate", "applicable", checks(
        counterexample="unsat", internal_entails_target="unsat", content_stricter="unsat",
        target_scope_subset="unsat", internal_scope_subset="unsat",
    )), shared=True, options={"mandatory_transposition": True, "carrier_set_complete": True},
    reasoning="另一个制度在语义上满足审批义务，但已证实必须由指定制度承接且完整制度集中无该载体。",
)
Q33 = M4Query(
    "M4Q33", "T35", "外规直接适用且无重述义务",
    norm("E33", Modality.OBLIGATION, APPROVE, side=Side.EXTERNAL, carrier=APPROVAL_CARRIER),
    (norm("I33", Modality.OBLIGATION, APPROVE, carrier=OTHER_CARRIER),),
    expect=Expect("covered_in_model", "applicable", checks(
        counterexample="unsat", internal_entails_target="unsat", content_stricter="unsat",
        target_scope_subset="unsat", internal_scope_subset="unsat",
    )), shared=True,
    reasoning="模型义务已经满足，缺少指定载体必须转置的依据，不能输出载体遗漏。",
)
Q34 = M4Query(
    "M4Q34", "T23", "允许任意载体承接",
    norm("E34", Modality.OBLIGATION, APPROVE, side=Side.EXTERNAL),
    (norm("I34", Modality.OBLIGATION, APPROVE, carrier=OTHER_CARRIER),),
    expect=Expect("covered_in_model", "applicable", checks(
        counterexample="unsat", internal_entails_target="unsat", content_stricter="unsat",
        target_scope_subset="unsat", internal_scope_subset="unsat",
    )), shared=True, options={"mandatory_transposition": True, "carrier_set_complete": True},
    reasoning="已证实需要承接，但未指定唯一载体。现有内规约束蕴含外规，任意载体条件满足。",
)
Q35 = M4Query(
    "M4Q35", "T34", "切片不足，局部无反例",
    norm("E35", Modality.OBLIGATION, APPROVE, side=Side.EXTERNAL),
    (norm("I35", Modality.OBLIGATION, APPROVE),),
    expect=Expect("unknown", "applicable", checks(
        counterexample="unsat", internal_entails_target="unsat", content_stricter="unsat",
        target_scope_subset="unsat", internal_scope_subset="unsat",
    )), shared=True, options={"slice_complete": False},
    reasoning="给定I可以推出外规义务。切片完整性无证据，可能遗漏独立矛盾或使义务失效的相应优先级条款。",
)
Q36 = M4Query(
    "M4Q36", "T17", "原则性义务缺少明确例外边界",
    norm("E36", Modality.OBLIGATION, APPROVE, side=Side.EXTERNAL, unresolved=("例外范围未明确",)),
    (norm("I36", Modality.OBLIGATION, APPROVE),),
    expect=Expect("unknown", "applicable", checks(
        counterexample="unsat", internal_entails_target="unsat", content_stricter="unsat",
        target_scope_subset="unsat", internal_scope_subset="unsat",
    )), shared=True,
    reasoning="将例外边界留空得到局部模型覆盖；未决语义禁止将其当成整体覆盖。",
)
Q37 = M4Query(
    "M4Q37", "T12", "无关备案义务不能推出审核",
    norm("E37", Modality.OBLIGATION, REVIEW, side=Side.EXTERNAL),
    (norm("I37", Modality.OBLIGATION, FILE),),
    expect=Expect("model_gap", "applicable", checks()), shared=True,
    reasoning="取备案为真而审核为假，满足内规同时违反外规。",
)
Q38 = M4Query(
    "M4Q38", "T28", "明确起算基准下两个时段合计",
    norm("E38", Modality.OBLIGATION, FILE, side=Side.EXTERNAL,
         condition=le(add(DYS(V("p")), N(3, DAYS), type_=DAYS), N(9, DAYS))),
    (norm("I38", Modality.OBLIGATION, FILE, condition=le(DYS(V("p")), N(6, DAYS))),),
    expect=Expect("covered_in_model", "applicable", checks(
        counterexample="unsat", internal_entails_target="unsat", content_stricter="unsat",
        target_scope_subset="unsat", internal_scope_subset="unsat",
    )), shared=True,
    reasoning="同一起算点的两个整数时段，days+3≤9 与 days≤6 代数等价。备案义务完全覆盖。",
)
Q39 = M4Query(
    "M4Q39", "T20", "外规仅授予酌情权限",
    norm("E39", Modality.PERMISSION, ACT("C_SINGLE_SOURCE"), side=Side.EXTERNAL),
    (norm("I39", Modality.PROHIBITION, ACT("C_SINGLE_SOURCE")),),
    expect=Expect("unknown", "applicable", checks(counterexample="skip")), shared=True,
    reasoning="许可不构成覆盖义务。未证实不可收紧的保障权利，因此不能仅凭酌情许可和内规禁止断言冲突。",
)
Q40 = M4Query(
    "M4Q40", "T31", "未对齐的开放实体身份",
    norm("E40", Modality.OBLIGATION, APPROVE, side=Side.EXTERNAL, names=("p", "q"),
         condition=eq(V("p"), V("q"))),
    expect=Expect("unsupported", "unknown"),
    reasoning="没有给出两个不同实体位置的身份域和同一性关系，不能把它们强制等同或不同。",
    lean_exclusion="开放实体身份不属于共享有限片段",
)
Q41 = M4Query(
    "M4Q41", "T30", "优先级来源未决",
    norm("E41", Modality.OBLIGATION, APPROVE, side=Side.EXTERNAL).model_copy(
        update={"priority_refs": ("I41",)}
    ),
    (norm("I41", Modality.OBLIGATION, APPROVE),),
    expect=Expect("unknown", "applicable", checks(
        counterexample="unsat", internal_entails_target="unsat", content_stricter="unsat",
        target_scope_subset="unsat", internal_scope_subset="unsat",
    )), shared=True,
    reasoning="忽略优先级时语义相同。该优先级未由来源核实，不能给出覆盖结论。",
)
Q42 = M4Query(
    "M4Q42", "有限枚举", "审批角色枚举中的非经理角色",
    norm("E42", Modality.OBLIGATION, APPROVE, side=Side.EXTERNAL),
    (norm("I42", Modality.OBLIGATION, APPROVE, condition=eq(ROL(V("p")), ROLE("gm"))),),
    expect=Expect("model_gap", "applicable", checks(
        internal_entails_target="unsat", content_stricter="unsat",
        target_scope_subset="sat", internal_scope_subset="unsat",
    )), shared=True,
    reasoning="枚举含 finance 和 director，取其中之一且未审批，外规适用而内规不适用。",
)
Q43 = M4Query(
    "M4Q43", "精确分数", "整数表达式约束给出半单位反例",
    norm("E43", Modality.OBLIGATION, APPROVE, side=Side.EXTERNAL,
         condition=and_(gt(AMT(V("p")), N(0)), lt(AMT(V("p")), N(1)))),
    expect=Expect("model_gap", "applicable", checks()), shared=True,
    options={"rational_scales": {"app:C_AMOUNT(var:p)": 2}},
    reasoning="格距为1/2。开区间(0,1)仅含1/2，令批准为假即构成反例。",
)
Q44 = M4Query(
    "M4Q44", "T10", "重叠更严，另一个外规原子缺口",
    norm("E44", Modality.OBLIGATION, and_(APPROVE, REVIEW), side=Side.EXTERNAL),
    (norm("I44", Modality.OBLIGATION, and_(APPROVE, FILE)),),
    expect=Expect("model_gap", "applicable", checks() | {"atom_0": "unsat", "atom_1": "sat"}),
    shared=True,
    reasoning="两侧都要求批准。内规要求备案，仍允许财务审核为假。额外备案无法替代审核。",
)
Q45 = M4Query(
    "M4Q45", "T08", "额外独立规定不改变覆盖",
    norm("E45", Modality.OBLIGATION, APPROVE, side=Side.EXTERNAL),
    (norm("I45a", Modality.OBLIGATION, APPROVE), norm("I45b", Modality.OBLIGATION, FILE)),
    expect=Expect("covered_in_model", "applicable", checks(
        counterexample="unsat", internal_entails_target="unsat", content_stricter="unsat",
        target_scope_subset="unsat", internal_scope_subset="unsat",
    )), shared=True,
    reasoning="两条义务可以同时成立。审批义务单独支持覆盖，备案与目标无交互。",
)
Q46 = M4Query(
    "M4Q46", "T13", "线性算术下阈值方向保持",
    norm("E46", Modality.OBLIGATION, REVIEW, side=Side.EXTERNAL,
         condition=le(mul_const(DYS(V("p")), 2, type_=DAYS), N(12, DAYS))),
    (norm("I46", Modality.OBLIGATION, REVIEW, condition=lt(DYS(V("p")), N(6, DAYS))),),
    expect=Expect("model_gap", "applicable", checks(
        internal_entails_target="unsat", content_stricter="unsat",
        target_scope_subset="sat", internal_scope_subset="unsat",
    )), shared=True,
    reasoning="办理时限6天时，2×6≤12，外规适用。内规的开区间不覆盖6天。",
)

Q47 = M4Query(
    "M4Q47", "时间点", "时间点之差给出时限天数",
    norm("E47", Modality.OBLIGATION, APPROVE, side=Side.EXTERNAL,
         condition=le(DIFF(ATP(V("p")), REC(V("p"))), D(30))),
    (norm("I47", Modality.OBLIGATION, REVIEW,
          condition=le(DIFF(ATP(V("p")), REC(V("p"))), D(15))),),
    expect=Expect("model_gap", "applicable", checks()),
    shared=True,
    options={"numeric_bounds": {"app:C_APPROVED_AT(var:p)": (0, 10), "app:C_RECEIVED(var:p)": (0, 10)}},
    reasoning=(
        "外规要求受理后30天内完成审批, 内规只要求受理后15天内完成财务审核。"
        "时间点之差在统一编码下是整日时长, 差值0同时满足两侧条件。"
        "协议把内部规则的结论当作背景假设, 反例问句 = 内部结论 ∧ 外规激活 ∧ 未审批, "
        "取差值0且审批为假即得反例, 故是模型缺口; 内规要求的动作与外规不同, "
        "没有匹配规则, 蕴含/更严/范围子集问句记为 skip。"
    ),
)
Q48 = M4Query(
    "M4Q48", "时间点", "独立时间点字面量给出截止日",
    norm("E48", Modality.OBLIGATION, APPROVE, side=Side.EXTERNAL,
         condition=le(ATP(V("p")), TPLIT("2026-01-31"))),
    (norm("I48", Modality.OBLIGATION, REVIEW,
          condition=le(ATP(V("p")), TPLIT("2026-01-15"))),),
    expect=Expect("model_gap", "applicable", checks()),
    shared=True,
    options={"numeric_bounds": {"app:C_APPROVED_AT(var:p)": (20400, 20500)}},
    reasoning=(
        "外规要求审批完成日不晚于2026-01-31, 该日期是独立的时间点字面量, "
        "两端用同一编码 (自1970-01-01起的整数天)。内规要求完成日不晚于2026-01-15 "
        "且只要求财务审核。取完成日20400日 (2025-12-09) 同时满足两侧条件, "
        "内部结论成立而审批为假, 反例问句有解, 故是模型缺口。"
    ),
)

Q49 = M4Query(
    "M4Q49", "时间点", "时限条件一致时覆盖成立",
    norm("E49", Modality.OBLIGATION, APPROVE, side=Side.EXTERNAL,
         condition=le(DIFF(ATP(V("p")), REC(V("p"))), D(30))),
    (norm("I49", Modality.OBLIGATION, APPROVE,
          condition=le(DIFF(ATP(V("p")), REC(V("p"))), D(30))),),
    expect=Expect("covered_in_model", "applicable", checks(
        counterexample="unsat", internal_entails_target="unsat", content_stricter="unsat",
        target_scope_subset="unsat", internal_scope_subset="unsat",
    )), shared=True,
    options={"numeric_bounds": {"app:C_APPROVED_AT(var:p)": (0, 10), "app:C_RECEIVED(var:p)": (0, 10)}},
    reasoning=(
        "内外规的受理-审批时限条件完全相同, 内规激活即强制审批, 反例问句无解, 覆盖成立。"
    ),
)

GOLD_QUERIES = (
    Q01, Q02, Q03, Q04, Q05, Q06, Q07, Q08, Q09, Q10, Q11, Q12, Q13,
    Q14, Q15, Q16, Q17, Q18, Q19, Q20, Q21, Q22, Q23, Q24, Q25, Q26,
    Q27, Q28, Q29, Q30, Q31, Q32, Q33, Q34, Q35, Q36, Q37, Q38, Q39,
    Q40, Q41, Q42, Q43, Q44, Q45, Q46, Q47, Q48, Q49,
)
