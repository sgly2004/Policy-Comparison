"""M5 合成测试矩阵 T01-T35 (Issue #6 / M5-02).

每类至少 2 个变体, 期望结果由人工冻结, 不得由被测程序生成。
每条查询给出: 外规目标、内规集合、背景事实、人工期望的 disposition /
solver_status, 以及该变体考察的现象。

判据来自 Doc/02 的 compare 协议与 Doc/03 的矩阵定义。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

from policy_comparison.builder import and_, apply, eq, gt, implies, le, lt, lit, not_, or_, var
from policy_comparison.schemas import (
    Binder,
    Carrier,
    Concept,
    ConceptKind,
    EvidenceRef,
    ExprTypeKind,
    Fact,
    InterpretationStatus,
    Modality,
    Norm,
    ParamSpec,
    Side,
    Signature,
    SourceSpan,
    Unresolved,
    ValueType,
)
from policy_comparison.evaluation.runner import QuerySpec

BOOL = ValueType(kind=ExprTypeKind.BOOL)
FEN = ValueType(kind=ExprTypeKind.RATIONAL, unit="fen")
ENTITY = ValueType(kind=ExprTypeKind.ENTITY_TYPE)

EV = EvidenceRef(item_id="M5", span=SourceSpan(start=0, end=1))


def concept(cid, name, kind=ConceptKind.PREDICATE, params=(), returns=BOOL):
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
    concept("C_PURCHASE", "采购项目", ConceptKind.ENTITY_TYPE, (("p", ENTITY),)),
    concept("C_LARGE_PURCHASE", "大型采购项目", ConceptKind.ENTITY_TYPE, (("p", ENTITY),)),
    concept("C_AMOUNT", "采购金额", ConceptKind.ATTRIBUTE, (("p", ENTITY),), FEN),
    concept("C_APPROVED_BY_GM", "经分管总经理批准", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_GM_SIGNOFF", "总经理签批", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_APPROVED_BY_FINANCE", "经财务负责人审核", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_DEPT_APPROVED", "经部门负责人批准", ConceptKind.ACTION, (("p", ENTITY),)),
    # "经董事会批准" 只有一个业务概念, 因此只保留一个 id。
    # 此前同一个概念同时挂在 C_BOARD_APPROVED 与 C_APPROVED_BY_BOARD 两个 id
    # 上 (同名同义同签名), 后果是: 文本渲染后两条规则字面完全一样、无法区分,
    # 符号对齐时两个 gold id 还会塌缩到同一个自动概念。
    # T02-2 / T26-1 / T26-2 原先用 C_BOARD_APPROVED, 现统一改用本 id。
    concept("C_APPROVED_BY_BOARD", "经董事会批准", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_TENDERED", "采用公开招标", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_OPEN_TENDER", "公开招标方式", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_SINGLE_SOURCE", "采用单一来源采购", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_OTHER_BID", "其他招标方式", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_ANY_BID", "任何招标方式", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_BUDGET_ALLOCATED", "预算已下达", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_PAYMENT_APPROVED", "付款已批准", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_PAYMENT_MADE", "已对外付款", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_PERMISSION_GRANTED", "已获许可", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_BLACKLISTED", "列入黑名单", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_EMERGENCY", "紧急采购情形", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_EMERGENCY_APPROVED", "紧急采购已获批准", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_ORG_ROLE_EXISTS", "设有财务负责人"),
    concept("C_FILING_PROCUREMENT", "合同备案登记", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_FILING_PERSONNEL", "人事档案备案", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_PUBLICITY_DONE", "完成内部公示", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_AUDIT_DONE", "完成事后审计复核", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_CARRIER_NAMED", "指定由审批管理办法承接", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_ANY_CARRIER", "任意合规载体承接", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_FUNDING_SECURED", "资金来源已落实", ConceptKind.ACTION, (("p", ENTITY),)),
)


def A(symbol, *args):
    return apply(symbol, list(args), BOOL, [EV])


def AMT(*args):
    return apply("C_AMOUNT", list(args), FEN, [EV])


def V(name, type_=ENTITY):
    return var(name, type_, [EV])


def N(value, unit="fen"):
    return lit(value, ValueType(kind=ExprTypeKind.RATIONAL, unit=unit), [EV])


def binders(*names):
    return tuple(Binder(name=n, type=ENTITY, concept_id="C_PURCHASE", evidence=(EV,)) for n in names)


def norm(
    rid,
    modality,
    consequent,
    condition=None,
    scope=None,
    side=Side.INTERNAL,
    names=("p",),
    unresolved=(),
    carrier=None,
    priority_refs=(),
    exceptions=(),
):
    """构造一条规范。未决项用字符串给出, 会被转成 Unresolved 对象。"""
    unresolved_objs = tuple(
        Unresolved(id=f"U{i + 1}", reason=str(u)) for i, u in enumerate(unresolved)
    )
    return Norm(
        rule_id=rid,
        item_ids=(rid,),
        side=side,
        modality=modality,
        binders=binders(*names),
        scope=scope,
        condition=condition,
        consequent=consequent,
        exceptions=tuple(exceptions),
        carrier=Carrier(concept_id=carrier, item_ids=(rid,), evidence=(EV,)) if carrier else None,
        priority_refs=tuple(priority_refs),
        unresolved=unresolved_objs,
        interpretation_status=(
            InterpretationStatus.VALIDATED if not unresolved_objs else InterpretationStatus.CANDIDATE
        ),
        evidence=(EV,),
    )


def fact(fid, expr):
    return Fact(id=fid, expr=expr)


def spec(
    qid,
    tcode,
    title,
    target,
    internals=(),
    facts=(),
    expected_disposition="model_gap",
    expected_status="sat",
    notes="",
    unresolved=(),
):
    return QuerySpec(
        id=qid,
        t_code=tcode,
        title=title,
        target=target,
        rules=tuple(internals),
        facts=tuple(facts),
        expected={
            "disposition": expected_disposition,
            "solver_status": expected_status,
        },
        notes=notes,
        unresolved=tuple(unresolved),
    )


# ---------------------------------------------------------------- 概念关系事实

F_SYN_GM = fact("F_SYN_GM", eq(A("C_APPROVED_BY_GM", V("p")), A("C_GM_SIGNOFF", V("p"))))
F_SYN_TENDER = fact("F_SYN_TENDER", eq(A("C_TENDERED", V("p")), A("C_OPEN_TENDER", V("p"))))
F_SUBCLASS = fact(
    "F_SUBCLASS",
    implies(A("C_SCOPE_LARGE", V("p")), A("C_SCOPE_PURCHASE", V("p"))),
)
F_DISJOINT = fact(
    "F_DISJOINT",
    not_(and_(A("C_TENDERED", V("p")), A("C_SINGLE_SOURCE", V("p")))),
)
F_ROLE_ABSENT = fact("F_ROLE_ABSENT", not_(A("C_ORG_ROLE_EXISTS")))
F_ROLE_PRESENT = fact("F_ROLE_PRESENT", A("C_ORG_ROLE_EXISTS"))
F_B_CONTRADICTION = fact(
    "F_B_CONTRADICTION",
    and_(A("C_ANY_BID", V("p")), not_(A("C_ANY_BID", V("p")))),
)

E = Side.EXTERNAL
I = Side.INTERNAL
OBL = Modality.OBLIGATION
PRO = Modality.PROHIBITION
PER = Modality.PERMISSION
CON = Modality.CONSTITUTIVE

MATRIX: list[QuerySpec] = []


# ---------------------------------------------------------------- 追加概念

DAY = ValueType(kind=ExprTypeKind.DURATION, unit="day")
UNKNOWN_TYPE = ValueType(kind=ExprTypeKind.UNKNOWN)

CONCEPTS = CONCEPTS + (
    concept("C_SCOPE_PURCHASE", "属于采购项目", ConceptKind.PREDICATE, (("p", ENTITY),)),
    concept("C_SCOPE_LARGE", "属于大型采购项目", ConceptKind.PREDICATE, (("p", ENTITY),)),
    concept("C_FILING_ASSET", "资产备案登记", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_DEADLINE", "报送时限", ConceptKind.ATTRIBUTE, (("p", ENTITY),), DAY),
)


def DL(*args):
    return apply("C_DEADLINE", list(args), DAY, [EV])



# ================================================================ T01-T18

MATRIX += [
    # T01 同义概念
    spec("T01-1", "T01", "同义概念: 总经理审批 == 总经理签批",
         target=norm("T01-1-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E),
         internals=[norm("T01-1-I", OBL, A("C_GM_SIGNOFF", V("p")))],
         facts=[F_SYN_GM],
         expected_disposition="covered_in_model", expected_status="unsat",
         notes="背景事实给出同义公理, 内规蕴含外规要求"),
    spec("T01-2", "T01", "同义概念: 公开招标 == 公开招标方式",
         target=norm("T01-2-E", OBL, A("C_TENDERED", V("p")), side=E),
         internals=[norm("T01-2-I", OBL, A("C_OPEN_TENDER", V("p")))],
         facts=[F_SYN_TENDER],
         expected_disposition="covered_in_model", expected_status="unsat"),

    # T02 近义非等价
    spec("T02-1", "T02", "近义非等价: 总经理批准 vs 部门负责人批准",
         target=norm("T02-1-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E),
         internals=[norm("T02-1-I", OBL, A("C_DEPT_APPROVED", V("p")))],
         expected_disposition="model_gap", expected_status="sat",
         notes="无同义公理, 不得默认近似即等价"),
    spec("T02-2", "T02", "近义非等价: 财务审核 vs 董事会批准",
         target=norm("T02-2-E", OBL, A("C_APPROVED_BY_FINANCE", V("p")), side=E),
         internals=[norm("T02-2-I", OBL, A("C_APPROVED_BY_BOARD", V("p")))],
         expected_disposition="model_gap", expected_status="sat"),

    # T03 同名多义
    spec("T03-1", "T03", "同名多义: 合同备案 vs 人事档案备案",
         target=norm("T03-1-E", OBL, A("C_FILING_PROCUREMENT", V("p")), side=E),
         internals=[norm("T03-1-I", OBL, A("C_FILING_PERSONNEL", V("p")))],
         expected_disposition="model_gap", expected_status="sat",
         notes="同名不同义, 不得按字面归并"),
    spec("T03-2", "T03", "同名多义: 合同备案 vs 资产备案",
         target=norm("T03-2-E", OBL, A("C_FILING_PROCUREMENT", V("p")), side=E),
         internals=[norm("T03-2-I", OBL, A("C_FILING_ASSET", V("p")))],
         expected_disposition="model_gap", expected_status="sat"),

    # T04 子类约束传播
    spec("T04-1", "T04", "子类传播: 目标与内规同为大型采购",
         target=norm("T04-1-E", OBL, A("C_APPROVED_BY_GM", V("p")),
                     scope=A("C_SCOPE_LARGE", V("p")), side=E),
         internals=[norm("T04-1-I", OBL, A("C_APPROVED_BY_GM", V("p")),
                         scope=A("C_SCOPE_LARGE", V("p")))],
         facts=[F_SUBCLASS],
         expected_disposition="covered_in_model", expected_status="unsat"),
    spec("T04-2", "T04", "子类传播: 内规只覆盖大型采购, 外规覆盖全部采购",
         target=norm("T04-2-E", OBL, A("C_APPROVED_BY_GM", V("p")),
                     scope=A("C_SCOPE_PURCHASE", V("p")), side=E),
         internals=[norm("T04-2-I", OBL, A("C_APPROVED_BY_GM", V("p")),
                         scope=A("C_SCOPE_LARGE", V("p")))],
         facts=[F_SUBCLASS],
         expected_disposition="model_gap", expected_status="sat",
         notes="子类公理只从子类推出父类, 不能反推"),

    # T05 业务领域互斥
    spec("T05-1", "T05", "业务互斥: 公开招标与单一来源互斥且内规已禁止招标",
         target=norm("T05-1-E", OBL, A("C_SINGLE_SOURCE", V("p")), side=E),
         internals=[norm("T05-1-I1", OBL, A("C_SINGLE_SOURCE", V("p"))),
                    norm("T05-1-I2", PRO, A("C_TENDERED", V("p")))],
         facts=[F_DISJOINT],
         expected_disposition="covered_in_model", expected_status="unsat"),
    spec("T05-2", "T05", "业务互斥已知但未覆盖: 外规禁止招标, 内规只禁止单一来源",
         target=norm("T05-2-E", PRO, A("C_TENDERED", V("p")), side=E),
         internals=[norm("T05-2-I", PRO, A("C_SINGLE_SOURCE", V("p")))],
         facts=[F_DISJOINT],
         expected_disposition="model_gap", expected_status="sat",
         notes="互斥公理不等于等价, 内规仍未禁止招标"),

    # T06 组织角色不存在 (有证据)
    spec("T06-1", "T06", "组织事实: 角色不存在证据, 目标因此不适用",
         target=norm("T06-1-E", OBL, A("C_APPROVED_BY_FINANCE", V("p")),
                     condition=A("C_ORG_ROLE_EXISTS"), side=E),
         internals=[norm("T06-1-I", OBL, A("C_APPROVED_BY_FINANCE", V("p")))],
         facts=[F_ROLE_ABSENT],
         expected_disposition="not_applicable", expected_status="unsat"),
    spec("T06-2", "T06", "组织事实: 角色不存在证据出现在作用域上",
         target=norm("T06-2-E", OBL, A("C_APPROVED_BY_FINANCE", V("p")),
                     scope=A("C_ORG_ROLE_EXISTS"), side=E),
         internals=[norm("T06-2-I", OBL, A("C_APPROVED_BY_FINANCE", V("p")))],
         facts=[F_ROLE_ABSENT],
         expected_disposition="not_applicable", expected_status="unsat"),

    # T07 组织事实未知
    spec("T07-1", "T07", "组织事实未知: 条件相同, 覆盖结论不变",
         target=norm("T07-1-E", OBL, A("C_APPROVED_BY_FINANCE", V("p")),
                     condition=A("C_ORG_ROLE_EXISTS"), side=E),
         internals=[norm("T07-1-I", OBL, A("C_APPROVED_BY_FINANCE", V("p")),
                         condition=A("C_ORG_ROLE_EXISTS"))],
         expected_disposition="covered_in_model", expected_status="unsat",
         notes="事实未知不等于事实为假, 不得判不适用"),
    spec("T07-2", "T07", "组织事实未知: 内规无条件更强",
         target=norm("T07-2-E", OBL, A("C_APPROVED_BY_FINANCE", V("p")),
                     condition=A("C_ORG_ROLE_EXISTS"), side=E),
         internals=[norm("T07-2-I", OBL, A("C_APPROVED_BY_FINANCE", V("p")))],
         expected_disposition="covered_in_model", expected_status="unsat"),

    # T08 I=A∧C / E=A
    spec("T08-1", "T08", "内规是合取更强, 外规只要求其一",
         target=norm("T08-1-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E),
         internals=[norm("T08-1-I", OBL,
                         and_(A("C_APPROVED_BY_GM", V("p")),
                              A("C_FUNDING_SECURED", V("p"))))],
         expected_disposition="covered_in_model", expected_status="unsat"),
    spec("T08-2", "T08", "内规是合取更强 (预算口径)",
         target=norm("T08-2-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E),
         internals=[norm("T08-2-I", OBL,
                         and_(A("C_APPROVED_BY_GM", V("p")),
                              A("C_BUDGET_ALLOCATED", V("p"))))],
         expected_disposition="covered_in_model", expected_status="unsat"),

    # T09 I=A / E=A∧B
    spec("T09-1", "T09", "内规只覆盖外规一半",
         target=norm("T09-1-E", OBL,
                     and_(A("C_APPROVED_BY_GM", V("p")),
                          A("C_BUDGET_ALLOCATED", V("p"))), side=E),
         internals=[norm("T09-1-I", OBL, A("C_APPROVED_BY_GM", V("p")))],
         expected_disposition="model_gap", expected_status="sat"),
    spec("T09-2", "T09", "内规只覆盖外规一半 (审计口径)",
         target=norm("T09-2-E", OBL,
                     and_(A("C_APPROVED_BY_GM", V("p")),
                          A("C_AUDIT_DONE", V("p"))), side=E),
         internals=[norm("T09-2-I", OBL, A("C_APPROVED_BY_FINANCE", V("p")))],
         expected_disposition="model_gap", expected_status="sat"),

    # T10 I=A∧C / E=A∧B
    spec("T10-1", "T10", "内外规都是合取但第二项不同",
         target=norm("T10-1-E", OBL,
                     and_(A("C_APPROVED_BY_GM", V("p")),
                          A("C_AUDIT_DONE", V("p"))), side=E),
         internals=[norm("T10-1-I", OBL,
                         and_(A("C_APPROVED_BY_GM", V("p")),
                              A("C_BUDGET_ALLOCATED", V("p"))))],
         expected_disposition="model_gap", expected_status="sat"),
    spec("T10-2", "T10", "内外规合取项一致",
         target=norm("T10-2-E", OBL,
                     and_(A("C_APPROVED_BY_GM", V("p")),
                          A("C_FUNDING_SECURED", V("p"))), side=E),
         internals=[norm("T10-2-I", OBL,
                         and_(A("C_APPROVED_BY_GM", V("p")),
                              A("C_FUNDING_SECURED", V("p"))))],
         expected_disposition="covered_in_model", expected_status="unsat"),

    # T11 多跳
    spec("T11-1", "T11", "多跳: 金额门槛 -> 总经理 -> 董事会",
         target=norm("T11-1-E", OBL, A("C_APPROVED_BY_BOARD", V("p")),
                     condition=gt(AMT(V("p")), N(300000000)), side=E),
         internals=[norm("T11-1-I1", OBL, A("C_APPROVED_BY_GM", V("p")),
                         condition=gt(AMT(V("p")), N(300000000))),
                    norm("T11-1-I2", OBL, A("C_APPROVED_BY_BOARD", V("p")),
                         condition=A("C_APPROVED_BY_GM", V("p")))],
         expected_disposition="covered_in_model", expected_status="unsat"),
    spec("T11-2", "T11", "多跳: 金额门槛 -> 财务 -> 审计复核",
         target=norm("T11-2-E", OBL, A("C_AUDIT_DONE", V("p")),
                     condition=gt(AMT(V("p")), N(200000000)), side=E),
         internals=[norm("T11-2-I1", OBL, A("C_APPROVED_BY_FINANCE", V("p")),
                         condition=gt(AMT(V("p")), N(200000000))),
                    norm("T11-2-I2", OBL, A("C_AUDIT_DONE", V("p")),
                         condition=A("C_APPROVED_BY_FINANCE", V("p")))],
         expected_disposition="covered_in_model", expected_status="unsat"),

    # T12 完全无关
    spec("T12-1", "T12", "完全无关: 审批要求 vs 审计复核",
         target=norm("T12-1-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E),
         internals=[norm("T12-1-I", OBL, A("C_AUDIT_DONE", V("p")))],
         expected_disposition="model_gap", expected_status="sat"),
    spec("T12-2", "T12", "完全无关: 付款批准 vs 内部公示",
         target=norm("T12-2-E", OBL, A("C_PAYMENT_APPROVED", V("p")), side=E),
         internals=[norm("T12-2-I", OBL, A("C_PUBLICITY_DONE", V("p")))],
         expected_disposition="model_gap", expected_status="sat"),

    # T13 阈值放宽且闭开边界
    spec("T13-1", "T13", "阈值放宽: 外规 <=200万, 内规 <=100万 (内规覆盖范围更窄)",
         target=norm("T13-1-E", OBL, A("C_APPROVED_BY_GM", V("p")),
                     condition=le(AMT(V("p")), N(200000000)), side=E),
         internals=[norm("T13-1-I", OBL, A("C_APPROVED_BY_GM", V("p")),
                         condition=le(AMT(V("p")), N(100000000)))],
         expected_disposition="model_gap", expected_status="sat",
         notes="内规触发范围更窄, 200万以下的一部分无人要求审批"),
    spec("T13-2", "T13", "闭开边界: 外规 <200万, 内规 <=200万",
         target=norm("T13-2-E", OBL, A("C_APPROVED_BY_GM", V("p")),
                     condition=lt(AMT(V("p")), N(200000000)), side=E),
         internals=[norm("T13-2-I", OBL, A("C_APPROVED_BY_GM", V("p")),
                         condition=le(AMT(V("p")), N(200000000)))],
         expected_disposition="covered_in_model", expected_status="unsat",
         notes="内规更严(闭区间)蕴含外规(开区间)"),

    # T14 阈值加严
    spec("T14-1", "T14", "阈值加严: 外规 <=200万, 内规 <=300万 (内规覆盖范围更大)",
         target=norm("T14-1-E", OBL, A("C_APPROVED_BY_GM", V("p")),
                     condition=le(AMT(V("p")), N(200000000)), side=E),
         internals=[norm("T14-1-I", OBL, A("C_APPROVED_BY_GM", V("p")),
                         condition=le(AMT(V("p")), N(300000000)))],
         expected_disposition="covered_in_model", expected_status="unsat",
         notes="内规触发范围更大, 蕴含外规要求"),
    spec("T14-2", "T14", "边界错位: 外规 <=200万, 内规 <100万 (100万处失守)",
         target=norm("T14-2-E", OBL, A("C_APPROVED_BY_GM", V("p")),
                     condition=le(AMT(V("p")), N(200000000)), side=E),
         internals=[norm("T14-2-I", OBL, A("C_APPROVED_BY_GM", V("p")),
                         condition=lt(AMT(V("p")), N(100000000)))],
         expected_disposition="model_gap", expected_status="sat",
         notes="恰好 100 万时内规不要求审批, 外规要求 -> 存在缺口"),

    # T15 共同内规填补缺口
    spec("T15-1", "T15", "两条内规合力覆盖",
         target=norm("T15-1-E", OBL, A("C_APPROVED_BY_GM", V("p")),
                     condition=gt(AMT(V("p")), N(200000000)), side=E),
         internals=[norm("T15-1-I1", OBL, A("C_DEPT_APPROVED", V("p")),
                         condition=gt(AMT(V("p")), N(200000000))),
                    norm("T15-1-I2", OBL, A("C_APPROVED_BY_GM", V("p")),
                         condition=A("C_DEPT_APPROVED", V("p")))],
         expected_disposition="covered_in_model", expected_status="unsat"),
    spec("T15-2", "T15", "两条内规合力覆盖 (金额区间)",
         target=norm("T15-2-E", OBL, A("C_AUDIT_DONE", V("p")),
                     condition=gt(AMT(V("p")), N(100000000)), side=E),
         internals=[norm("T15-2-I1", OBL, A("C_AUDIT_DONE", V("p")),
                         condition=gt(AMT(V("p")), N(50000000))),
                    norm("T15-2-I2", OBL, A("C_FUNDING_SECURED", V("p")),
                         condition=gt(AMT(V("p")), N(50000000)))],
         expected_disposition="covered_in_model", expected_status="unsat"),

    # T16 例外授权
    spec("T16-1", "T16", "例外: 外规有紧急例外, 内规无条件覆盖",
         target=norm("T16-1-E", OBL, A("C_APPROVED_BY_GM", V("p")),
                     condition=gt(AMT(V("p")), N(200000000)),
                     scope=A("C_SCOPE_PURCHASE", V("p")), side=E),
         internals=[norm("T16-1-I", OBL, A("C_APPROVED_BY_GM", V("p")),
                         condition=gt(AMT(V("p")), N(200000000)))],
         expected_disposition="covered_in_model", expected_status="unsat",
         notes="内规比外规更强时例外不影响覆盖结论"),
    spec("T16-2", "T16", "例外: 外规禁止招标但紧急情况例外",
         target=norm("T16-2-E", PRO, A("C_TENDERED", V("p")),
                     condition=gt(AMT(V("p")), N(200000000)), side=E),
         internals=[norm("T16-2-I", PRO, A("C_TENDERED", V("p")),
                         condition=gt(AMT(V("p")), N(200000000)))],
         expected_disposition="covered_in_model", expected_status="unsat"),

    # T17 原则上且例外未知
    spec("T17-1", "T17", "原则上: 例外边界未定义, 结论只能是 unknown",
         target=norm("T17-1-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E,
                     unresolved=("原则上适用, 例外边界未定义",)),
         internals=[norm("T17-1-I", OBL, A("C_APPROVED_BY_GM", V("p")))],
         expected_disposition="unknown", expected_status="unsat",
         notes="覆盖结论依赖未定义的例外边界"),
    spec("T17-2", "T17", "原则上: 禁止类条款例外未知",
         target=norm("T17-2-E", PRO, A("C_SINGLE_SOURCE", V("p")), side=E,
                     unresolved=("原则上禁止单一来源, 例外授权范围未定义",)),
         internals=[norm("T17-2-I", PRO, A("C_SINGLE_SOURCE", V("p")))],
         expected_disposition="unknown", expected_status="unsat"),

    # T18 许可不等于义务
    spec("T18-1", "T18", "内规只有许可, 外规要求义务",
         target=norm("T18-1-E", OBL, A("C_PAYMENT_APPROVED", V("p")), side=E),
         internals=[norm("T18-1-I", PER, A("C_PAYMENT_APPROVED", V("p")))],
         expected_disposition="model_gap", expected_status="sat",
         notes="许可不产生义务, 不得当作覆盖"),
    spec("T18-2", "T18", "内规只有许可, 外规要求事后复核",
         target=norm("T18-2-E", OBL, A("C_AUDIT_DONE", V("p")), side=E),
         internals=[norm("T18-2-I", PER, A("C_AUDIT_DONE", V("p")))],
         expected_disposition="model_gap", expected_status="sat"),
]

# ================================================================ T19-T35

MATRIX += [
    # T19 显式许可与禁止
    spec("T19-1", "T19", "内规对同一行为既许可又禁止",
         target=norm("T19-1-E", OBL, A("C_PAYMENT_APPROVED", V("p")), side=E),
         internals=[norm("T19-1-I1", PER, A("C_PAYMENT_APPROVED", V("p"))),
                    norm("T19-1-I2", PRO, A("C_PAYMENT_APPROVED", V("p")))],
         expected_disposition="explicit_conflict_candidate", expected_status="sat"),
    spec("T19-2", "T19", "内规对复核行为既许可又禁止",
         target=norm("T19-2-E", OBL, A("C_AUDIT_DONE", V("p")), side=E),
         internals=[norm("T19-2-I1", PER, A("C_AUDIT_DONE", V("p"))),
                    norm("T19-2-I2", PRO, A("C_AUDIT_DONE", V("p")))],
         expected_disposition="explicit_conflict_candidate", expected_status="sat"),

    # T20 保障权利受限
    spec("T20-1", "T20", "外规保障权利, 内规禁止同一行为",
         target=norm("T20-1-E", OBL, A("C_PAYMENT_APPROVED", V("p")), side=E),
         internals=[norm("T20-1-I", PRO, A("C_PAYMENT_APPROVED", V("p")))],
         expected_disposition="explicit_conflict_candidate", expected_status="sat"),
    spec("T20-2", "T20", "外规禁止, 内规明确许可同一行为",
         target=norm("T20-2-E", PRO, A("C_TENDERED", V("p")), side=E),
         internals=[norm("T20-2-I", PER, A("C_TENDERED", V("p")))],
         expected_disposition="explicit_conflict_candidate", expected_status="sat",
         notes="内规许可的行为违反外规禁止 -> 显式冲突候选"),

    # T21 沉默非许可
    spec("T21-1", "T21", "内规沉默: 要求付款批准但没有任何内规",
         target=norm("T21-1-E", OBL, A("C_PAYMENT_APPROVED", V("p")), side=E),
         internals=[],
         expected_disposition="model_gap", expected_status="sat",
         notes="沉默不等于许可, 也不等于已覆盖"),
    spec("T21-2", "T21", "内规沉默: 禁止对外付款但没有任何内规",
         target=norm("T21-2-E", PRO, A("C_PAYMENT_MADE", V("p")), side=E),
         internals=[],
         expected_disposition="model_gap", expected_status="sat"),

    # T22 指定载体缺口
    spec("T22-1", "T22", "外规指定承接载体, 内规无对应载体",
         target=norm("T22-1-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E,
                     carrier="C_CARRIER_NAMED"),
         internals=[norm("T22-1-I", OBL, A("C_APPROVED_BY_GM", V("p")))],
         expected_disposition="omission_candidate", expected_status="unsat",
         notes="要求已被蕴含, 但指定载体没有承接 -> 遗漏线索"),
    spec("T22-2", "T22", "外规指定承接载体, 内规由该载体承接",
         target=norm("T22-2-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E,
                     carrier="C_CARRIER_NAMED"),
         internals=[norm("T22-2-I", OBL, A("C_APPROVED_BY_GM", V("p")),
                         carrier="C_CARRIER_NAMED")],
         expected_disposition="covered_in_model", expected_status="unsat"),

    # T23 任意载体承接
    spec("T23-1", "T23", "外规不指定载体, 内规由任意合规载体承接",
         target=norm("T23-1-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E),
         internals=[norm("T23-1-I", OBL, A("C_APPROVED_BY_GM", V("p")),
                         carrier="C_ANY_CARRIER")],
         expected_disposition="covered_in_model", expected_status="unsat"),
    spec("T23-2", "T23", "外规允许任意载体, 内规由任意载体承接",
         target=norm("T23-2-E", OBL, A("C_PAYMENT_APPROVED", V("p")), side=E,
                     carrier="C_ANY_CARRIER"),
         internals=[norm("T23-2-I", OBL, A("C_PAYMENT_APPROVED", V("p")),
                         carrier="C_ANY_CARRIER")],
         expected_disposition="covered_in_model", expected_status="unsat"),

    # T24 内规内部矛盾 / 空真
    spec("T24-1", "T24", "内规自身矛盾: 同既要求又禁止",
         target=norm("T24-1-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E),
         internals=[norm("T24-1-I1", OBL, A("C_APPROVED_BY_GM", V("p"))),
                    norm("T24-1-I2", PRO, A("C_APPROVED_BY_GM", V("p")))],
         expected_disposition="inconsistent", expected_status="unsat",
         notes="内规矛盾不得返回 covered"),
    spec("T24-2", "T24", "空真: 内规规则在范围内永不激活, 不得当作覆盖",
         target=norm("T24-2-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E),
         internals=[norm("T24-2-I", OBL, A("C_APPROVED_BY_GM", V("p")),
                         scope=A("C_SCOPE_LARGE", V("p")))],
         facts=[fact("F_NOT_LARGE", not_(A("C_SCOPE_LARGE", V("p"))))],
         expected_disposition="model_gap", expected_status="sat",
         notes="内规作用域永不成立 -> 空真, 不构成覆盖"),

    # T25 背景矛盾
    spec("T25-1", "T25", "背景事实自相矛盾",
         target=norm("T25-1-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E),
         internals=[norm("T25-1-I", OBL, A("C_APPROVED_BY_GM", V("p")))],
         facts=[F_B_CONTRADICTION],
         expected_disposition="inconsistent", expected_status="unsat"),
    spec("T25-2", "T25", "背景矛盾 (禁止类目标)",
         target=norm("T25-2-E", PRO, A("C_TENDERED", V("p")), side=E),
         internals=[norm("T25-2-I", PRO, A("C_TENDERED", V("p")))],
         facts=[F_B_CONTRADICTION],
         expected_disposition="inconsistent", expected_status="unsat"),

    # T26 OR 非 AND
    spec("T26-1", "T26", "外规是析取, 内规只覆盖一个分支",
         target=norm("T26-1-E", OBL,
                     or_(A("C_APPROVED_BY_GM", V("p")),
                         A("C_APPROVED_BY_BOARD", V("p"))), side=E),
         internals=[norm("T26-1-I", OBL, A("C_APPROVED_BY_GM", V("p")))],
         expected_disposition="covered_in_model", expected_status="unsat",
         notes="析取作为**一个**命题: 内规蕴含其中一个析取项即可覆盖, 但编译时不得拆成两条义务"),
    spec("T26-2", "T26", "外规是析取, 内规两个分支都没覆盖",
         target=norm("T26-2-E", OBL,
                     or_(A("C_APPROVED_BY_GM", V("p")),
                         A("C_APPROVED_BY_BOARD", V("p"))), side=E),
         internals=[norm("T26-2-I", OBL, A("C_DEPT_APPROVED", V("p")))],
         expected_disposition="model_gap", expected_status="sat",
         notes="内规部门负责人批准与两个析取项都不同, 不得据此判覆盖"),

    # T27 only-if
    spec("T27-1", "T27", "只有审批才复核: 内规只要求审批",
         target=norm("T27-1-E", OBL,
                     implies(A("C_APPROVED_BY_GM", V("p")),
                             A("C_AUDIT_DONE", V("p"))), side=E),
         internals=[norm("T27-1-I", OBL, A("C_APPROVED_BY_GM", V("p")))],
         expected_disposition="model_gap", expected_status="sat"),
    spec("T27-2", "T27", "只有审批才复核: 内规保留蕴含",
         target=norm("T27-2-E", OBL,
                     implies(A("C_APPROVED_BY_GM", V("p")),
                             A("C_AUDIT_DONE", V("p"))), side=E),
         internals=[norm("T27-2-I", OBL,
                         implies(A("C_APPROVED_BY_GM", V("p")),
                                 A("C_AUDIT_DONE", V("p"))))],
         expected_disposition="covered_in_model", expected_status="unsat"),

    # T28 时间起算/单位
    spec("T28-1", "T28", "时间期限一致",
         target=norm("T28-1-E", OBL, A("C_AUDIT_DONE", V("p")),
                     condition=le(DL(V("p")), N(30, "day")), side=E),
         internals=[norm("T28-1-I", OBL, A("C_AUDIT_DONE", V("p")),
                         condition=le(DL(V("p")), N(30, "day")))],
         expected_disposition="covered_in_model", expected_status="unsat"),
    spec("T28-2", "T28", "时间期限: 内规覆盖更长时限 (45 日)",
         target=norm("T28-2-E", OBL, A("C_AUDIT_DONE", V("p")),
                     condition=le(DL(V("p")), N(30, "day")), side=E),
         internals=[norm("T28-2-I", OBL, A("C_AUDIT_DONE", V("p")),
                         condition=le(DL(V("p")), N(45, "day")))],
         expected_disposition="covered_in_model", expected_status="unsat",
         notes="内规时限更长(触发范围更大)才蕴含外规; 更短会留下空档"),

    # T29 概念 split/delete
    spec("T29-1", "T29", "概念被拆分: 外规仍用旧概念",
         target=norm("T29-1-E", OBL, A("C_GM_SIGNOFF", V("p")), side=E),
         internals=[norm("T29-1-I", OBL, A("C_APPROVED_BY_GM", V("p")))],
         expected_disposition="model_gap", expected_status="sat",
         notes="旧概念已拆分, 不得当作等价"),
    spec("T29-2", "T29", "概念未删除: 内外规使用同一概念",
         target=norm("T29-2-E", OBL, A("C_GM_SIGNOFF", V("p")), side=E),
         internals=[norm("T29-2-I", OBL, A("C_GM_SIGNOFF", V("p")))],
         expected_disposition="covered_in_model", expected_status="unsat"),

    # T30 跨文档引用与优先级
    spec("T30-1", "T30", "跨文档引用且内外规一致",
         target=norm("T30-1-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E,
                     priority_refs=("C_APPROVED_BY_BOARD",)),
         internals=[norm("T30-1-I", OBL, A("C_APPROVED_BY_GM", V("p")),
                         priority_refs=("C_APPROVED_BY_BOARD",))],
         expected_disposition="covered_in_model", expected_status="unsat"),
    spec("T30-2", "T30", "跨文档引用但内规禁止同一行为",
         target=norm("T30-2-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E,
                     priority_refs=("C_APPROVED_BY_BOARD",)),
         internals=[norm("T30-2-I", PRO, A("C_APPROVED_BY_GM", V("p")),
                         priority_refs=("C_APPROVED_BY_BOARD",))],
         expected_disposition="explicit_conflict_candidate", expected_status="sat"),

    # T31 solver timeout / unsupported
    spec("T31-1", "T31", "目标使用不支持的类型, 无法编译",
         target=Norm(
             rule_id="T31-1-E",
             item_ids=("T31-1-E",),
             side=E,
             modality=OBL,
             binders=(Binder(name="p", type=UNKNOWN_TYPE, evidence=(EV,)),),
             consequent=A("C_APPROVED_BY_GM", V("p")),
             evidence=(EV,),
         ),
         internals=[norm("T31-1-I", OBL, A("C_APPROVED_BY_GM", V("p")))],
         expected_disposition="unsupported", expected_status="unsupported"),
    spec("T31-2", "T31", "内规使用不支持的类型, 无法编译",
         target=norm("T31-2-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E),
         internals=[Norm(
             rule_id="T31-2-I",
             item_ids=("T31-2-I",),
             side=I,
             modality=OBL,
             binders=(Binder(name="p", type=UNKNOWN_TYPE, evidence=(EV,)),),
             consequent=A("C_APPROVED_BY_GM", V("p")),
             evidence=(EV,),
         )],
         expected_disposition="unsupported", expected_status="unsupported"),

    # T32 约束独立矛盾
    spec("T32-1", "T32", "背景事实与内规禁止直接冲突",
         target=norm("T32-1-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E),
         internals=[norm("T32-1-I", PRO, A("C_BUDGET_ALLOCATED", V("p")))],
         facts=[fact("F_BUDGET", A("C_BUDGET_ALLOCATED", V("p")))],
         expected_disposition="inconsistent", expected_status="unsat"),
    spec("T32-2", "T32", "背景事实与内规禁止直接冲突 (角色)",
         target=norm("T32-2-E", OBL, A("C_APPROVED_BY_FINANCE", V("p")), side=E),
         internals=[norm("T32-2-I", PRO, A("C_ORG_ROLE_EXISTS"))],
         facts=[F_ROLE_PRESENT],
         expected_disposition="inconsistent", expected_status="unsat"),

    # T33 增量与全量一致
    spec("T33-1", "T33", "增量场景: 覆盖成立",
         target=norm("T33-1-E", OBL, A("C_APPROVED_BY_GM", V("p")),
                     condition=gt(AMT(V("p")), N(200000000)), side=E),
         internals=[norm("T33-1-I", OBL, A("C_APPROVED_BY_GM", V("p")),
                         condition=gt(AMT(V("p")), N(200000000)))],
         expected_disposition="covered_in_model", expected_status="unsat",
         notes="增量更新后结论必须与全量一致"),
    spec("T33-2", "T33", "增量场景: 覆盖不成立",
         target=norm("T33-2-E", OBL, A("C_APPROVED_BY_GM", V("p")),
                     condition=gt(AMT(V("p")), N(200000000)), side=E),
         internals=[norm("T33-2-I", OBL, A("C_APPROVED_BY_GM", V("p")),
                         condition=gt(AMT(V("p")), N(300000000)))],
         expected_disposition="model_gap", expected_status="sat"),

    # T34 不完整 slice 反例
    spec("T34-1", "T34", "切片必须同时纳入互补的两条内规",
         target=norm("T34-1-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E),
         internals=[norm("T34-1-I1", OBL, A("C_APPROVED_BY_GM", V("p")),
                         condition=gt(AMT(V("p")), N(200000000))),
                    norm("T34-1-I2", OBL, A("C_APPROVED_BY_GM", V("p")),
                         condition=le(AMT(V("p")), N(200000000)))],
         expected_disposition="covered_in_model", expected_status="unsat",
         notes="只取一条内规会得到错误的缺口结论"),
    spec("T34-2", "T34", "切片需排除无关规则但结论不变",
         target=norm("T34-2-E", OBL, A("C_APPROVED_BY_GM", V("p")), side=E),
         internals=[norm("T34-2-I1", OBL, A("C_APPROVED_BY_GM", V("p"))),
                    norm("T34-2-I2", OBL, A("C_AUDIT_DONE", V("p")))],
         expected_disposition="covered_in_model", expected_status="unsat"),

    # T35 上位直接适用不要求重述
    spec("T35-1", "T35", "上位规则直接适用, 内规未重述也不判遗漏",
         target=norm("T35-1-E", CON, A("C_FILING_PROCUREMENT", V("p")), side=E),
         internals=[],
         expected_disposition="model_gap", expected_status="sat",
         notes="直接适用不等于遗漏, 结论不得是 omission_candidate"),
    spec("T35-2", "T35", "上位定义性规则与内规一致",
         target=norm("T35-2-E", CON, A("C_SCOPE_PURCHASE", V("p")), side=E),
         internals=[norm("T35-2-I", CON, A("C_SCOPE_PURCHASE", V("p")))],
         expected_disposition="covered_in_model", expected_status="unsat"),
]
