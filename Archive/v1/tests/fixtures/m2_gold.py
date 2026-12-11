"""M2 gold 概念库与 gold Item 结构 (Issue #3 / M2-04).

这是一个**完全合成**的概念库与条款集，用于 M2 的可复现实验：

* 公开仓库只提交合成数据，不含任何真实企业制度；
* 概念签名写死，编译器必须把条款绑定到这些 id 上；
* gold Item 人工标注关键语义槽与行为案例，评测时与编译结果对比。

概念 id 命名: C_ 实体类型 / R_ 角色 / A_ 行为或状态 / AT_ 属性 /
I_ 制度文件 (承接载体)。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from policy_comparison.hashing import snapshot_hash
from policy_comparison.schemas import (
    Concept,
    ConceptKind,
    ExprTypeKind,
    InterpretationStatus,
    ParamSpec,
    RegistrySnapshot,
    Signature,
    ValueType,
)

ENTITY = ValueType(kind=ExprTypeKind.ENTITY_TYPE)
MONEY = ValueType(kind=ExprTypeKind.RATIONAL, unit="fen")
DAYS = ValueType(kind=ExprTypeKind.DURATION, unit="day")
COUNT = ValueType(kind=ExprTypeKind.INT)
BOOL = ValueType(kind=ExprTypeKind.BOOL)


def _concept(
    cid: str,
    kind: ConceptKind,
    name: str,
    definition: str = "",
    aliases: tuple[str, ...] = (),
    params: tuple[str, ...] = (),
    returns: ValueType = BOOL,
    param_type: ValueType = ENTITY,
) -> Concept:
    sig = None
    if params:
        sig = Signature(
            params=tuple(ParamSpec(name=p, type=param_type) for p in params),
            returns=returns,
        )
    return Concept(
        id=cid,
        kind=kind,
        canonical_name=name,
        definition=definition,
        aliases=aliases,
        signature=sig,
        status=InterpretationStatus.VALIDATED,
    )


CONCEPTS: tuple[Concept, ...] = (
    # ---------- 实体类型 ----------
    _concept("C_PURCHASE", ConceptKind.ENTITY_TYPE, "采购项目", "公司采购标的所对应的项目", ("采购项目", "采购事项")),
    _concept("C_CONTRACT", ConceptKind.ENTITY_TYPE, "合同", "对外签订的合同文件", ("合同",)),
    _concept("C_VENDOR", ConceptKind.ENTITY_TYPE, "供应商", "外部供货单位", ("供应商",)),
    _concept("C_EMPLOYEE", ConceptKind.ENTITY_TYPE, "员工", "公司员工", ("员工",)),
    _concept("C_EQUIPMENT", ConceptKind.ENTITY_TYPE, "设备", "纳入资产管理的设备", ("设备",)),
    _concept("C_PROJECT", ConceptKind.ENTITY_TYPE, "工程项目", "在建或已建成的工程项目", ("工程项目", "项目")),
    _concept("C_INVOICE", ConceptKind.ENTITY_TYPE, "发票", "增值税发票等票据", ("发票",)),
    _concept("C_EXPENSE", ConceptKind.ENTITY_TYPE, "费用支出", "需要审批支付的支出", ("费用", "支出")),
    _concept("C_BID", ConceptKind.ENTITY_TYPE, "投标文件", "供应商提交的投标材料", ("投标文件",)),
    _concept("C_DOCUMENT", ConceptKind.ENTITY_TYPE, "业务文件", "制度、方案、报告等文件", ("文件",)),
    # ---------- 角色 ----------
    _concept("R_PURCHASER", ConceptKind.ROLE, "采购经办人", "提出并执行采购需求的人员"),
    _concept("R_DEPT_HEAD", ConceptKind.ROLE, "部门负责人", "本部门负责人"),
    _concept("R_GM", ConceptKind.ROLE, "分管总经理", "分管业务的总经理"),
    _concept("R_FINANCE", ConceptKind.ROLE, "财务负责人", "财务部门负责人"),
    _concept("R_AUDITOR", ConceptKind.ROLE, "审计人员", "内部或外部审计人员"),
    _concept("R_LEGAL", ConceptKind.ROLE, "法务人员", "法律合规人员"),
    _concept("R_SAFETY", ConceptKind.ROLE, "安全管理部门", "负责安全生产管理的部门"),
    # ---------- 行为与状态 ----------
    _concept("A_APPROVED_BY_GM", ConceptKind.ACTION, "经分管总经理批准", "分管总经理已批准", params=("x",)),
    _concept("A_APPROVED_BY_DEPT_HEAD", ConceptKind.ACTION, "经部门负责人批准", "部门负责人已批准", params=("x",)),
    _concept("A_APPROVED_BY_FINANCE", ConceptKind.ACTION, "经财务负责人审核", "财务负责人已审核", params=("x",)),
    _concept("A_TENDERED", ConceptKind.ACTION, "公开招标", "通过公开招标方式采购", params=("x",)),
    _concept("A_SINGLE_SOURCE", ConceptKind.ACTION, "单一来源采购", "采用单一来源方式采购", params=("x",)),
    _concept("A_CONTRACT_SIGNED", ConceptKind.ACTION, "签订合同", "合同已签署", params=("x",)),
    _concept("A_CONTRACT_REGISTERED", ConceptKind.ACTION, "合同备案登记", "合同已在系统备案", params=("x",)),
    _concept("A_SAFETY_TRAINING", ConceptKind.ACTION, "完成安全培训", "员工已完成安全教育培训", params=("x",)),
    _concept("A_CERT_VALID", ConceptKind.ACTION, "资质证书在有效期内", "供应商资质证书有效", params=("x",)),
    _concept("A_EQUIPMENT_MAINTAINED", ConceptKind.ACTION, "设备按期维护", "设备已完成定期维护", params=("x",)),
    _concept("A_DATA_REPORTED", ConceptKind.ACTION, "完成数据报送", "按规定完成数据报送", params=("x",)),
    _concept("A_CONFIDENTIALITY_SIGNED", ConceptKind.ACTION, "签署保密协议", "员工已签署保密协议", params=("x",)),
    _concept("A_INVOICE_MATCHED", ConceptKind.ACTION, "发票与合同一致", "发票金额与合同一致", params=("x",)),
    _concept("A_PAYMENT_APPROVED", ConceptKind.ACTION, "付款已批准", "付款已获批准", params=("x",)),
    _concept("A_LEGAL_REVIEW", ConceptKind.ACTION, "完成法务审查", "合同已完成法律审查", params=("x",)),
    _concept("A_BLACKLISTED", ConceptKind.ACTION, "列入供应商黑名单", "供应商被列入黑名单", params=("x",)),
    _concept("A_EMERGENCY", ConceptKind.ACTION, "启动应急处置", "已启动应急响应", params=("x",)),
    _concept("A_ARCHIVED", ConceptKind.ACTION, "完成档案归档", "资料已归档", params=("x",)),
    _concept("A_ASSESSMENT", ConceptKind.ACTION, "开展风险评估", "已开展风险评估", params=("x",)),
    _concept("A_INSPECTION", ConceptKind.ACTION, "开展现场检查", "已开展现场检查", params=("x",)),
    _concept("A_REQUIREMENT_SUBMITTED", ConceptKind.ACTION, "提出采购需求", "采购需求已提出", params=("x",)),
    _concept("A_BUDGET_READY", ConceptKind.ACTION, "预算已落实", "预算资金已落实", params=("x",)),
    _concept("A_PURCHASE_APPROVED", ConceptKind.ACTION, "采购已审批", "采购事项已完成审批", params=("x",)),
    _concept("A_DISCLOSURE_MADE", ConceptKind.ACTION, "对外披露信息", "已对外披露信息", params=("x",)),
    _concept("A_PERSONNEL_REVIEWED", ConceptKind.ACTION, "完成人员审查", "已完成背景与资质审查", params=("x",)),
    _concept("A_ENVIRONMENTAL_CHECK", ConceptKind.ACTION, "完成环保核查", "已完成环保核查", params=("x",)),
    _concept("A_COMPLAINT_HANDLED", ConceptKind.ACTION, "受理并处理投诉", "投诉已受理处理", params=("x",)),
    # ---------- 属性 ----------
    _concept("AT_AMOUNT", ConceptKind.ATTRIBUTE, "采购金额", "采购项目金额", params=("x",), returns=MONEY),
    _concept("AT_PRICE", ConceptKind.ATTRIBUTE, "合同金额", "合同价款", params=("x",), returns=MONEY),
    _concept("AT_DURATION", ConceptKind.ATTRIBUTE, "工期", "项目工期", params=("x",), returns=DAYS),
    _concept("AT_DEADLINE", ConceptKind.ATTRIBUTE, "报送时限", "报送期限", params=("x",), returns=DAYS),
    _concept("AT_SCORE", ConceptKind.ATTRIBUTE, "资质评分", "供应商资质评分", params=("x",), returns=COUNT),
    _concept("AT_HEADCOUNT", ConceptKind.ATTRIBUTE, "人数", "涉及人数", params=("x",), returns=COUNT),
    _concept("A_PURCHASE_STARTED", ConceptKind.ACTION, "启动采购程序", "采购流程已启动", params=("x",)),
    _concept("A_BID_SUBMITTED", ConceptKind.ACTION, "提交投标文件", "已递交投标文件", params=("x",)),
    _concept("A_EVALUATION_TEAM", ConceptKind.ACTION, "成立采购评审小组", "已组建评审小组", params=("x",)),
    _concept("A_REPROCUREMENT", ConceptKind.ACTION, "重新组织采购", "已重新组织采购", params=("x",)),
    _concept("A_VENDOR_SELECTED", ConceptKind.ACTION, "确定供应商", "已确定中标供应商", params=("x",)),
    _concept("A_PUBLICITY_COMPLETED", ConceptKind.ACTION, "完成内部公示", "已完成内部公示", params=("x",)),
    _concept("A_PRICE_JUSTIFIED", ConceptKind.ACTION, "说明价格理由并报备", "已完成价格说明与报备", params=("x",)),
    _concept("A_PAYMENT_APPLIED", ConceptKind.ACTION, "办理付款", "已提出付款办理", params=("x",)),
    _concept("A_CONTRACT_PERFORMED", ConceptKind.ACTION, "合同履行完毕", "合同已履行完毕", params=("x",)),
    _concept("A_REAPPROVED", ConceptKind.ACTION, "重新履行审批手续", "已重新审批", params=("x",)),
    _concept("A_ARBITRATION_SUBMITTED", ConceptKind.ACTION, "提交仲裁", "已提交仲裁申请", params=("x",)),
    _concept("A_SIGNED_BY_LEGAL_REP", ConceptKind.ACTION, "法定代表人签字", "已由法定代表人签字", params=("x",)),
    _concept("A_SIGNED_BY_AGENT", ConceptKind.ACTION, "授权代表签字", "已由授权代表签字", params=("x",)),
    _concept("AT_PAYMENT_AMOUNT", ConceptKind.ATTRIBUTE, "付款金额", "单笔付款金额", params=("x",), returns=MONEY),
    _concept("A_EXPENSE_SUBMITTED", ConceptKind.ACTION, "提交费用报销", "已提交报销单据", params=("x",)),
    _concept("A_PAYMENT_RECOVERED", ConceptKind.ACTION, "追回已付款项", "已完成款项追回", params=("x",)),
    _concept("A_CASH_PAYMENT", ConceptKind.ACTION, "以现金方式支付", "采用现金方式支付", params=("x",)),
    _concept("A_PAYMENT_RECORDED", ConceptKind.ACTION, "事前报备付款", "已完成付款事前报备", params=("x",)),
    _concept("A_FUND_DEDICATED", ConceptKind.ACTION, "专款专用", "专项资金专款专用", params=("x",)),
    _concept("A_AREA_ENTRY", ConceptKind.ACTION, "进入生产区域", "人员进入生产区域", params=("x",)),
    _concept("A_EMERGENCY_DRILL", ConceptKind.ACTION, "开展应急演练", "已开展应急演练", params=("x",)),
    _concept("A_CONFIDENTIALITY_TRAINING", ConceptKind.ACTION, "接受保密教育", "已接受保密教育培训", params=("x",)),
    _concept("A_EMPLOYED", ConceptKind.ACTION, "聘用人员", "已聘用该人员", params=("x",)),
    _concept("A_LEAVE_APPROVED", ConceptKind.ACTION, "批准请假", "请假已获批准", params=("x",)),
    _concept("AT_LEAVE_DAYS", ConceptKind.ATTRIBUTE, "请假天数", "请假时长", params=("x",), returns=DAYS),
    _concept("A_STORED_ABROAD", ConceptKind.ACTION, "存储于境外服务器", "信息存储于境外", params=("x",)),
    _concept("A_SPEECH_CONSENTED", ConceptKind.ACTION, "取得对外发言同意", "已获准对外发言", params=("x",)),
    _concept("A_PAPER_VERSION_SUBMITTED", ConceptKind.ACTION, "报送纸质版本", "已报送纸质版本", params=("x",)),
    _concept("A_ELECTRONIC_VERSION_SUBMITTED", ConceptKind.ACTION, "报送电子版本", "已报送电子版本", params=("x",)),
    _concept("C_SECRET_PROJECT", ConceptKind.ENTITY_TYPE, "涉密项目", "涉及国家秘密的项目", ("涉密项目",)),
    _concept("A_SHORTLISTED", ConceptKind.ACTION, "入围", "进入候选名单", params=("x",)),
    _concept("A_BID_ELIGIBILITY_SUSPENDED", ConceptKind.ACTION, "暂停投标资格", "已暂停投标资格", params=("x",)),
    _concept("A_RECTIFIED", ConceptKind.ACTION, "完成整改", "已完成整改", params=("x",)),
    _concept("A_SECRET_PROJECT", ConceptKind.PREDICATE, "属于涉密项目", "项目被认定为涉密项目", params=("x",)),
    _concept("I_PERSONNEL_PROC", ConceptKind.INDIVIDUAL, "员工管理办法", "规定人事管理的内部制度"),
    # ---------- 制度文件 (承接载体) ----------
    _concept("I_APPROVAL_PROC", ConceptKind.INDIVIDUAL, "采购审批管理办法", "规定采购审批权限的内部制度"),
    _concept("I_PAYMENT_PROC", ConceptKind.INDIVIDUAL, "资金支付管理办法", "规定资金支付流程的内部制度"),
    _concept("I_CONTRACT_PROC", ConceptKind.INDIVIDUAL, "合同管理办法", "规定合同签订与备案的内部制度"),
    _concept("I_SAFETY_PROC", ConceptKind.INDIVIDUAL, "安全生产管理制度", "规定安全生产管理的内部制度"),
    _concept("I_REPORT_PROC", ConceptKind.INDIVIDUAL, "信息报送管理办法", "规定信息报送时限的内部制度"),
    _concept("I_SUPPLIER_PROC", ConceptKind.INDIVIDUAL, "供应商管理办法", "规定供应商准入与评价的内部制度"),
)


def _registry() -> RegistrySnapshot:
    snap = RegistrySnapshot(
        revision=1,
        concepts=CONCEPTS,
        mentions=(),
        relations=(),
        facts=(),
    )
    return snap.model_copy(update={"snapshot_hash": snapshot_hash(snap)})


GOLD_REGISTRY: RegistrySnapshot = _registry()


@dataclass(frozen=True)
class GoldCase:
    """一个行为案例 (人工标注)。"""

    id: str
    kind: str  # positive / negative / inactive
    binders: dict[str, str]
    facts: dict[str, dict[str, Any]]
    expected: str  # satisfaction / violation / inactive
    description: str = ""


@dataclass(frozen=True)
class GoldItem:
    """一条人工标注的 gold 条款。"""

    id: str
    family: str
    text: str
    side: str = "external"
    article_path: tuple[str, ...] = ()
    slots: dict[str, frozenset[str]] = field(default_factory=dict)
    cases: tuple[GoldCase, ...] = ()
    phenomena: tuple[str, ...] = ()
    notes: str = ""
    #: 该条款在受支持片段内是否应当可编译 (False 表示预期被拒并保留 unresolved)
    expect_compilable: bool = True


def S(**kwargs: frozenset[str] | set[str] | list[str] | tuple[str, ...]) -> dict[str, frozenset[str]]:
    """把关键字参数转成关键槽字典。"""
    out: dict[str, frozenset[str]] = {}
    for key, value in kwargs.items():
        out[key] = frozenset(value)
    return out


def C(
    case_id: str,
    kind: str,
    expected: str,
    binders: dict[str, str],
    facts: dict[str, dict[str, Any]],
    description: str = "",
) -> GoldCase:
    return GoldCase(
        id=case_id,
        kind=kind,
        binders=dict(binders),
        facts={k: dict(v) for k, v in facts.items()},
        expected=expected,
        description=description,
    )
