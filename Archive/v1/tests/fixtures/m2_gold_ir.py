"""M2 人工 gold IR (Issue #3 / M2-04).

每个 gold Item 对应一份**人工编写**的条款草稿 (DraftNorm 级的声明式结构)，
编译后必须通过类型/来源校验，并且 149 个行为案例必须按 gold 期望执行。

这份 gold IR 是编译与评测的自检基线:
* 编译器把 gold IR 编译成 typed AST，必须 100% 通过校验;
* 投影出的关键槽必须与人工标注的 slots 完全一致;
* 行为案例必须与 gold 期望一致。

开放纹理条款 (无对应概念 / 未定义日历 / 不支持单位) 在 gold IR 里显式保留
unresolved，不允许被静默弱化。
"""
from __future__ import annotations

from typing import Any

from policy_comparison.compiler.draft import CompileDraft, DraftNorm

# ---------------------------------------------------------------- 原子助手


def B(name: str) -> dict[str, Any]:
    return {"kind": "binder", "name": name}


def CON(symbol: str, *args: dict[str, Any]) -> dict[str, Any]:
    return {"kind": "concept", "symbol": symbol, "args": list(args)}


def NUM(value: float, unit: str) -> dict[str, Any]:
    return {"kind": "number", "value": value, "unit": unit}


def CMP(op: str, left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {"kind": "compare", "op": op, "left": left, "right": right}


def AND(*args: dict[str, Any]) -> dict[str, Any]:
    return {"kind": "and", "args": list(args)}


def OR(*args: dict[str[str, Any]]) -> dict[str, Any]:
    return {"kind": "or", "args": list(args)}


def NOT(arg: dict[str, Any]) -> dict[str, Any]:
    return {"kind": "not", "arg": arg}


def IMPL(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {"kind": "implies", "left": left, "right": right}


def TRUE() -> dict[str, Any]:
    return {"kind": "true"}


def binder(name: str, concept: str) -> dict[str, Any]:
    return {"name": name, "concept": concept}


def norm(
    modality: str,
    evidence: str,
    binders: list[dict[str, Any]] | None = None,
    scope: dict[str, Any] | None = None,
    condition: dict[str, Any] | None = None,
    consequent: dict[str, Any] | None = None,
    exceptions: list[dict[str, Any]] | None = None,
    priority_refs: tuple[str, ...] = (),
    carrier: str | None = None,
    carrier_evidence: str = "",
    unresolved: tuple[str, ...] = (),
    draft_id: str = "n1",
) -> dict[str, Any]:
    return {
        "draft_id": draft_id,
        "modality": modality,
        "evidence": evidence,
        "binders": binders or [],
        "scope": scope,
        "condition": condition,
        "consequent": consequent,
        "exceptions": exceptions or [],
        "priority_refs": list(priority_refs),
        "carrier": carrier,
        "carrier_evidence": carrier_evidence,
        "unresolved": list(unresolved),
    }


# 常用片段
def AMOUNT(name: str) -> dict[str, Any]:
    return CON("AT_AMOUNT", B(name))


def DEADLINE(name: str) -> dict[str, Any]:
    return CON("AT_DEADLINE", B(name))


# ---------------------------------------------------------------- gold IR 表

GOLD_IR: dict[str, list[dict[str, Any]]] = {
    "M2G01": [norm("obligation", "采购金额超过200万元的采购项目",
                   [binder("p", "C_PURCHASE")],
                   condition=CMP("gt", AMOUNT("p"), NUM(200, "万元")),
                   consequent=CON("A_APPROVED_BY_GM", B("p")))],
    "M2G02": [norm("obligation", "采购金额不超过100万元的采购项目",
                   [binder("p", "C_PURCHASE")],
                   condition=CMP("le", AMOUNT("p"), NUM(100, "万元")),
                   consequent=CON("A_APPROVED_BY_DEPT_HEAD", B("p")))],
    "M2G03": [norm("obligation", "只有经法务审查的合同，方可签订",
                   [binder("c", "C_CONTRACT")],
                   consequent=IMPL(CON("A_CONTRACT_SIGNED", B("c")),
                                   CON("A_LEGAL_REVIEW", B("c"))))],
    "M2G04": [norm("obligation", "采购金额超过500万元且采用单一来源采购的",
                   [binder("p", "C_PURCHASE")],
                   condition=AND(CMP("gt", AMOUNT("p"), NUM(500, "万元")),
                                 CON("A_SINGLE_SOURCE", B("p"))),
                   consequent=CON("A_APPROVED_BY_GM", B("p")))],
    "M2G05": [norm("obligation", "采购需求应当由采购经办人提出",
                   [binder("p", "C_PURCHASE")],
                   consequent=CON("A_REQUIREMENT_SUBMITTED", B("p")))],
    "M2G06": [norm("prohibition", "预算未落实的，不得启动采购程序",
                   [binder("p", "C_PURCHASE")],
                   condition=NOT(CON("A_BUDGET_READY", B("p"))),
                   consequent=CON("A_PURCHASE_STARTED", B("p")))],
    "M2G07": [norm("obligation", "供应商资质证书在有效期内的，方可参与投标",
                   [binder("b", "C_BID")],
                   consequent=IMPL(CON("A_BID_SUBMITTED", B("b")),
                                   CON("A_CERT_VALID", B("b"))))],
    "M2G08": [norm("obligation", "采购金额超过1000万元的",
                   [binder("p", "C_PURCHASE")],
                   condition=CMP("gt", AMOUNT("p"), NUM(1000, "万元")),
                   consequent=CON("A_EVALUATION_TEAM", B("p")))],
    "M2G09": [norm("constitutive", "本条适用于采用公开招标方式采购的项目",
                   [binder("p", "C_PURCHASE")],
                   scope=CON("A_TENDERED", B("p")),
                   consequent=TRUE())],
    "M2G10": [norm("obligation", "采购需求提出后30日内应当确定供应商",
                   [binder("p", "C_PURCHASE")],
                   condition=CMP("le", DEADLINE("p"), NUM(30, "日")),
                   consequent=CON("A_VENDOR_SELECTED", B("p")))],
    "M2G11": [norm("obligation", "采用单一来源采购的，应当在采购完成后10日内完成内部公示",
                   [binder("p", "C_PURCHASE")],
                   condition=AND(CON("A_SINGLE_SOURCE", B("p")),
                                 CMP("le", DEADLINE("p"), NUM(10, "日"))),
                   consequent=CON("A_PUBLICITY_COMPLETED", B("p")))],
    "M2G12": [norm("constitutive", "采购审批权限由《采购审批管理办法》规定",
                   consequent=TRUE(),
                   carrier="I_APPROVAL_PROC",
                   carrier_evidence="《采购审批管理办法》")],
    "M2G13": [norm("obligation", "合同签订后应当报法务人员备案登记",
                   [binder("c", "C_CONTRACT")],
                   consequent=CON("A_CONTRACT_REGISTERED", B("c")))],
    "M2G14": [norm("obligation", "合同金额超过500万元的",
                   [binder("c", "C_CONTRACT")],
                   condition=CMP("gt", CON("AT_PRICE", B("c")), NUM(500, "万元")),
                   consequent=CON("A_LEGAL_REVIEW", B("c")))],
    "M2G15": [norm("obligation", "合同签订后5日内应当完成备案登记",
                   [binder("c", "C_CONTRACT")],
                   condition=CMP("le", DEADLINE("c"), NUM(5, "日")),
                   consequent=CON("A_CONTRACT_REGISTERED", B("c")))],
    "M2G16": [norm("prohibition", "不得与列入供应商黑名单的单位签订合同",
                   [binder("c", "C_CONTRACT")],
                   condition=CON("A_BLACKLISTED", B("c")),
                   consequent=CON("A_CONTRACT_SIGNED", B("c")))],
    "M2G17": [norm("obligation", "合同单价高于同类市场价的，应当说明理由并报备",
                   [binder("c", "C_CONTRACT")],
                   consequent=CON("A_PRICE_JUSTIFIED", B("c")),
                   unresolved=("同类市场价没有对应概念，价格触发条件不可计算，保留未决",))],
    "M2G18": [norm("obligation", "只有履行完毕的合同，方可办理付款",
                   [binder("c", "C_CONTRACT")],
                   consequent=IMPL(CON("A_PAYMENT_APPLIED", B("c")),
                                   CON("A_CONTRACT_PERFORMED", B("c"))))],
    "M2G19": [norm("obligation", "合同变更后应当重新履行审批手续",
                   [binder("c", "C_CONTRACT")],
                   consequent=CON("A_REAPPROVED", B("c")))],
    "M2G20": [norm("constitutive", "本条适用于金额超过100万元的合同",
                   [binder("c", "C_CONTRACT")],
                   scope=CMP("gt", CON("AT_PRICE", B("c")), NUM(100, "万元")),
                   consequent=TRUE())],
    "M2G21": [norm("obligation", "合同争议应当先经法务人员处理，再提交仲裁",
                   [binder("c", "C_CONTRACT")],
                   condition=CON("A_LEGAL_REVIEW", B("c")),
                   consequent=CON("A_ARBITRATION_SUBMITTED", B("c")))],
    "M2G22": [norm("obligation", "合同签订应当由法定代表人或授权代表签字",
                   [binder("c", "C_CONTRACT")],
                   consequent=OR(CON("A_SIGNED_BY_LEGAL_REP", B("c")),
                                 CON("A_SIGNED_BY_AGENT", B("c"))))],
    "M2G23": [norm("obligation", "单笔付款超过50万元的，应当经财务负责人审核",
                   [binder("e", "C_EXPENSE")],
                   condition=CMP("gt", CON("AT_PAYMENT_AMOUNT", B("e")), NUM(50, "万元")),
                   consequent=CON("A_APPROVED_BY_FINANCE", B("e")))],
    "M2G24": [norm("obligation", "单笔付款超过50万元的，应当在付款前经分管总经理批准",
                   [binder("e", "C_EXPENSE")],
                   condition=CMP("gt", CON("AT_PAYMENT_AMOUNT", B("e")), NUM(50, "万元")),
                   consequent=CON("A_PAYMENT_APPROVED", B("e")))],
    "M2G25": [norm("prohibition", "不得在没有合同的情况下对外付款",
                   [binder("e", "C_EXPENSE")],
                   condition=NOT(CON("A_CONTRACT_SIGNED", B("e"))),
                   consequent=CON("A_PAYMENT_APPROVED", B("e")))],
    "M2G26": [norm("prohibition", "付款金额与合同金额不一致的，不得付款",
                   [binder("e", "C_EXPENSE")],
                   condition=NOT(CMP("eq",
                                 CON("AT_PAYMENT_AMOUNT", B("e")),
                                 CON("AT_PRICE", B("e")))),
                   consequent=CON("A_PAYMENT_APPROVED", B("e")))],
    "M2G27": [norm("obligation", "预算外支出应当先追加预算后方可支付",
                   [binder("e", "C_EXPENSE")],
                   consequent=IMPL(CON("A_PAYMENT_APPROVED", B("e")),
                                   CON("A_BUDGET_READY", B("e"))))],
    "M2G28": [norm("obligation", "费用报销应当在事项发生后30日内提交",
                   [binder("e", "C_EXPENSE")],
                   condition=CMP("le", DEADLINE("e"), NUM(30, "日")),
                   consequent=CON("A_EXPENSE_SUBMITTED", B("e")))],
    "M2G29": [norm("obligation", "支付给黑名单供应商的款项，应当立即追回",
                   [binder("e", "C_EXPENSE")],
                   condition=CON("A_BLACKLISTED", B("e")),
                   consequent=CON("A_PAYMENT_RECOVERED", B("e")))],
    "M2G30": [norm("obligation", "以现金方式支付单笔超过10万元的，应当事前报备",
                   [binder("e", "C_EXPENSE")],
                   condition=AND(CON("A_CASH_PAYMENT", B("e")),
                                 CMP("gt", CON("AT_PAYMENT_AMOUNT", B("e")), NUM(10, "万元"))),
                   consequent=CON("A_PAYMENT_RECORDED", B("e")))],
    "M2G31": [norm("obligation", "专项资金应当专款专用",
                   [binder("e", "C_EXPENSE")],
                   consequent=CON("A_FUND_DEDICATED", B("e")),
                   unresolved=("专款专用没有量化判据，属开放纹理",))],
    "M2G32": [norm("constitutive", "付款审批由《资金支付管理办法》规定",
                   consequent=TRUE(),
                   carrier="I_PAYMENT_PROC",
                   carrier_evidence="《资金支付管理办法》")],
    "M2G33": [norm("obligation", "进入生产区域作业的人员应当完成安全培训",
                   [binder("e", "C_EMPLOYEE")],
                   consequent=CON("A_SAFETY_TRAINING", B("e")))],
    "M2G34": [norm("obligation", "设备超过30日未维护的，应当立即安排维护",
                   [binder("e", "C_EQUIPMENT")],
                   condition=CMP("gt", DEADLINE("e"), NUM(30, "日")),
                   consequent=CON("A_EQUIPMENT_MAINTAINED", B("e")))],
    "M2G35": [norm("obligation", "发生生产安全事故后，应当立即启动应急处置",
                   [binder("p", "C_PROJECT")],
                   consequent=CON("A_EMERGENCY", B("p")))],
    "M2G36": [norm("prohibition", "未完成安全培训的，不得进入生产区域",
                   [binder("e", "C_EMPLOYEE")],
                   condition=NOT(CON("A_SAFETY_TRAINING", B("e"))),
                   consequent=CON("A_AREA_ENTRY", B("e")))],
    "M2G37": [norm("obligation", "安全隐患排查应当在每季度末前完成",
                   [binder("p", "C_PROJECT")],
                   consequent=CON("A_INSPECTION", B("p")),
                   unresolved=("季度末依赖未定义工作日历，无法计算期限",))],
    "M2G38": [norm("obligation", "重大危险源应当每半年评估一次",
                   [binder("p", "C_PROJECT")],
                   consequent=CON("A_ASSESSMENT", B("p")),
                   unresolved=("半年周期未定义起算事件",))],
    "M2G39": [norm("obligation", "应急演练应当每年至少一次",
                   [binder("p", "C_PROJECT")],
                   consequent=CON("A_EMERGENCY_DRILL", B("p")),
                   unresolved=("演练频率依赖未定义日历",))],
    "M2G40": [norm("constitutive", "生产安全事故隐患排查由《安全生产管理制度》规定",
                   consequent=TRUE(),
                   carrier="I_SAFETY_PROC",
                   carrier_evidence="《安全生产管理制度》")],
    "M2G41": [norm("obligation", "员工入职前应当完成背景调查",
                   [binder("e", "C_EMPLOYEE")],
                   consequent=CON("A_PERSONNEL_REVIEWED", B("e")))],
    "M2G42": [norm("obligation", "涉及关键岗位的员工，应当每年接受一次保密教育",
                   [binder("e", "C_EMPLOYEE")],
                   consequent=CON("A_CONFIDENTIALITY_TRAINING", B("e")),
                   unresolved=("每年一次的周期依赖未定义日历",))],
    "M2G43": [norm("prohibition", "不得聘用未完成背景调查的人员从事关键岗位",
                   [binder("e", "C_EMPLOYEE")],
                   condition=NOT(CON("A_PERSONNEL_REVIEWED", B("e"))),
                   consequent=CON("A_EMPLOYED", B("e")))],
    "M2G44": [norm("obligation", "员工请假超过3日的，应当经部门负责人批准",
                   [binder("e", "C_EMPLOYEE")],
                   condition=CMP("gt", CON("AT_LEAVE_DAYS", B("e")), NUM(3, "天")),
                   consequent=CON("A_LEAVE_APPROVED", B("e")))],
    "M2G45": [norm("prohibition", "员工不得向外部披露未公开的经营信息",
                   [binder("e", "C_EMPLOYEE")],
                   consequent=CON("A_DISCLOSURE_MADE", B("e")))],
    "M2G46": [norm("constitutive", "人员任免由《员工管理办法》规定",
                   consequent=TRUE(),
                   carrier="I_PERSONNEL_PROC",
                   carrier_evidence="《员工管理办法》")],
    "M2G47": [norm("obligation", "工程项目进度应当每10日填报一次",
                   [binder("p", "C_PROJECT")],
                   condition=CMP("le", DEADLINE("p"), NUM(10, "日")),
                   consequent=CON("A_DATA_REPORTED", B("p")))],
    "M2G48": [norm("obligation", "重大事项应当在24小时内上报",
                   [binder("p", "C_PROJECT")],
                   condition=CMP("le", DEADLINE("p"), NUM(24, "小时")),
                   consequent=CON("A_DATA_REPORTED", B("p")),
                   unresolved=("小时不是受支持单位，期限不可计算",))],
    "M2G49": [norm("prohibition", "未经批准不得对外披露经营信息",
                   [binder("e", "C_EMPLOYEE")],
                   consequent=CON("A_DISCLOSURE_MADE", B("e")))],
    "M2G50": [norm("prohibition", "涉及国家秘密的信息不得存储于境外服务器",
                   [binder("d", "C_DOCUMENT")],
                   consequent=CON("A_STORED_ABROAD", B("d")))],
    "M2G51": [norm("obligation", "员工对外发言应当经部门负责人同意",
                   [binder("e", "C_EMPLOYEE")],
                   consequent=CON("A_SPEECH_CONSENTED", B("e")))],
    "M2G52": [norm("constitutive", "信息报送时限由《信息报送管理办法》规定",
                   consequent=TRUE(),
                   carrier="I_REPORT_PROC",
                   carrier_evidence="《信息报送管理办法》")],
    "M2G53": [norm("obligation", "数据报送应当同时报送纸质版本与电子版本",
                   [binder("p", "C_PROJECT")],
                   consequent=AND(CON("A_PAPER_VERSION_SUBMITTED", B("p")),
                                 CON("A_ELECTRONIC_VERSION_SUBMITTED", B("p"))))],
    "M2G54": [norm("constitutive", "本条适用于属于涉密项目的采购活动",
                   [binder("p", "C_PURCHASE")],
                   scope=CON("A_SECRET_PROJECT", B("p")),
                   consequent=TRUE())],
    "M2G55": [norm("constitutive", "本条与《供应商管理办法》不一致的，以本条为准",
                   consequent=TRUE(),
                   priority_refs=("I_SUPPLIER_PROC",))],
    "M2G56": [norm("prohibition", "供应商资质评分低于60分的，不得入围",
                   [binder("v", "C_VENDOR")],
                   condition=CMP("lt", CON("AT_SCORE", B("v")), NUM(60, "count")),
                   consequent=CON("A_SHORTLISTED", B("v")))],
    "M2G57": [norm("obligation", "供应商应当每两年重新进行资质审查",
                   [binder("v", "C_VENDOR")],
                   consequent=CON("A_CERT_VALID", B("v")),
                   unresolved=("两年周期的起算事件未定义",))],
    "M2G58": [norm("prohibition", "列入黑名单的供应商不得参与投标",
                   [binder("b", "C_BID")],
                   condition=CON("A_BLACKLISTED", B("b")),
                   consequent=CON("A_BID_SUBMITTED", B("b")))],
    "M2G59": [norm("constitutive", "供应商准入由《供应商管理办法》规定",
                   consequent=TRUE(),
                   carrier="I_SUPPLIER_PROC",
                   carrier_evidence="《供应商管理办法》")],
    "M2G60": [norm("obligation", "同一供应商连续三次中标未评价的，应当暂停其投标资格",
                   [binder("v", "C_VENDOR")],
                   consequent=CON("A_BID_ELIGIBILITY_SUSPENDED", B("v")),
                   unresolved=("连续三次中标没有对应计数概念，条件不可计算",))],
    "M2G61": [norm("obligation", "对供应商的投诉应当在10日内受理处理",
                   [binder("d", "C_DOCUMENT")],
                   condition=CMP("le", DEADLINE("d"), NUM(10, "日")),
                   consequent=CON("A_COMPLAINT_HANDLED", B("d")))],
    "M2G62": [norm("obligation", "工程项目开工前应当完成环保核查",
                   [binder("p", "C_PROJECT")],
                   consequent=CON("A_ENVIRONMENTAL_CHECK", B("p")))],
    "M2G63": [norm("obligation", "污染物排放超过标准的，应当立即整改",
                   [binder("p", "C_PROJECT")],
                   consequent=CON("A_RECTIFIED", B("p")),
                   unresolved=("排放标准没有对应概念，触发条件不可计算",))],
    "M2G64": [
        norm("obligation", "采购金额超过200万元的，应当报分管总经理批准",
             [binder("p", "C_PURCHASE")],
             condition=CMP("gt", AMOUNT("p"), NUM(200, "万元")),
             consequent=CON("A_APPROVED_BY_GM", B("p")),
             draft_id="n1"),
        norm("obligation", "并且应当完成法务审查",
             [binder("p", "C_PURCHASE")],
             condition=CMP("gt", AMOUNT("p"), NUM(200, "万元")),
             consequent=CON("A_LEGAL_REVIEW", B("p")),
             draft_id="n2"),
    ],
}


def _fill_evidence(node: Any, quote: str) -> Any:
    """给原子补齐原文引文 (缺失时用整条引文)。"""
    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            if key == "evidence":
                out[key] = value or quote
            else:
                out[key] = _fill_evidence(value, quote)
        if "evidence" not in out:
            out["evidence"] = quote
        return out
    if isinstance(node, list):
        return [_fill_evidence(v, quote) for v in node]
    return node


def build_gold_draft(item_id: str) -> CompileDraft:
    """由人工 gold IR 生成 CompileDraft。"""
    specs = GOLD_IR[item_id]
    norms = []
    for spec in specs:
        quote = spec["evidence"]
        data = {
            "draft_id": spec["draft_id"],
            "modality": spec["modality"],
            "evidence": quote,
            "binders": [
                {
                    "name": b["name"],
                    "concept": b["concept"],
                    "evidence": quote,
                }
                for b in spec["binders"]
            ],
            "scope": _fill_evidence(spec["scope"], quote) if spec["scope"] else None,
            "condition": _fill_evidence(spec["condition"], quote) if spec["condition"] else None,
            "consequent": _fill_evidence(spec["consequent"], quote),
            "exceptions": _fill_evidence(spec["exceptions"], quote),
            "priority_refs": spec["priority_refs"],
            "carrier_concept": spec["carrier"],
            "carrier_evidence": spec["carrier_evidence"] or quote,
            "unresolved": spec["unresolved"],
        }
        norms.append(DraftNorm.model_validate(data))
    return CompileDraft(norms=tuple(norms))


# ---------------------------------------------------------------- E5 支撑

_MODALITY_CN = {
    "obligation": "义务",
    "prohibition": "禁止",
    "permission": "许可",
    "constitutive": "构成性",
}

_OP_CN = {
    "gt": "大于",
    "ge": "不小于",
    "lt": "小于",
    "le": "不超过",
    "eq": "等于",
}


def _concept_name(symbol: str, registry=None) -> str:
    if registry is not None:
        concept = registry.concept_map().get(symbol)
        if concept is not None:
            return f"{concept.canonical_name}({symbol})"
    return symbol


def _render_atom(node: Any, registry=None) -> str:
    """把 gold IR 的原子渲染成中文语义描述 (不含 AST 结构)。"""
    if node is None:
        return ""
    kind = node.get("kind")
    if kind == "concept":
        args = ", ".join(_render_atom(a, registry) for a in node.get("args", []))
        name = _concept_name(node["symbol"], registry)
        return f"{name}({args})" if args else name
    if kind == "number":
        return f"{node['value']}{node.get('unit', '')}"
    if kind == "binder":
        return node["name"]
    if kind == "compare":
        op = _OP_CN.get(node["op"], node["op"])
        return f"{_render_atom(node['left'], registry)} {op} {_render_atom(node['right'], registry)}"
    if kind == "and":
        return " 且 ".join(_render_atom(a, registry) for a in node["args"])
    if kind == "or":
        return " 或 ".join(_render_atom(a, registry) for a in node["args"])
    if kind == "not":
        return f"非({_render_atom(node['arg'], registry)})"
    if kind == "implies":
        return (
            f"若{_render_atom(node['left'], registry)}"
            f"则{_render_atom(node['right'], registry)}"
        )
    if kind == "true":
        return "恒真"
    return str(node)


def render_gold_decomposition(item_id: str, registry=None) -> str:
    """人工 gold 语义分解的可读形式 (E5 的输入)。

    给出的是**语义**: 每条义务的模态、原文引文、条件与结论的自然语言表述,
    以及 mention 到概念 id 的绑定表; 不给出待生成的 AST、JSON 结构与字段名。
    """
    specs = GOLD_IR[item_id]
    lines = ["【人工语义分解】以下为该条款的人工语义分解, 只描述语义, 不给出 AST 结构。"]
    bindings: dict[str, str] = {}
    for index, spec in enumerate(specs, start=1):
        lines.append(
            f"义务{index}: 模态={_MODALITY_CN.get(spec['modality'], spec['modality'])}"
            f"({spec['modality']}); 原文=\"{spec['evidence']}\""
        )
        scope = _render_atom(spec["scope"], registry)
        condition = _render_atom(spec["condition"], registry)
        consequent = _render_atom(spec["consequent"], registry)
        if scope:
            lines.append(f"  适用范围: {scope}")
        if condition:
            lines.append(f"  条件: {condition}")
        if consequent:
            lines.append(f"  结论: {consequent}")
        for exc in spec["exceptions"]:
            lines.append(f"  例外: {_render_atom(exc, registry)}")
        for binder in spec["binders"]:
            bindings[binder["name"]] = binder["concept"]
    if bindings:
        lines.append("【mention 到概念 id 的绑定表】")
        for name, concept in sorted(bindings.items()):
            lines.append(f"- {name} -> {concept}")
    return "\n".join(lines)


def gold_concept_ids(item_id: str) -> tuple[str, ...]:
    """该条款的 gold IR 用到的全部概念 id (E4 的候选表)。"""
    found: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("kind") == "concept":
                found.add(str(node.get("symbol")))
            for value in node.values():
                walk(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                walk(value)

    for spec in GOLD_IR[item_id]:
        for key in ("scope", "condition", "consequent"):
            walk(spec[key])
        for exc in spec["exceptions"]:
            walk(exc)
        for binder in spec["binders"]:
            found.add(binder["concept"])
    return tuple(sorted(found))
