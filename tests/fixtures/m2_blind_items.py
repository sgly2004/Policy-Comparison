"""第三轮盲测集: 条款文本 / gold 槽 / 行为案例 / gold IR (Issue #3, R2-04).

由 m2_blind_spec.py 的规格表**确定性生成**: 同一个规格表永远生成同一份数据,
所以文本、槽、行为案例与 gold IR 四者必然一致, 也便于核对冻结指纹。

与旧集完全分离: 新文档族 (BD-01..BD-08)、新概念族、新表述模板、新阈值。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from policy_comparison.hashing import snapshot_hash
from policy_comparison.schemas import (
    Concept,
    ConceptKind,
    InterpretationStatus,
    RegistrySnapshot,
    Signature,
    ParamSpec,
    ValueType,
    ExprTypeKind,
)

from .m2_blind_spec import BLIND_SPECS

BOOL = ValueType(kind=ExprTypeKind.BOOL)
ENTITY = ValueType(kind=ExprTypeKind.ENTITY_TYPE)

_OP_CN = {"gt": "超过", "ge": "不低于", "lt": "低于", "le": "不超过", "eq": "等于"}
_MODALITY_CN = {
    "obligation": "应当",
    "prohibition": "不得",
    "permission": "可以",
    "constitutive": "属于",
}

#: 概念名 (人工指定, 与共享词表一致)
CONCEPT_NAMES: dict[str, tuple[str, ConceptKind, str]] = {
    # 主体
    "C_CONTRACT": ("合同", ConceptKind.ENTITY_TYPE, "对外签订的合同文件"),
    "C_EXPENSE": ("费用报销单", ConceptKind.ENTITY_TYPE, "需要审批支付的报销单据"),
    "C_JOB": ("招聘岗位", ConceptKind.ENTITY_TYPE, "对外招聘的岗位"),
    "C_SEAL_REQUEST": ("用印申请", ConceptKind.ENTITY_TYPE, "申请使用公章的表单"),
    "C_VEHICLE": ("公务车辆", ConceptKind.ENTITY_TYPE, "公司公务用车"),
    "C_ARCHIVE": ("业务档案", ConceptKind.ENTITY_TYPE, "归档保存的资料"),
    "C_COMPLIANCE_TASK": ("合规事项", ConceptKind.ENTITY_TYPE, "需要落实的合规要求"),
    "C_AUDIT_FINDING": ("审计发现", ConceptKind.ENTITY_TYPE, "审计出具的问题清单"),
    # 属性
    "C_CONTRACT_AMOUNT": ("合同金额", ConceptKind.ATTRIBUTE, "以万元计的合同标的金额"),
    "C_REIMBURSE_AMOUNT": ("报销金额", ConceptKind.ATTRIBUTE, "以万元计的报销金额"),
    "C_REIMBURSE_DAYS": ("报销时限", ConceptKind.ATTRIBUTE, "自费用发生到报销的日数"),
    "C_SALARY_AMOUNT": ("年薪金额", ConceptKind.ATTRIBUTE, "以万元计的岗位年薪"),
    "C_HEADCOUNT_LIMIT": ("编制数", ConceptKind.ATTRIBUTE, "岗位编制数量"),
    "C_SEAL_AMOUNT": ("用印金额", ConceptKind.ATTRIBUTE, "以万元计的用印合同金额"),
    "C_SEAL_DAYS": ("用印时限", ConceptKind.ATTRIBUTE, "自申请到用印的日数"),
    "C_VEHICLE_PRICE": ("车辆价格", ConceptKind.ATTRIBUTE, "以万元计的购车价格"),
    "C_VEHICLE_SERVICE_YEARS": ("车辆使用年限", ConceptKind.ATTRIBUTE, "车辆已使用年数"),
    "C_VEHICLE_DAYS": ("调度时限", ConceptKind.ATTRIBUTE, "自申请到调度的日数"),
    "C_ARCHIVE_DAYS": ("归档时限", ConceptKind.ATTRIBUTE, "自形成到归档的日数"),
    "C_ARCHIVE_LEVEL": ("密级", ConceptKind.ATTRIBUTE, "档案的保密级别"),
    "C_COMPLIANCE_DAYS": ("合规时限", ConceptKind.ATTRIBUTE, "自发现到报告的日数"),
    "C_RISK_LEVEL": ("风险等级", ConceptKind.ATTRIBUTE, "合规事项的风险级别"),
    "C_RECTIFY_DAYS": ("整改时限", ConceptKind.ATTRIBUTE, "自发现到闭环的日数"),
    "C_FINDING_LEVEL": ("问题等级", ConceptKind.ATTRIBUTE, "审计发现的问题级别"),
    # 谓词 (条件)
    "A_CONTRACT_DRAFTED": ("合同已拟定", ConceptKind.PREDICATE, "合同文本已经拟定"),
    "A_LEGAL_CHECKED": ("已法务审查", ConceptKind.PREDICATE, "合同已经法务审查"),
    "A_FRAMEWORK_CONTRACT": ("框架合同", ConceptKind.PREDICATE, "属于公司框架合同"),
    "A_RECEIPT_ATTACHED": ("已附发票", ConceptKind.PREDICATE, "报销单附有发票"),
    "A_TRAVEL_EXPENSE": ("差旅费用", ConceptKind.PREDICATE, "属于差旅费用"),
    "A_EMERGENCY_EXPENSE": ("紧急支出", ConceptKind.PREDICATE, "属于紧急情况下的支出"),
    "A_ENTERTAINMENT_EXPENSE": ("业务招待费", ConceptKind.PREDICATE, "属于业务招待费用"),
    "A_BACKGROUND_CHECKED": ("已做背景审查", ConceptKind.PREDICATE, "候选人已完成背景审查"),
    "A_JOB_POSTED": ("岗位已发布", ConceptKind.PREDICATE, "招聘岗位已经发布"),
    "A_URGENT_HIRING": ("紧急招聘", ConceptKind.PREDICATE, "属于紧急招聘情形"),
    "A_JOB_ARCHIVED": ("岗位已归档", ConceptKind.PREDICATE, "招聘岗位已经归档"),
    "A_SEAL_APPROVED": ("用印已审批", ConceptKind.PREDICATE, "用印申请已获批准"),
    "A_SEAL_APPLIED": ("用印已办理", ConceptKind.PREDICATE, "用印手续已经办理"),
    "A_SEAL_LOST": ("印章遗失", ConceptKind.PREDICATE, "发生印章遗失情形"),
    "A_DRIVER_QUALIFIED": ("驾驶员合格", ConceptKind.PREDICATE, "驾驶员具备驾驶资格"),
    "A_VEHICLE_DISPATCHED": ("车辆已调度", ConceptKind.PREDICATE, "车辆已经完成调度"),
    "A_VEHICLE_DISPOSED": ("车辆已处置", ConceptKind.PREDICATE, "车辆已经处置"),
    "A_ASSET_APPROVED": ("资产处置已批准", ConceptKind.PREDICATE, "资产处置已经批准"),
    "A_ACCIDENT_OCCURRED": ("发生事故", ConceptKind.PREDICATE, "发生车辆事故"),
    "A_BORROW_APPROVED": ("借阅已批准", ConceptKind.PREDICATE, "档案借阅已经批准"),
    "A_ARCHIVE_SCANNED": ("档案已扫描", ConceptKind.PREDICATE, "档案已经扫描入系统"),
    "A_CONFIDENTIAL_ARCHIVE": ("涉密档案", ConceptKind.PREDICATE, "属于涉密档案"),
    "A_RISK_ASSESSED": ("风险已评估", ConceptKind.PREDICATE, "风险已经评估"),
    "A_RISK_IDENTIFIED": ("风险已识别", ConceptKind.PREDICATE, "风险已经识别"),
    "A_MITIGATION_SET": ("措施已确定", ConceptKind.PREDICATE, "风险应对措施已经确定"),
    "A_OPEN_TEXT_RISK": ("开放式风险", ConceptKind.PREDICATE, "属于开放式表述的风险"),
    "A_ROOT_CAUSE_ANALYZED": ("已分析根因", ConceptKind.PREDICATE, "已经完成根因分析"),
    "A_FINDING_ISSUED": ("审计发现已出具", ConceptKind.PREDICATE, "审计发现已经出具"),
    "A_OPEN_TEXT_FINDING": ("开放式问题", ConceptKind.PREDICATE, "属于开放式表述的审计问题"),
    # 行为 (结论)
    "A_SIGNED_BY_LEGAL": ("经法务审查后签署", ConceptKind.ACTION, "合同由法务审查后签署"),
    "A_SIGNED_BY_DEPT": ("经部门负责人签署", ConceptKind.ACTION, "合同由部门负责人签署"),
    "A_SIGNED_BY_GM": ("经分管总经理签署", ConceptKind.ACTION, "合同由分管总经理签署"),
    "A_CONTRACT_SIGNED": ("签订合同", ConceptKind.ACTION, "合同被签订"),
    "A_ARCHIVED": ("完成归档", ConceptKind.ACTION, "事项被归档"),
    "A_REIMBURSED": ("完成报销", ConceptKind.ACTION, "报销被支付"),
    "A_ADVANCE_PAID": ("预付借款", ConceptKind.ACTION, "紧急支出先��付款"),
    "A_APPROVED_BY_FINANCE": ("经财务负责人审批", ConceptKind.ACTION, "报销经财务负责人审批"),
    "A_APPROVED_BY_GM": ("经分管总经理批准", ConceptKind.ACTION, "事项经分管总经理批准"),
    "A_APPROVED_BY_HR": ("经人力资源负责人批准", ConceptKind.ACTION, "事项经人力资源负责人批准"),
    "A_RECRUIT_APPROVED": ("招聘已审批", ConceptKind.ACTION, "招聘事项获得批准"),
    "A_OFFER_ISSUED": ("发出录用通知", ConceptKind.ACTION, "录用通知被发出"),
    "A_INTERVIEW_DONE": ("完成面试", ConceptKind.ACTION, "面试已完成"),
    "A_HIRING_CLOSED": ("关闭招聘流程", ConceptKind.ACTION, "招聘流程被关闭"),
    "A_SEAL_APPROVED_BY_GM": ("用印经分管总经理批准", ConceptKind.ACTION, "用印申请经分管总经理批准"),
    "A_SEAL_APPROVED_BY_DEPT": ("用印经部门负责人批准", ConceptKind.ACTION, "用印申请经部门负责人批准"),
    "A_SEAL_APPROVED": ("用印申请已批准", ConceptKind.ACTION, "用印申请获得批准"),
    "A_SEAL_USED": ("实际用印", ConceptKind.ACTION, "公章被实际使用"),
    "A_SEAL_SCAN_ARCHIVED": ("用印件扫描归档", ConceptKind.ACTION, "用印件被扫描归档"),
    "A_LOSS_REPORTED": ("报告遗失", ConceptKind.ACTION, "印章遗失被报告"),
    "A_VEHICLE_APPROVED_BY_GM": ("购车经分管总经理批准", ConceptKind.ACTION, "购车经分管总经理批准"),
    "A_VEHICLE_MAINTAINED": ("完成车辆保养", ConceptKind.ACTION, "车辆完成保养"),
    "A_VEHICLE_DISPATCHED": ("调度车辆", ConceptKind.ACTION, "车辆被调度"),
    "A_DISPATCH_LOGGED": ("登记调度记录", ConceptKind.ACTION, "调度记录被登记"),
    "A_VEHICLE_TRANSFERRED": ("办理车辆过户", ConceptKind.ACTION, "车辆完成过户"),
    "A_DISPATCH_APPROVED": ("调度申请已批准", ConceptKind.ACTION, "调度申请获得批准"),
    "A_ACCIDENT_REPORTED": ("报告事故", ConceptKind.ACTION, "事故被报告"),
    "A_ARCHIVE_BORROWED": ("借出档案", ConceptKind.ACTION, "档案被借出"),
    "A_ARCHIVE_INDEXED": ("建立档案索引", ConceptKind.ACTION, "档案索引被建立"),
    "A_BORROW_APPROVED_BY_GM": ("借阅经分管总经理批准", ConceptKind.ACTION, "借阅经分管总经理批准"),
    "A_BORROW_APPROVED_BY_DEPT": ("借阅经部门负责人批准", ConceptKind.ACTION, "借阅经部门负责人批准"),
    "A_ARCHIVE_RETURNED": ("归还档案", ConceptKind.ACTION, "档案被归还"),
    "A_COMPLIANCE_REPORTED": ("报告合规事项", ConceptKind.ACTION, "合规事项被报告"),
    "A_COMPLIANCE_ACTION_TAKEN": ("落实合规措施", ConceptKind.ACTION, "合规措施被落实"),
    "A_RISK_REGISTERED": ("登记风险", ConceptKind.ACTION, "风险被登记"),
    "A_RISK_CLOSED": ("关闭风险", ConceptKind.ACTION, "风险被关闭"),
    "A_RECTIFY_CLOSED": ("整改闭环", ConceptKind.ACTION, "整改被闭环"),
    "A_RECTIFY_PLANNED": ("制定整改方案", ConceptKind.ACTION, "整改方案被制定"),
    "A_RECTIFY_DELAYED": ("批准延期整改", ConceptKind.ACTION, "整改延期被批准"),
}

#: 属性概念的单位族 (决定 typed AST 的返回类型)
ATTRIBUTE_UNITS: dict = {
    "C_CONTRACT_AMOUNT": "money",
    "C_REIMBURSE_AMOUNT": "money",
    "C_REIMBURSE_DAYS": "day",
    "C_SALARY_AMOUNT": "money",
    "C_HEADCOUNT_LIMIT": "count",
    "C_SEAL_AMOUNT": "money",
    "C_SEAL_DAYS": "day",
    "C_VEHICLE_PRICE": "money",
    "C_VEHICLE_SERVICE_YEARS": "year",
    "C_VEHICLE_DAYS": "day",
    "C_ARCHIVE_DAYS": "day",
    "C_ARCHIVE_LEVEL": "count",
    "C_COMPLIANCE_DAYS": "day",
    "C_RISK_LEVEL": "count",
    "C_RECTIFY_DAYS": "day",
    "C_FINDING_LEVEL": "count",
}

#: 原文单位 -> IR 单位 ("级" 不是求解器支持的单位, 归一为计数)
IR_UNIT: dict = {"级": "个"}


def _ir_unit(unit: str) -> str:
    return IR_UNIT.get(unit, unit)


#: 多义务现象的第二条行为 (按概念族固定, 保证 gold IR 稳定)
SECOND_ACTION: dict[str, str] = {
    "contract": "A_ARCHIVED",
    "expense": "A_ARCHIVED",
    "hiring": "A_INTERVIEW_DONE",
    "seal": "A_SEAL_SCAN_ARCHIVED",
    "vehicle": "A_DISPATCH_LOGGED",
    "archive": "A_ARCHIVE_INDEXED",
    "compliance": "A_RISK_REGISTERED",
    "audit": "A_RECTIFY_PLANNED",
}

#: 例外现象的例外条件 (按概念族固定)
EXCEPTION_CONDITION: dict[str, str] = {
    "contract": "A_FRAMEWORK_CONTRACT",
    "expense": "A_EMERGENCY_EXPENSE",
    "hiring": "A_URGENT_HIRING",
    "seal": "A_FRAMEWORK_CONTRACT",
    "vehicle": "A_URGENT_HIRING",
    "archive": "A_EMERGENCY_EXPENSE",
    "compliance": "A_EMERGENCY_EXPENSE",
    "audit": "A_URGENT_HIRING",
}
def _name(concept_id: str) -> str:
    entry = CONCEPT_NAMES.get(concept_id)
    return entry[0] if entry else concept_id

def _kind(concept_id: str) -> ConceptKind:
    entry = CONCEPT_NAMES.get(concept_id)
    return entry[1] if entry else ConceptKind.PREDICATE

def _concept(concept_id: str) -> Concept:
    name, kind, definition = CONCEPT_NAMES[concept_id]
    # 谓词与行为概念都带一个实体参数: gold IR 里它们都作用在条款主体上
    params = (("x", ENTITY),) if kind in (
        ConceptKind.ACTION, ConceptKind.ATTRIBUTE, ConceptKind.PREDICATE
    ) else ()
    returns = BOOL
    if kind is ConceptKind.ATTRIBUTE:
        unit = ATTRIBUTE_UNITS.get(concept_id, "count")
        if unit == "money":
            returns = ValueType(kind=ExprTypeKind.RATIONAL, unit="fen")
        elif unit in ("day", "year"):
            returns = ValueType(kind=ExprTypeKind.DURATION, unit=unit)
        else:
            returns = ValueType(kind=ExprTypeKind.INT)
    signature = None
    if params:
        signature = Signature(
            params=tuple(ParamSpec(name=name, type=ENTITY) for name, _ in params),
            returns=returns,
        )
    return Concept(
        id=concept_id,
        kind=kind,
        canonical_name=name,
        definition=definition,
        aliases=(),
        signature=signature,
        status=InterpretationStatus.VALIDATED,
    )

def build_registry() -> RegistrySnapshot:
    """盲测集自己的概念库 (与旧集完全不同的概念族)。"""
    concepts = tuple(_concept(cid) for cid in sorted(CONCEPT_NAMES))
    snap = RegistrySnapshot(revision=1, concepts=concepts)
    return snap.model_copy(update={"snapshot_hash": snapshot_hash(snap)})

BLIND_REGISTRY: RegistrySnapshot = build_registry()


def _condition_phrase(node) -> tuple:
    """条件的自然语言表述 + 涉及的概念 + 用于构造案例的事实。"""
    kind = node[0]
    if kind == "cmp":
        _, op, attr, value, unit = node
        text = _name(attr) + _OP_CN[op] + str(value) + unit
        facts = {"kind": "cmp", "op": op, "value": value, "unit": unit, "attr": attr}
        return text, [attr], facts
    if kind == "scope":
        _, concept = node
        return _name(concept), [concept], {"kind": "scope", "concept": concept}
    if kind == "bool":
        _, concept = node
        return _name(concept), [concept], {"kind": "bool", "concept": concept}
    if kind == "not":
        inner, concepts, facts = _condition_phrase(node[1])
        return "未经" + inner, concepts, {"kind": "not", "inner": facts}
    if kind == "and":
        left, lc, lf = _condition_phrase(node[1])
        right, rc, rf = _condition_phrase(node[2])
        return left + "且" + right, lc + rc, {"kind": "and", "left": lf, "right": rf}
    if kind == "or":
        left, lc, lf = _condition_phrase(node[1])
        right, rc, rf = _condition_phrase(node[2])
        return left + "或" + right, lc + rc, {"kind": "or", "left": lf, "right": rf}
    if kind == "implies":
        left, lc, lf = _condition_phrase(node[1])
        right, rc, rf = _condition_phrase(node[2])
        return left + "的情形下，" + right + "的", lc + rc, {"kind": "implies", "left": lf, "right": rf}
    raise ValueError("unknown condition node " + repr(node))

def render_text(spec: dict) -> str:
    """按规格生成条款原文。"""
    extras = spec.get("extras", ())
    condition_text, _, _ = _condition_phrase(spec["condition"])
    subject = _name(spec["subject"])
    action = _name(spec["consequent"][1])
    modality = spec["modality"]
    if spec["condition"][0] == "implies":
        _, _, facts = _condition_phrase(spec["condition"])
        right_text = _name(facts["right"]["concept"])
        parts = [
            condition_text + "，才" + _MODALITY_CN[modality] + action
            + "。"
        ]
        if "multi" in extras:
            parts.append("并且" + _MODALITY_CN[modality] + _name(SECOND_ACTION[spec["family"]]) + "。")
        if "exception" in extras:
            parts.append("但" + _name(EXCEPTION_CONDITION[spec["family"]]) + "的情形除外。")
        return "".join(parts)
    if "open" in extras:
        body = "原则上" + _MODALITY_CN[modality] + action
        return condition_text + "的，" + body + "。"
    parts = [condition_text + "的，" + _MODALITY_CN[modality] + action]
    if "or" in extras:
        parts[0] += "或者" + _name(SECOND_ACTION[spec["family"]])
    parts[0] += "。"
    if "multi" in extras:
        parts.append("并且" + _MODALITY_CN[modality] + _name(SECOND_ACTION[spec["family"]]) + "。")
    if "exception" in extras:
        parts.append("但" + _name(EXCEPTION_CONDITION[spec["family"]]) + "的情形除外。")
    return "".join(parts)


def build_slots(spec: dict) -> dict:
    """gold 关键槽 (与旧集同口径)。"""
    _, condition_concepts, _ = _condition_phrase(spec["condition"])
    consequent_concept = spec["consequent"][1]
    if spec["condition"][0] == "implies":
        condition_concepts = [spec["condition"][2][1]]
    slots: dict = {
        "modality": {spec["modality"]},
        "action": {consequent_concept},
        "scope_concept": {spec["subject"]},
        "condition_concept": set(condition_concepts),
        "proposition_concept": set(condition_concepts) | {consequent_concept},
        "binder_type": {spec["subject"]},
    }
    extras = spec.get("extras", ())
    if "multi" in extras or "or" in extras:
        second = SECOND_ACTION[spec["family"]]
        slots["action"].add(second)
        slots["proposition_concept"].add(second)
    if "exception" in extras:
        exception_concept = EXCEPTION_CONDITION[spec["family"]]
        slots["condition_concept"].add(exception_concept)
        slots["proposition_concept"].add(exception_concept)
    condition = spec["condition"]
    if condition[0] == "cmp":
        ir_unit = _ir_unit(condition[4])
        slots["threshold"] = {str(condition[3]) + ir_unit}
        if condition[4] in ("日", "天"):
            slots["temporal"] = {str(condition[3]) + ir_unit}
    kind = condition[0]
    if kind == "and":
        slots["connective"] = {"and"}
    elif kind == "or":
        slots["connective"] = {"or"}
    elif kind == "implies":
        slots["connective"] = {"implies"}
    elif kind == "not":
        slots["connective"] = {"not"}
    else:
        slots["connective"] = {"single"}
    return {name: frozenset(values) for name, values in slots.items()}

ENTITY_KEY = "X1"


def _scaled(value: float, unit: str) -> int:
    """把事实里的数值换算成求解器使用的单位 (金额统一为分)。

    直接复用编译器的单位换算表, 避免评测侧与编译侧两套口径。
    """
    from policy_comparison.compiler.units import money_in_fen

    if unit in ("元", "万元", "千元"):
        converted = money_in_fen(value, unit)
        if converted is not None:
            return converted
    return int(value)


def _cmp_value(op: str, threshold: int, satisfied: bool) -> int:
    """给出满足/不满足比较的数值 (必须在阈值两侧)。"""
    if op in ("gt", "ge"):
        return threshold + 1 if satisfied else threshold - 1
    if op in ("lt", "le"):
        return threshold if satisfied else threshold + 1
    if op == "eq":
        return threshold if satisfied else threshold + 1
    return threshold + 1 if satisfied else threshold - 1


def _facts_for(node, satisfied: bool, values: dict) -> None:
    """按条件节点写入事实 (satisfied 表示条件成立)。"""
    kind = node["kind"]
    if kind == "cmp":
        raw = _cmp_value(node["op"], node["value"], satisfied)
        scaled = _scaled(raw, node["unit"])
        values.setdefault(node["attr"], {})[ENTITY_KEY] = scaled
    elif kind in ("scope", "bool"):
        values.setdefault(node["concept"], {})[ENTITY_KEY] = satisfied
    elif kind == "not":
        _facts_for(node["inner"], not satisfied, values)
    elif kind == "and":
        _facts_for(node["left"], satisfied, values)
        _facts_for(node["right"], satisfied, values)
    elif kind == "or":
        # 或: 成立时左真右假; 不成立时两边都假
        _facts_for(node["left"], satisfied, values)
        _facts_for(node["right"], False, values)
    elif kind == "implies":
        _facts_for(node["left"], True, values)
        _facts_for(node["right"], satisfied, values)
        if not satisfied:
            values.setdefault(node["left"]["concept"], {})[ENTITY_KEY] = False


def build_cases(spec: dict) -> tuple:
    """行为案例: 正例 / 反例 / 不适用, 每个案例都能由事实直接判定。"""
    _, _, condition_facts = _condition_phrase(spec["condition"])
    modality = spec["modality"]
    extras = spec.get("extras", ())
    action = spec["consequent"][1]
    second = SECOND_ACTION[spec["family"]]
    exception_concept = EXCEPTION_CONDITION[spec["family"]]
    binder = spec["binder"]
    cases = []

    def _with_exception(values: dict, applies: bool) -> dict:
        if "exception" in extras:
            values.setdefault(exception_concept, {})[ENTITY_KEY] = applies
        return values

    # 案例 1: 条件成立且行为完成
    values: dict = {}
    _facts_for(condition_facts, True, values)
    values.setdefault(action, {})[ENTITY_KEY] = True
    if "or" in extras:
        values.setdefault(second, {})[ENTITY_KEY] = False
    if "multi" in extras:
        values.setdefault(second, {})[ENTITY_KEY] = True
    expected = "violation" if modality == "prohibition" else "satisfaction"
    cases.append((expected, _with_exception(values, False)))

    # 案例 2: 条件成立但行为未完成 (义务=违反, 禁止=未发生)
    values = {}
    _facts_for(condition_facts, True, values)
    values.setdefault(action, {})[ENTITY_KEY] = False
    if "or" in extras:
        values.setdefault(second, {})[ENTITY_KEY] = False
    if "multi" in extras:
        values.setdefault(second, {})[ENTITY_KEY] = False
    if modality == "obligation":
        cases.append(("violation", _with_exception(values, False)))
    elif modality == "prohibition":
        cases.append(("satisfaction", _with_exception(values, False)))
    else:
        cases.append(("satisfaction", _with_exception(values, False)))

    # 案例 3: 条件不成立 -> 规则不适用
    values = {}
    _facts_for(condition_facts, False, values)
    values.setdefault(action, {})[ENTITY_KEY] = True
    if "multi" in extras:
        values.setdefault(second, {})[ENTITY_KEY] = True
    cases.append(("inactive", _with_exception(values, False)))

    if "exception" in extras:
        # 案例 4: 例外成立 -> 规则不适用
        values = {}
        _facts_for(condition_facts, True, values)
        values.setdefault(action, {})[ENTITY_KEY] = False
        values.setdefault(exception_concept, {})[ENTITY_KEY] = True
        cases.append(("inactive", values))

    out = []
    for index, (expected, values) in enumerate(cases, start=1):
        out.append(
            {
                "id": spec["id"] + "-c" + str(index),
                "kind": "negative" if expected == "violation" else ("inactive" if expected == "inactive" else "positive"),
                "binders": {binder: ENTITY_KEY},
                "facts": values,
                "expected": expected,
            }
        )
    return tuple(out)

def _atom(node, binder: str = "x") -> dict:
    """把规格里的条件节点翻译成 gold IR 的原子。"""
    kind = node[0]
    if kind == "cmp":
        _, op, attr, value, unit = node
        return {"kind": "compare", "op": op,
                "left": {"kind": "concept", "symbol": attr,
                         "args": [{"kind": "binder", "name": binder}]},
                "right": {"kind": "number", "value": value, "unit": _ir_unit(unit)}}
    if kind in ("scope", "bool"):
        return {"kind": "concept", "symbol": node[1],
                "args": [{"kind": "binder", "name": binder}]}
    if kind == "not":
        return {"kind": "not", "arg": _atom(node[1], binder)}
    if kind == "and":
        return {"kind": "and", "args": [_atom(node[1], binder), _atom(node[2], binder)]}
    if kind == "or":
        return {"kind": "or", "args": [_atom(node[1], binder), _atom(node[2], binder)]}
    if kind == "implies":
        return {"kind": "implies", "left": _atom(node[1], binder), "right": _atom(node[2], binder)}
    raise ValueError("unknown condition node " + repr(node))


def _concept_atom(symbol: str, binder: str = "x") -> dict:
    return {"kind": "concept", "symbol": symbol,
            "args": [{"kind": "binder", "name": binder}]}


def _fill_evidence(node, quote: str):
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
        return [_fill_evidence(value, quote) for value in node]
    return node


def build_gold_ir(spec: dict, text: str) -> list:
    """gold IR (声明式), 供确定性编译与双向蕴含验证使用。"""
    extras = spec.get("extras", ())
    action = spec["consequent"][1]
    second = SECOND_ACTION[spec["family"]]
    exception_concept = EXCEPTION_CONDITION[spec["family"]]
    binder = spec["binder"]
    sentences = [part for part in text.split("。") if part]
    evidence = sentences[0]
    consequent = _concept_atom(action, binder)
    if "or" in extras:
        consequent = {"kind": "or", "args": [_concept_atom(action, binder), _concept_atom(second, binder)]}
    scope = None
    condition = _atom(spec["condition"], binder)
    if spec["condition"][0] == "implies":
        scope = _concept_atom(spec["condition"][1][1], binder)
        condition = _concept_atom(spec["condition"][2][1], binder)
        consequent = {
            "kind": "implies",
            "left": _concept_atom(spec["condition"][2][1], binder),
            "right": consequent,
        }
    norm = {
        "draft_id": "n1",
        "modality": spec["modality"],
        "evidence": evidence,
        "binders": [{"name": binder, "concept": spec["subject"]}],
        "scope": scope,
        "condition": condition,
        "consequent": consequent,
        "exceptions": [],
        "priority_refs": [],
        "carrier": None,
        "carrier_evidence": "",
        "unresolved": [],
    }
    norm = _fill_evidence(norm, evidence)
    norms = [norm]
    if "multi" in extras:
        second_evidence = sentences[1] if len(sentences) > 1 else evidence
        second_norm = _fill_evidence(dict(norm), second_evidence)
        second_norm["draft_id"] = "n2"
        second_norm["evidence"] = second_evidence
        second_norm["consequent"] = _concept_atom(second, binder)
        norms.append(second_norm)
    if "exception" in extras:
        exception_evidence = sentences[-1] if len(sentences) > 1 else evidence
        norm["exceptions"] = [_fill_evidence({
            "id": "e1",
            "condition": _concept_atom(exception_concept, binder),
            "covers": ["n1"],
            "evidence": exception_evidence,
        }, exception_evidence)]
    if "open" in extras:
        norm["unresolved"] = ["开放式表述, 无法精确表达"]
    return norms


class BlindItem:
    """盲测集里的一条条款。"""

    __slots__ = ("id", "family", "doc", "text", "path", "slots", "cases",
                 "spec", "expect_compilable")

    def __init__(self, spec: dict, text: str, slots: dict, cases: tuple):
        self.id = spec["id"]
        self.family = spec["family"]
        self.doc = spec["doc"]
        self.text = text
        self.path = tuple(spec["path"])
        self.slots = slots
        self.cases = cases
        self.spec = spec
        self.expect_compilable = "open" not in spec.get("extras", ())


def build_items() -> tuple:
    out = []
    for spec in BLIND_SPECS:
        text = render_text(spec)
        slots = build_slots(spec)
        cases = build_cases(spec)
        out.append(BlindItem(spec, text, slots, cases))
    return tuple(out)


BLIND_ITEMS: tuple = build_items()
BLIND_CASES: tuple = tuple(case for item in BLIND_ITEMS for case in item.cases)
BLIND_IR: dict = {
    item.id: build_gold_ir(item.spec, item.text) for item in BLIND_ITEMS
}


def gold_draft(item_id: str):
    """The human gold IR of one blind clause, as a compilable draft.

    Shared by the blind-set self-check and the blind-set model re-verification
    script, so that both use exactly the same gold IR and the same conversion.
    """
    from policy_comparison.compiler.draft import CompileDraft, DraftNorm

    norms = []
    for spec in BLIND_IR[item_id]:
        data = dict(spec)
        data["exceptions"] = [
            {
                "id": exc["id"],
                "condition": exc["condition"],
                "covers": tuple(exc["covers"]),
                "evidence": exc["evidence"],
            }
            for exc in spec["exceptions"]
        ]
        data["priority_refs"] = tuple(spec["priority_refs"])
        data["unresolved"] = tuple(spec["unresolved"])
        data["carrier_concept"] = data.pop("carrier", None)
        data["carrier_evidence"] = data.pop("carrier_evidence", "")
        norms.append(DraftNorm.model_validate(data))
    return CompileDraft(norms=tuple(norms))


def blind_item_to_item(blind):
    """One blind clause as an IR Item (same shape as the old gold set)."""
    from policy_comparison.schemas import Item, Side, SourceSpan

    return Item(
        id=blind.id,
        side=Side.EXTERNAL,
        doc_id=blind.doc,
        doc_version="v1",
        article_path=blind.path,
        text=blind.text,
        source_span=SourceSpan(start=0, end=len(blind.text)),
        content_hash=blind.id,
    )


def blind_fingerprint() -> str:
    """盲测集冻结指纹 (sha256)。指纹变化 = 换了测试集。"""
    payload = json.dumps(
        {
            "items": [
                {
                    "id": item.id,
                    "doc": item.doc,
                    "family": item.family,
                    "text": item.text,
                    "path": list(item.path),
                    "slots": {k: sorted(v) for k, v in item.slots.items()},
                    "cases": [
                        {
                            "id": case["id"],
                            "expected": case["expected"],
                            "binders": case["binders"],
                            "facts": case["facts"],
                        }
                        for case in item.cases
                    ],
                }
                for item in BLIND_ITEMS
            ],
            "ir": BLIND_IR,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


FINGERPRINT = blind_fingerprint()
