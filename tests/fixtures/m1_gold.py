"""The frozen gold set of Issue #2 / M1 (>= 100 mentions, >= 50 concepts).

The data in this module is **synthetic**: every clause below was written for
this evaluation, so nothing that belongs to a customer or to the enterprise
leaves the repository.  The prior implementation supplied explicit expected concept nodes, mention
bindings and pairwise relations. The fixture is independent of predictions
from the system under test. Independent human authorship and verification
require separate provenance that this fixture does not carry.

Design rules that the set follows (Doc/01):

* one concept family per document; the dev/test split is by family, so no
  synonym family straddles the split (no synonym leakage);
* every gold *equivalent* pair carries an explicit definitional identity:
  the two surfaces occur in definitional clauses that carry the very same
  definition text.  That is the evidence Doc/01 asks for before an edge may
  be promoted to validated;
* the phenomena required by the acceptance list are covered explicitly:
  synonym, near-synonym that is *not* equivalent, subsumption, mutual
  exclusion, homonym (same surface, different meaning), a brand new concept,
  a compound expression and a cross-clause definition;
* within one family a surface is used in exactly one clause pattern, so that
  the extractor cannot produce two concepts with the same name but a
  different kind for the same word.
"""
from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "GoldConcept",
    "GoldFamily",
    "GoldItem",
    "GoldMention",
    "GoldRelation",
    "FAMILIES",
    "PHENOMENA",
    "gold_concepts",
    "gold_mentions",
    "gold_relations",
    "gold_items",
    "gold_families",
    "split_of",
]

#: the phenomenon classes that the acceptance list requires
PHENOMENA = (
    "synonym",              # two surfaces, one meaning
    "near_synonym",         # two surfaces, close but not equivalent
    "subsumption",          # one surface is contained in the other
    "mutual_exclusion",     # the two cannot hold at the same time
    "homonym",              # one surface, two meanings
    "new_concept",          # a concept that no other clause defines
    "compound",             # a composed multi-word expression
    "cross_clause",         # the definition lives in another clause
)


@dataclass(frozen=True)
class GoldConcept:
    """One node of the gold ontology."""

    id: str
    name: str
    kind: str
    definition: str = ""
    scope: str = ""
    aliases: tuple[str, ...] = ()
    family: str = ""
    split: str = ""
    #: the phenomenon class this concept demonstrates (see PHENOMENA)
    phenomenon: str = ""


@dataclass(frozen=True)
class GoldMention:
    """One surface occurrence in one synthetic clause."""

    id: str
    item_id: str
    surface: str
    concept_id: str
    family: str = ""
    split: str = ""


@dataclass(frozen=True)
class GoldRelation:
    """One pairwise relation between two gold concepts."""

    type: str
    lhs: str
    rhs: str
    phenomenon: str
    reasoning: str = ""
    family: str = ""
    split: str = ""


@dataclass(frozen=True)
class GoldItem:
    """One synthetic clause of a family."""

    id: str
    doc_id: str
    text: str
    family: str = ""
    split: str = ""
    scope_facets: tuple[str, ...] = ()


@dataclass(frozen=True)
class GoldFamily:
    """One concept family: its document, its concepts and its annotations."""

    family: str
    split: str
    title: str
    concepts: tuple[GoldConcept, ...] = ()
    mentions: tuple[GoldMention, ...] = ()
    relations: tuple[GoldRelation, ...] = ()
    items: tuple[GoldItem, ...] = ()


# --------------------------------------------------------------------------
# the families
# --------------------------------------------------------------------------
# Every family below was written by hand for this evaluation.  The reasoning
# of each relation is recorded in the ``reasoning`` field of the relation and
# in the comment above the family.

_FAMILY_DEV: tuple[GoldFamily, ...] = (
    # ---------------------------------------------------------------- F01
    # 资金与预算管理.  Covers: synonym (01/02), near synonym that is *not*
    # equivalent (01/04), mutual exclusion (07/08), a brand new concept (06)
    # and a role.
    GoldFamily(
        family="F01",
        split="dev",
        title="资金与预算管理",
        concepts=(
            GoldConcept("GC-F01-01", "资金来源已落实", "predicate",
                        "建设资金来源已经落实且必须可追溯", family="F01", split="dev"),
            GoldConcept("GC-F01-02", "资金来源落实到位", "predicate",
                        "建设资金来源已经落实且必须可追溯", family="F01", split="dev",
                        phenomenon="synonym"),
            GoldConcept("GC-F01-03", "预算已下达", "predicate",
                        "预算已经正式下达并必须严格执行", family="F01", split="dev"),
            GoldConcept("GC-F01-04", "资金来源已到位", "predicate",
                        "建设资金来源已经到位且必须可追溯", family="F01", split="dev",
                        phenomenon="near_synonym"),
            GoldConcept("GC-F01-05", "资金计划", "object_type",
                        "企业年度资金计划", family="F01", split="dev"),
            GoldConcept("GC-F01-06", "资金到位率", "attribute",
                        "资金到位金额占预算的比例", family="F01", split="dev",
                        phenomenon="new_concept"),
            GoldConcept("GC-F01-07", "外部资金", "entity_type",
                        "来源与企业内部资金互斥的资金", family="F01", split="dev",
                        phenomenon="mutual_exclusion"),
            GoldConcept("GC-F01-08", "企业内部资金", "entity_type",
                        "与外部资金互斥的资金", family="F01", split="dev",
                        phenomenon="mutual_exclusion"),
            GoldConcept("GC-F01-09", "资金支付", "object_type",
                        "建设资金的对外支付事项", family="F01", split="dev"),
            GoldConcept("GC-F01-10", "资金归口部门", "role",
                        "负责资金归口管理的部门", family="F01", split="dev"),
        ),
        mentions=(
            GoldMention("GM-F01-01", "F01-I1", "资金来源已落实", "GC-F01-01", "F01", "dev"),
            GoldMention("GM-F01-02", "F01-I2", "资金来源落实到位", "GC-F01-02", "F01", "dev"),
            GoldMention("GM-F01-03", "F01-I3", "预算已下达", "GC-F01-03", "F01", "dev"),
            GoldMention("GM-F01-04", "F01-I4", "资金来源已到位", "GC-F01-04", "F01", "dev"),
            GoldMention("GM-F01-05", "F01-I5", "资金计划", "GC-F01-05", "F01", "dev"),
            GoldMention("GM-F01-06", "F01-I6", "资金到位率", "GC-F01-06", "F01", "dev"),
            GoldMention("GM-F01-07", "F01-I7", "外部资金", "GC-F01-07", "F01", "dev"),
            GoldMention("GM-F01-08", "F01-I8", "企业内部资金", "GC-F01-08", "F01", "dev"),
            GoldMention("GM-F01-09", "F01-I9", "资金支付", "GC-F01-09", "F01", "dev"),
            GoldMention("GM-F01-10", "F01-I10", "资金归口部门", "GC-F01-10", "F01", "dev"),
        ),
        relations=(
            GoldRelation("equivalent", "GC-F01-01", "GC-F01-02", "synonym",
                         "两条定义逐字相同，均为建设资金来源已经落实且必须可追溯",
                         "F01", "dev"),
            GoldRelation("related", "GC-F01-01", "GC-F01-04", "near_synonym",
                         "资金来源已到位与资金来源已落实高度接近但定义不同，不能合并",
                         "F01", "dev"),
            GoldRelation("disjoint", "GC-F01-07", "GC-F01-08", "mutual_exclusion",
                         "外部资金与企业内部资金的定义互相声明互斥",
                         "F01", "dev"),
        ),
        items=(
            GoldItem("F01-I1", "SYN-F01",
                     "本办法所称资金来源已落实，是指建设资金来源已经落实且必须可追溯。",
                     "F01", "dev"),
            GoldItem("F01-I2", "SYN-F01",
                     "本办法所称资金来源落实到位，是指建设资金来源已经落实且必须可追溯。",
                     "F01", "dev"),
            GoldItem("F01-I3", "SYN-F01",
                     "预算已下达，是指预算已经正式下达并必须严格执行。",
                     "F01", "dev"),
            GoldItem("F01-I4", "SYN-F01",
                     "资金来源已到位，是指建设资金来源已经到位且必须可追溯。",
                     "F01", "dev"),
            GoldItem("F01-I5", "SYN-F01", "资金计划，是指企业年度资金计划。", "F01", "dev"),
            GoldItem("F01-I6", "SYN-F01",
                     "资金到位率，是指资金到位金额占预算的比例。", "F01", "dev"),
            GoldItem("F01-I7", "SYN-F01",
                     "外部资金，是指来源与企业内部资金互斥的资金。", "F01", "dev"),
            GoldItem("F01-I8", "SYN-F01",
                     "企业内部资金，是指与外部资金互斥的资金。", "F01", "dev"),
            GoldItem("F01-I9", "SYN-F01", "资金支付，是指建设资金的对外支付事项。", "F01", "dev"),
            GoldItem("F01-I10", "SYN-F01",
                     "由资金归口部门负责年度资金计划编制。", "F01", "dev"),
        ),
    ),
    # ---------------------------------------------------------------- F02
    # 审批与授权.  Covers: homonym (01/02, the same surface with two
    # meanings), subsumption (03/10 and 08/10), a synonym (05/06) and a
    # compound expression (07).
    GoldFamily(
        family="F02",
        split="dev",
        title="审批与授权",
        concepts=(
            GoldConcept("GC-F02-01", "审批", "action",
                        "针对预算事项实施的审批行为", family="F02", split="dev",
                        phenomenon="homonym"),
            GoldConcept("GC-F02-02", "审批", "action",
                        "针对合同事项实施的审批行为", family="F02", split="dev",
                        phenomenon="homonym"),
            GoldConcept("GC-F02-03", "专项审批", "action",
                        "针对特定事项开展的专项审批行为", family="F02", split="dev",
                        phenomenon="subsumption"),
            GoldConcept("GC-F02-04", "审批权限", "attribute",
                        "不同层级审批主体的权限范围", family="F02", split="dev"),
            GoldConcept("GC-F02-05", "合同审核通过", "predicate",
                        "合同条款审核已经通过", family="F02", split="dev"),
            GoldConcept("GC-F02-06", "合同审核合格", "predicate",
                        "合同条款审核已经通过", family="F02", split="dev",
                        phenomenon="synonym"),
            GoldConcept("GC-F02-07", "审批授权书", "object_type",
                        "授予审批权限的书面文件", family="F02", split="dev",
                        phenomenon="compound"),
            GoldConcept("GC-F02-08", "会签", "action",
                        "由多个部门共同参与的审批方式", family="F02", split="dev"),
            GoldConcept("GC-F02-09", "授权审批", "action",
                        "在授权范围内开展的审批行为", family="F02", split="dev"),
            GoldConcept("GC-F02-10", "审批方式", "entity_type",
                        "审批方式，包括专项审批与会签", family="F02", split="dev"),
        ),
        mentions=(
            GoldMention("GM-F02-01", "F02-I1", "审批", "GC-F02-01", "F02", "dev"),
            GoldMention("GM-F02-02", "F02-I2", "审批", "GC-F02-02", "F02", "dev"),
            GoldMention("GM-F02-03", "F02-I3", "专项审批", "GC-F02-03", "F02", "dev"),
            GoldMention("GM-F02-04", "F02-I4", "审批权限", "GC-F02-04", "F02", "dev"),
            GoldMention("GM-F02-05", "F02-I5", "合同审核通过", "GC-F02-05", "F02", "dev"),
            GoldMention("GM-F02-06", "F02-I6", "合同审核合格", "GC-F02-06", "F02", "dev"),
            GoldMention("GM-F02-07", "F02-I7", "审批授权书", "GC-F02-07", "F02", "dev"),
            GoldMention("GM-F02-08", "F02-I8", "会签", "GC-F02-08", "F02", "dev"),
            GoldMention("GM-F02-09", "F02-I9", "授权审批", "GC-F02-09", "F02", "dev"),
            GoldMention("GM-F02-10", "F02-I10", "审批方式", "GC-F02-10", "F02", "dev"),
        ),
        relations=(
            GoldRelation("equivalent", "GC-F02-05", "GC-F02-06", "synonym",
                         "两条定义逐字相同，均为合同条款审核已经通过", "F02", "dev"),
            GoldRelation("subclass", "GC-F02-03", "GC-F02-10", "subsumption",
                         "审批方式的定义明确包含专项审批，专项审批是审批方式的一种",
                         "F02", "dev"),
            GoldRelation("subclass", "GC-F02-08", "GC-F02-10", "subsumption",
                         "审批方式的定义明确包含会签，会签是审批方式的一种",
                         "F02", "dev"),
            GoldRelation("unknown", "GC-F02-01", "GC-F02-02", "homonym",
                         "同一词审批在预算语境与合同语境下受事不同，不得合并",
                         "F02", "dev"),
        ),
        items=(
            GoldItem("F02-I1", "SYN-F02", "预算的审批应当由预算归口部门负责。", "F02", "dev"),
            GoldItem("F02-I2", "SYN-F02", "合同的审批应当由合同管理部门负责。", "F02", "dev"),
            GoldItem("F02-I3", "SYN-F02", "专项审批，是指针对特定事项开展的专项审批行为。", "F02", "dev"),
            GoldItem("F02-I4", "SYN-F02", "审批权限，是指不同层级审批主体的权限范围。", "F02", "dev"),
            GoldItem("F02-I5", "SYN-F02", "合同审核通过，是指合同条款审核已经通过。", "F02", "dev"),
            GoldItem("F02-I6", "SYN-F02", "合同审核合格，是指合同条款审核已经通过。", "F02", "dev"),
            GoldItem("F02-I7", "SYN-F02", "审批授权书，是指授予审批权限的书面文件。", "F02", "dev"),
            GoldItem("F02-I8", "SYN-F02", "会签，是指由多个部门共同参与的审批方式。", "F02", "dev"),
            GoldItem("F02-I9", "SYN-F02", "授权审批，是指在授权范围内开展的审批行为。", "F02", "dev"),
            GoldItem("F02-I10", "SYN-F02", "审批方式，是指审批方式，包括专项审批与会签。", "F02", "dev"),
        ),
    ),

    # ---------------------------------------------------------------- F03
    # 安全生产与作业许可.  Covers: synonym (05/06), subsumption (02/01),
    # mutual exclusion (03/04) and a cross clause definition (09, defined in
    # I09 and used in I10).
    GoldFamily(
        family="F03",
        split="dev",
        title="安全生产与作业许可",
        concepts=(
            GoldConcept("GC-F03-01", "作业活动", "entity_type",
                        "作业活动，包括特种作业与常规作业", family="F03", split="dev"),
            GoldConcept("GC-F03-02", "特种作业", "entity_type",
                        "危险程度较高、需要特殊防护的作业活动", family="F03", split="dev",
                        phenomenon="subsumption"),
            GoldConcept("GC-F03-03", "动火作业", "entity_type",
                        "在易燃易爆场所进行明火作业的活动，与受限空间作业互斥",
                        family="F03", split="dev", phenomenon="mutual_exclusion"),
            GoldConcept("GC-F03-04", "受限空间作业", "entity_type",
                        "在有限空间内进行的作业活动，与动火作业互斥",
                        family="F03", split="dev", phenomenon="mutual_exclusion"),
            GoldConcept("GC-F03-05", "动火作业许可", "object_type",
                        "准许在易燃易爆场所开展动火作业的书面许可", family="F03", split="dev"),
            GoldConcept("GC-F03-06", "动火作业许可证", "object_type",
                        "准许在易燃易爆场所开展动火作业的书面许可", family="F03", split="dev",
                        phenomenon="synonym"),
            GoldConcept("GC-F03-07", "作业许可", "object_type",
                        "准许开展受限空间等特殊作业的书面许可", family="F03", split="dev"),
            GoldConcept("GC-F03-08", "安全生产责任制", "entity_type",
                        "安全生产岗位责任体系", family="F03", split="dev",
                        phenomenon="new_concept"),
            GoldConcept("GC-F03-09", "重大危险源", "entity_type",
                        "可能造成人员伤亡或重大财产损失的危险源", family="F03", split="dev",
                        phenomenon="cross_clause"),
        ),
        mentions=(
            GoldMention("GM-F03-01", "F03-I1", "作业活动", "GC-F03-01", "F03", "dev"),
            GoldMention("GM-F03-02", "F03-I2", "特种作业", "GC-F03-02", "F03", "dev"),
            GoldMention("GM-F03-03", "F03-I3", "动火作业", "GC-F03-03", "F03", "dev"),
            GoldMention("GM-F03-04", "F03-I4", "受限空间作业", "GC-F03-04", "F03", "dev"),
            GoldMention("GM-F03-05", "F03-I5", "动火作业许可", "GC-F03-05", "F03", "dev"),
            GoldMention("GM-F03-06", "F03-I6", "动火作业许可证", "GC-F03-06", "F03", "dev"),
            GoldMention("GM-F03-07", "F03-I7", "作业许可", "GC-F03-07", "F03", "dev"),
            GoldMention("GM-F03-08", "F03-I8", "安全生产责任制", "GC-F03-08", "F03", "dev"),
            GoldMention("GM-F03-09", "F03-I9", "重大危险源", "GC-F03-09", "F03", "dev"),
            GoldMention("GM-F03-10", "F03-I10", "重大危险源", "GC-F03-09", "F03", "dev"),
        ),
        relations=(
            GoldRelation("equivalent", "GC-F03-05", "GC-F03-06", "synonym",
                         "两条定义逐字相同，均为准许在易燃易爆场所开展动火作业的书面许可",
                         "F03", "dev"),
            GoldRelation("subclass", "GC-F03-02", "GC-F03-01", "subsumption",
                         "作业活动的定义明确包含特种作业，特种作业是作业活动的一种",
                         "F03", "dev"),
            GoldRelation("disjoint", "GC-F03-03", "GC-F03-04", "mutual_exclusion",
                         "动火作业与受限空间作业的定义互相声明互斥", "F03", "dev"),
        ),
        items=(
            GoldItem("F03-I1", "SYN-F03", "作业活动，是指作业活动，包括特种作业与常规作业。", "F03", "dev"),
            GoldItem("F03-I2", "SYN-F03", "特种作业，是指危险程度较高、需要特殊防护的作业活动。", "F03", "dev"),
            GoldItem("F03-I3", "SYN-F03",
                     "动火作业，是指在易燃易爆场所进行明火作业的活动，与受限空间作业互斥。",
                     "F03", "dev"),
            GoldItem("F03-I4", "SYN-F03",
                     "受限空间作业，是指在有限空间内进行的作业活动，与动火作业互斥。",
                     "F03", "dev"),
            GoldItem("F03-I5", "SYN-F03",
                     "动火作业许可，是指准许在易燃易爆场所开展动火作业的书面许可。", "F03", "dev"),
            GoldItem("F03-I6", "SYN-F03",
                     "动火作业许可证，是指准许在易燃易爆场所开展动火作业的书面许可。", "F03", "dev"),
            GoldItem("F03-I7", "SYN-F03",
                     "作业许可，是指准许开展受限空间等特殊作业的书面许可。", "F03", "dev"),
            GoldItem("F03-I8", "SYN-F03", "安全生产责任制，是指安全生产岗位责任体系。", "F03", "dev"),
            GoldItem("F03-I9", "SYN-F03",
                     "重大危险源：可能造成人员伤亡或重大财产损失的危险源。", "F03", "dev"),
            GoldItem("F03-I10", "SYN-F03", "重大危险源应当单独建立台账并定期检测。", "F03", "dev"),
        ),
    ),
    # ---------------------------------------------------------------- F04
    # 项目建设管理.  Covers: synonym (01/02), a compound expression (04) and
    # a brand new concept (03).
    GoldFamily(
        family="F04",
        split="dev",
        title="项目建设管理",
        concepts=(
            GoldConcept("GC-F04-01", "工程项目", "entity_type",
                        "企业投资的工程建设项目", family="F04", split="dev"),
            GoldConcept("GC-F04-02", "工程建设项目", "entity_type",
                        "企业投资的工程建设项目", family="F04", split="dev",
                        phenomenon="synonym"),
            GoldConcept("GC-F04-03", "工程结算", "entity_type",
                        "工程竣工后进行的价款结算", family="F04", split="dev",
                        phenomenon="new_concept"),
            GoldConcept("GC-F04-04", "项目审批许可", "entity_type",
                        "对工程项目立项实施审批的许可", family="F04", split="dev",
                        phenomenon="compound"),
            GoldConcept("GC-F04-05", "项目可行性研究", "entity_type",
                        "对拟建项目开展可行性研究形成的成果", family="F04", split="dev"),
            GoldConcept("GC-F04-06", "初步设计", "entity_type",
                        "对项目开展初步设计形成的文件", family="F04", split="dev"),
            GoldConcept("GC-F04-07", "竣工验收", "entity_type",
                        "工程完工后组织的验收活动", family="F04", split="dev"),
            GoldConcept("GC-F04-08", "建设单位", "entity_type",
                        "工程项目的建设单位", family="F04", split="dev"),
            GoldConcept("GC-F04-09", "金额", "attribute",
                        "本制度涉及的金额阈值", family="F04", split="dev"),
            GoldConcept("GC-F04-10", "项目主管部门", "role",
                        "负责项目管理与审批事项的部门", family="F04", split="dev"),
        ),
        mentions=(
            GoldMention("GM-F04-01", "F04-I1", "工程项目", "GC-F04-01", "F04", "dev"),
            GoldMention("GM-F04-02", "F04-I2", "工程建设项目", "GC-F04-02", "F04", "dev"),
            GoldMention("GM-F04-03", "F04-I3", "工程结算", "GC-F04-03", "F04", "dev"),
            GoldMention("GM-F04-04", "F04-I4", "项目审批许可", "GC-F04-04", "F04", "dev"),
            GoldMention("GM-F04-05", "F04-I5", "项目可行性研究", "GC-F04-05", "F04", "dev"),
            GoldMention("GM-F04-06", "F04-I6", "初步设计", "GC-F04-06", "F04", "dev"),
            GoldMention("GM-F04-07", "F04-I7", "竣工验收", "GC-F04-07", "F04", "dev"),
            GoldMention("GM-F04-08", "F04-I8", "建设单位", "GC-F04-08", "F04", "dev"),
            GoldMention("GM-F04-09", "F04-I9", "金额", "GC-F04-09", "F04", "dev"),
            GoldMention("GM-F04-10", "F04-I10", "项目主管部门", "GC-F04-10", "F04", "dev"),
        ),
        relations=(
            GoldRelation("equivalent", "GC-F04-01", "GC-F04-02", "synonym",
                         "两条定义逐字相同，均为企业投资的工程建设项目", "F04", "dev"),
        ),
        items=(
            GoldItem("F04-I1", "SYN-F04", "工程项目，是指企业投资的工程建设项目。", "F04", "dev"),
            GoldItem("F04-I2", "SYN-F04", "工程建设项目，是指企业投资的工程建设项目。", "F04", "dev"),
            GoldItem("F04-I3", "SYN-F04", "工程结算，是指工程竣工后进行的价款结算。", "F04", "dev"),
            GoldItem("F04-I4", "SYN-F04", "项目审批许可，是指对工程项目立项实施审批的许可。", "F04", "dev"),
            GoldItem("F04-I5", "SYN-F04",
                     "项目可行性研究，是指对拟建项目开展可行性研究形成的成果。", "F04", "dev"),
            GoldItem("F04-I6", "SYN-F04", "初步设计，是指对项目开展初步设计形成的文件。", "F04", "dev"),
            GoldItem("F04-I7", "SYN-F04", "竣工验收，是指工程完工后组织的验收活动。", "F04", "dev"),
            GoldItem("F04-I8", "SYN-F04", "建设单位，是指工程项目的建设单位。", "F04", "dev"),
            GoldItem("F04-I9", "SYN-F04", "单项工程金额不得超过 500 万元。", "F04", "dev"),
            GoldItem("F04-I10", "SYN-F04", "由项目主管部门负责工程结算审核。", "F04", "dev"),
        ),
    ),
    # ---------------------------------------------------------------- F05
    # 合同与供应商管理.  Covers: synonym (01/02) and a near synonym that is
    # *not* equivalent (08/09).
    GoldFamily(
        family="F05",
        split="dev",
        title="合同与供应商管理",
        concepts=(
            GoldConcept("GC-F05-01", "履约保证金", "entity_type",
                        "承包人提交的保证合同履约的担保物", family="F05", split="dev"),
            GoldConcept("GC-F05-02", "履约保函", "entity_type",
                        "承包人提交的保证合同履约的担保物", family="F05", split="dev",
                        phenomenon="synonym"),
            GoldConcept("GC-F05-03", "合同标的", "entity_type",
                        "合同当事人约定的权利义务对象", family="F05", split="dev"),
            GoldConcept("GC-F05-04", "供应商", "entity_type",
                        "向采购人提供货物或者服务的外部主体", family="F05", split="dev"),
            GoldConcept("GC-F05-05", "供应商库", "entity_type",
                        "经评审合格后纳入管理的供应商集合", family="F05", split="dev"),
            GoldConcept("GC-F05-06", "合同变更", "entity_type",
                        "对合同内容进行修改的行为", family="F05", split="dev"),
            GoldConcept("GC-F05-07", "质量保证期", "attribute",
                        "承包人保证工程质量的期限", family="F05", split="dev"),
            GoldConcept("GC-F05-08", "合同审查", "entity_type",
                        "对合同条款是否符合规定进行的审查活动", family="F05", split="dev",
                        phenomenon="near_synonym"),
            GoldConcept("GC-F05-09", "合同审核", "entity_type",
                        "对合同条款及履约条件进行的审核活动", family="F05", split="dev",
                        phenomenon="near_synonym"),
            GoldConcept("GC-F05-10", "采购管理部门", "role",
                        "负责采购活动归口管理的部门", family="F05", split="dev"),
        ),
        mentions=(
            GoldMention("GM-F05-01", "F05-I1", "履约保证金", "GC-F05-01", "F05", "dev"),
            GoldMention("GM-F05-02", "F05-I2", "履约保函", "GC-F05-02", "F05", "dev"),
            GoldMention("GM-F05-03", "F05-I3", "合同标的", "GC-F05-03", "F05", "dev"),
            GoldMention("GM-F05-04", "F05-I4", "供应商", "GC-F05-04", "F05", "dev"),
            GoldMention("GM-F05-05", "F05-I5", "供应商库", "GC-F05-05", "F05", "dev"),
            GoldMention("GM-F05-06", "F05-I6", "合同变更", "GC-F05-06", "F05", "dev"),
            GoldMention("GM-F05-07", "F05-I7", "质量保证期", "GC-F05-07", "F05", "dev"),
            GoldMention("GM-F05-08", "F05-I8", "合同审查", "GC-F05-08", "F05", "dev"),
            GoldMention("GM-F05-09", "F05-I9", "合同审核", "GC-F05-09", "F05", "dev"),
            GoldMention("GM-F05-10", "F05-I10", "采购管理部门", "GC-F05-10", "F05", "dev"),
        ),
        relations=(
            GoldRelation("equivalent", "GC-F05-01", "GC-F05-02", "synonym",
                         "两条定义逐字相同，均为承包人提交的保证合同履约的担保物",
                         "F05", "dev"),
            GoldRelation("related", "GC-F05-08", "GC-F05-09", "near_synonym",
                         "合同审查与合同审核名称相近但定义不同，不能合并", "F05", "dev"),
        ),
        items=(
            GoldItem("F05-I1", "SYN-F05", "履约保证金，是指承包人提交的保证合同履约的担保物。", "F05", "dev"),
            GoldItem("F05-I2", "SYN-F05", "履约保函，是指承包人提交的保证合同履约的担保物。", "F05", "dev"),
            GoldItem("F05-I3", "SYN-F05", "合同标的，是指合同当事人约定的权利义务对象。", "F05", "dev"),
            GoldItem("F05-I4", "SYN-F05", "供应商，是指向采购人提供货物或者服务的外部主体。", "F05", "dev"),
            GoldItem("F05-I5", "SYN-F05", "供应商库，是指经评审合格后纳入管理的供应商集合。", "F05", "dev"),
            GoldItem("F05-I6", "SYN-F05", "合同变更，是指对合同内容进行修改的行为。", "F05", "dev"),
            GoldItem("F05-I7", "SYN-F05", "质量保证期，是指承包人保证工程质量的期限。", "F05", "dev"),
            GoldItem("F05-I8", "SYN-F05",
                     "合同审查，是指对合同条款是否符合规定进行的审查活动。", "F05", "dev"),
            GoldItem("F05-I9", "SYN-F05",
                     "合同审核，是指对合同条款及履约条件进行的审核活动。", "F05", "dev"),
            GoldItem("F05-I10", "SYN-F05", "由采购管理部门负责供应商入库审核。", "F05", "dev"),
        ),
    ),
    # ---------------------------------------------------------------- F06
    # 组织与职责.  Covers: a near synonym between two role names (01/04),
    # mutual exclusion (05/06) and a brand new concept (10).
    GoldFamily(
        family="F06",
        split="dev",
        title="组织与职责",
        concepts=(
            GoldConcept("GC-F06-01", "归口管理部门", "role",
                        "负责本领域业务归口管理的部门", family="F06", split="dev",
                        phenomenon="near_synonym"),
            GoldConcept("GC-F06-02", "主办部门", "role",
                        "对事项承担主要办理责任的部门", family="F06", split="dev"),
            GoldConcept("GC-F06-03", "协办部门", "role",
                        "配合主办部门完成事项的部门", family="F06", split="dev"),
            GoldConcept("GC-F06-04", "业务归口管理部门", "role",
                        "负责业务归口管理的部门", family="F06", split="dev",
                        phenomenon="near_synonym"),
            GoldConcept("GC-F06-05", "外部主体", "entity_type",
                        "与企业内部主体互斥的组织或者个人", family="F06", split="dev",
                        phenomenon="mutual_exclusion"),
            GoldConcept("GC-F06-06", "内部主体", "entity_type",
                        "与外部主体互斥的组织或者个人", family="F06", split="dev",
                        phenomenon="mutual_exclusion"),
            GoldConcept("GC-F06-07", "职责分工", "entity_type",
                        "各部门在事项办理中的职责划分", family="F06", split="dev"),
            GoldConcept("GC-F06-08", "授权委托", "entity_type",
                        "将职权授予他人行使的行为", family="F06", split="dev"),
            GoldConcept("GC-F06-09", "决策事项", "entity_type",
                        "需要集体决策的事项", family="F06", split="dev"),
            GoldConcept("GC-F06-10", "集体决策", "entity_type",
                        "由决策事项清单规定的会议集体作出决定的活动", family="F06", split="dev",
                        phenomenon="new_concept"),
        ),
        mentions=(
            GoldMention("GM-F06-01", "F06-I1", "归口管理部门", "GC-F06-01", "F06", "dev"),
            GoldMention("GM-F06-02", "F06-I2", "主办部门", "GC-F06-02", "F06", "dev"),
            GoldMention("GM-F06-03", "F06-I3", "协办部门", "GC-F06-03", "F06", "dev"),
            GoldMention("GM-F06-04", "F06-I4", "业务归口管理部门", "GC-F06-04", "F06", "dev"),
            GoldMention("GM-F06-05", "F06-I5", "外部主体", "GC-F06-05", "F06", "dev"),
            GoldMention("GM-F06-06", "F06-I6", "内部主体", "GC-F06-06", "F06", "dev"),
            GoldMention("GM-F06-07", "F06-I7", "职责分工", "GC-F06-07", "F06", "dev"),
            GoldMention("GM-F06-08", "F06-I8", "授权委托", "GC-F06-08", "F06", "dev"),
            GoldMention("GM-F06-09", "F06-I9", "决策事项", "GC-F06-09", "F06", "dev"),
            GoldMention("GM-F06-10", "F06-I10", "集体决策", "GC-F06-10", "F06", "dev"),
        ),
        relations=(
            GoldRelation("related", "GC-F06-01", "GC-F06-04", "near_synonym",
                         "归口管理部门与业务归口管理部门名称相近，但职责表述不同，不能合并",
                         "F06", "dev"),
            GoldRelation("disjoint", "GC-F06-05", "GC-F06-06", "mutual_exclusion",
                         "外部主体与内部主体的定义互相声明互斥", "F06", "dev"),
        ),
        items=(
            GoldItem("F06-I1", "SYN-F06", "由归口管理部门负责事项统筹办理。", "F06", "dev"),
            GoldItem("F06-I2", "SYN-F06", "由主办部门负责具体组织实施。", "F06", "dev"),
            GoldItem("F06-I3", "SYN-F06", "由协办部门配合主办部门完成相关工作。", "F06", "dev"),
            GoldItem("F06-I4", "SYN-F06", "由业务归口管理部门负责归口事项具体办理。", "F06", "dev"),
            GoldItem("F06-I5", "SYN-F06", "外部主体，是指与企业内部主体互斥的组织或者个人。", "F06", "dev"),
            GoldItem("F06-I6", "SYN-F06", "内部主体，是指与外部主体互斥的组织或者个人。", "F06", "dev"),
            GoldItem("F06-I7", "SYN-F06", "职责分工，是指各部门在事项办理中的职责划分。", "F06", "dev"),
            GoldItem("F06-I8", "SYN-F06", "授权委托，是指将职权授予他人行使的行为。", "F06", "dev"),
            GoldItem("F06-I9", "SYN-F06", "决策事项，是指需要集体决策的事项。", "F06", "dev"),
            GoldItem("F06-I10", "SYN-F06",
                     "集体决策，是指由决策事项清单规定的会议集体作出决定的活动。", "F06", "dev"),
        ),
    ),
)

_FAMILY_TEST: tuple[GoldFamily, ...] = (
    # ---------------------------------------------------------------- F07
    # 档案与文档管理.  Covers: synonym (07/08) and a near synonym that is
    # *not* equivalent (09/10).
    GoldFamily(
        family="F07",
        split="test",
        title="档案与文档管理",
        concepts=(
            GoldConcept("GC-F07-01", "档案", "entity_type",
                        "企业在生产经营活动中形成的具有保存价值的文件材料", family="F07", split="test"),
            GoldConcept("GC-F07-02", "档案归档", "entity_type",
                        "将档案材料完成整理并移交档案馆的行为", family="F07", split="test"),
            GoldConcept("GC-F07-03", "电子档案", "entity_type",
                        "以数字化形式存储并管理的档案", family="F07", split="test"),
            GoldConcept("GC-F07-04", "档案借阅", "entity_type",
                        "查阅或者复制档案材料的行为", family="F07", split="test"),
            GoldConcept("GC-F07-05", "保密期限", "attribute",
                        "档案材料可以公开的时间界限", family="F07", split="test"),
            GoldConcept("GC-F07-06", "涉密档案", "entity_type",
                        "内容涉及国家秘密与企业商业秘密的档案", family="F07", split="test"),
            GoldConcept("GC-F07-07", "档案馆", "entity_type",
                        "集中保管企业档案的专门机构", family="F07", split="test"),
            GoldConcept("GC-F07-08", "档案中心", "entity_type",
                        "集中保管企业档案的专门机构", family="F07", split="test",
                        phenomenon="synonym"),
            GoldConcept("GC-F07-09", "档案审查", "entity_type",
                        "对档案材料是否符合归档要求进行的审查活动", family="F07", split="test",
                        phenomenon="near_synonym"),
            GoldConcept("GC-F07-10", "档案审核", "entity_type",
                        "对档案材料归档质量进行的审核活动", family="F07", split="test",
                        phenomenon="near_synonym"),
            GoldConcept("GC-F07-11", "档案管理专员", "role",
                        "从事档案整理与借阅管理的人员", family="F07", split="test"),
        ),
        mentions=(
            GoldMention("GM-F07-01", "F07-I1", "档案", "GC-F07-01", "F07", "test"),
            GoldMention("GM-F07-02", "F07-I2", "档案归档", "GC-F07-02", "F07", "test"),
            GoldMention("GM-F07-03", "F07-I3", "电子档案", "GC-F07-03", "F07", "test"),
            GoldMention("GM-F07-04", "F07-I4", "档案借阅", "GC-F07-04", "F07", "test"),
            GoldMention("GM-F07-05", "F07-I5", "保密期限", "GC-F07-05", "F07", "test"),
            GoldMention("GM-F07-06", "F07-I6", "涉密档案", "GC-F07-06", "F07", "test"),
            GoldMention("GM-F07-07", "F07-I7", "档案馆", "GC-F07-07", "F07", "test"),
            GoldMention("GM-F07-08", "F07-I8", "档案中心", "GC-F07-08", "F07", "test"),
            GoldMention("GM-F07-09", "F07-I9", "档案审查", "GC-F07-09", "F07", "test"),
            GoldMention("GM-F07-10", "F07-I10", "档案审核", "GC-F07-10", "F07", "test"),
            GoldMention("GM-F07-11", "F07-I11", "档案管理专员", "GC-F07-11", "F07", "test"),
        ),
        relations=(
            GoldRelation("equivalent", "GC-F07-07", "GC-F07-08", "synonym",
                         "两条定义逐字相同，均为集中保管企业档案的专门机构", "F07", "test"),
            GoldRelation("related", "GC-F07-09", "GC-F07-10", "near_synonym",
                         "档案审查与档案审核名称相近但定义不同，不能合并", "F07", "test"),
        ),
        items=(
            GoldItem("F07-I1", "SYN-F07",
                     "档案，是指企业在生产经营活动中形成的具有保存价值的文件材料。", "F07", "test"),
            GoldItem("F07-I2", "SYN-F07", "档案归档，是指将档案材料完成整理并移交档案馆的行为。", "F07", "test"),
            GoldItem("F07-I3", "SYN-F07", "电子档案，是指以数字化形式存储并管理的档案。", "F07", "test"),
            GoldItem("F07-I4", "SYN-F07", "档案借阅，是指查阅或者复制档案材料的行为。", "F07", "test"),
            GoldItem("F07-I5", "SYN-F07", "保密期限，是指档案材料可以公开的时间界限。", "F07", "test"),
            GoldItem("F07-I6", "SYN-F07", "涉密档案，是指内容涉及国家秘密与企业商业秘密的档案。", "F07", "test"),
            GoldItem("F07-I7", "SYN-F07", "档案馆，是指集中保管企业档案的专门机构。", "F07", "test"),
            GoldItem("F07-I8", "SYN-F07", "档案中心，是指集中保管企业档案的专门机构。", "F07", "test"),
            GoldItem("F07-I9", "SYN-F07",
                     "档案审查，是指对档案材料是否符合归档要求进行的审查活动。", "F07", "test"),
            GoldItem("F07-I10", "SYN-F07",
                     "档案审核，是指对档案材料归档质量进行的审核活动。", "F07", "test"),
            GoldItem("F07-I11", "SYN-F07", "由档案管理专员负责档案材料整理。", "F07", "test"),
        ),
    ),
    # ---------------------------------------------------------------- F08
    # 财务核算与资金支付.  Covers: synonym (01/02) and (03/04).
    GoldFamily(
        family="F08",
        split="test",
        title="财务核算与资金支付",
        concepts=(
            GoldConcept("GC-F08-01", "记账凭证", "entity_type",
                        "记录经济业务发生内容的会计凭证", family="F08", split="test"),
            GoldConcept("GC-F08-02", "会计凭证", "entity_type",
                        "记录经济业务发生内容的会计凭证", family="F08", split="test",
                        phenomenon="synonym"),
            GoldConcept("GC-F08-03", "总账", "entity_type",
                        "按科目汇总登记全部经济业务的账簿", family="F08", split="test"),
            GoldConcept("GC-F08-04", "分类账", "entity_type",
                        "按科目汇总登记全部经济业务的账簿", family="F08", split="test",
                        phenomenon="synonym"),
            GoldConcept("GC-F08-05", "明细账", "entity_type",
                        "按明细科目分类登记经济业务的账簿", family="F08", split="test"),
            GoldConcept("GC-F08-06", "付款审批", "entity_type",
                        "对款项支付实施审批的行为", family="F08", split="test"),
            GoldConcept("GC-F08-07", "成本中心", "entity_type",
                        "归集成本费用的责任单元", family="F08", split="test"),
            GoldConcept("GC-F08-08", "费用报销", "entity_type",
                        "职工垫付费用后申请报销的事项", family="F08", split="test"),
            GoldConcept("GC-F08-09", "报销单", "entity_type",
                        "职工提交的费用报销单据", family="F08", split="test"),
            GoldConcept("GC-F08-10", "预算科目", "entity_type",
                        "预算中按照用途划分的科目", family="F08", split="test"),
            GoldConcept("GC-F08-11", "会计核算专员", "role",
                        "从事会计核算与账务处理的人员", family="F08", split="test"),
        ),
        mentions=(
            GoldMention("GM-F08-01", "F08-I1", "记账凭证", "GC-F08-01", "F08", "test"),
            GoldMention("GM-F08-02", "F08-I2", "会计凭证", "GC-F08-02", "F08", "test"),
            GoldMention("GM-F08-03", "F08-I3", "总账", "GC-F08-03", "F08", "test"),
            GoldMention("GM-F08-04", "F08-I4", "分类账", "GC-F08-04", "F08", "test"),
            GoldMention("GM-F08-05", "F08-I5", "明细账", "GC-F08-05", "F08", "test"),
            GoldMention("GM-F08-06", "F08-I6", "付款审批", "GC-F08-06", "F08", "test"),
            GoldMention("GM-F08-07", "F08-I7", "成本中心", "GC-F08-07", "F08", "test"),
            GoldMention("GM-F08-08", "F08-I8", "费用报销", "GC-F08-08", "F08", "test"),
            GoldMention("GM-F08-09", "F08-I9", "报销单", "GC-F08-09", "F08", "test"),
            GoldMention("GM-F08-10", "F08-I10", "预算科目", "GC-F08-10", "F08", "test"),
            GoldMention("GM-F08-11", "F08-I11", "会计核算专员", "GC-F08-11", "F08", "test"),
        ),
        relations=(
            GoldRelation("equivalent", "GC-F08-01", "GC-F08-02", "synonym",
                         "两条定义逐字相同，均为记录经济业务发生内容的会计凭证", "F08", "test"),
            GoldRelation("equivalent", "GC-F08-03", "GC-F08-04", "synonym",
                         "两条定义逐字相同，均为按科目汇总登记全部经济业务的账簿", "F08", "test"),
        ),
        items=(
            GoldItem("F08-I1", "SYN-F08", "记账凭证，是指记录经济业务发生内容的会计凭证。", "F08", "test"),
            GoldItem("F08-I2", "SYN-F08", "会计凭证，是指记录经济业务发生内容的会计凭证。", "F08", "test"),
            GoldItem("F08-I3", "SYN-F08", "总账，是指按科目汇总登记全部经济业务的账簿。", "F08", "test"),
            GoldItem("F08-I4", "SYN-F08", "分类账，是指按科目汇总登记全部经济业务的账簿。", "F08", "test"),
            GoldItem("F08-I5", "SYN-F08", "明细账，是指按明细科目分类登记经济业务的账簿。", "F08", "test"),
            GoldItem("F08-I6", "SYN-F08", "付款审批，是指对款项支付实施审批的行为。", "F08", "test"),
            GoldItem("F08-I7", "SYN-F08", "成本中心，是指归集成本费用的责任单元。", "F08", "test"),
            GoldItem("F08-I8", "SYN-F08", "费用报销，是指职工垫付费用后申请报销的事项。", "F08", "test"),
            GoldItem("F08-I9", "SYN-F08", "报销单，是指职工提交的费用报销单据。", "F08", "test"),
            GoldItem("F08-I10", "SYN-F08", "预算科目，是指预算中按照用途划分的科目。", "F08", "test"),
            GoldItem("F08-I11", "SYN-F08", "由会计核算专员负责记账凭证审核。", "F08", "test"),
        ),
    ),
    # ---------------------------------------------------------------- F09
    # 招标与采购.  Covers: synonym (06/07) and a new concept (09).
    GoldFamily(
        family="F09",
        split="test",
        title="招标与采购",
        concepts=(
            GoldConcept("GC-F09-01", "招标采购", "entity_type",
                        "通过公开招标方式实施采购的活动", family="F09", split="test"),
            GoldConcept("GC-F09-02", "招标公告", "entity_type",
                        "公开发布招标信息的文件", family="F09", split="test"),
            GoldConcept("GC-F09-03", "资格预审", "entity_type",
                        "对投标人资格进行预先审查的活动", family="F09", split="test"),
            GoldConcept("GC-F09-04", "评标委员会", "entity_type",
                        "负责评审投标文件的临时组织", family="F09", split="test"),
            GoldConcept("GC-F09-05", "中标候选人", "entity_type",
                        "经评标后进入候选名单的投标人", family="F09", split="test"),
            GoldConcept("GC-F09-06", "投标保证金", "entity_type",
                        "投标人提交的保证投标真实性的担保物", family="F09", split="test"),
            GoldConcept("GC-F09-07", "投标保函", "entity_type",
                        "投标人提交的保证投标真实性的担保物", family="F09", split="test",
                        phenomenon="synonym"),
            GoldConcept("GC-F09-08", "评标办法", "entity_type",
                        "对投标人进行评审打分的规则", family="F09", split="test"),
            GoldConcept("GC-F09-09", "采购需求", "entity_type",
                        "采购人提出的拟采购标的与要求", family="F09", split="test",
                        phenomenon="new_concept"),
            GoldConcept("GC-F09-10", "采购评审专员", "role",
                        "负责采购评审组织的人员", family="F09", split="test"),
            GoldConcept("GC-F09-11", "非招标采购", "entity_type",
                        "不通过公开招标方式实施采购的活动", family="F09", split="test"),
        ),
        mentions=(
            GoldMention("GM-F09-01", "F09-I1", "招标采购", "GC-F09-01", "F09", "test"),
            GoldMention("GM-F09-02", "F09-I2", "招标公告", "GC-F09-02", "F09", "test"),
            GoldMention("GM-F09-03", "F09-I3", "资格预审", "GC-F09-03", "F09", "test"),
            GoldMention("GM-F09-04", "F09-I4", "评标委员会", "GC-F09-04", "F09", "test"),
            GoldMention("GM-F09-05", "F09-I5", "中标候选人", "GC-F09-05", "F09", "test"),
            GoldMention("GM-F09-06", "F09-I6", "投标保证金", "GC-F09-06", "F09", "test"),
            GoldMention("GM-F09-07", "F09-I7", "投标保函", "GC-F09-07", "F09", "test"),
            GoldMention("GM-F09-08", "F09-I8", "评标办法", "GC-F09-08", "F09", "test"),
            GoldMention("GM-F09-09", "F09-I9", "采购需求", "GC-F09-09", "F09", "test"),
            GoldMention("GM-F09-10", "F09-I10", "采购评审专员", "GC-F09-10", "F09", "test"),
            GoldMention("GM-F09-11", "F09-I11", "非招标采购", "GC-F09-11", "F09", "test"),
        ),
        relations=(
            GoldRelation("equivalent", "GC-F09-06", "GC-F09-07", "synonym",
                         "两条定义逐字相同，均为投标人提交的保证投标真实性的担保物", "F09", "test"),
        ),
        items=(
            GoldItem("F09-I1", "SYN-F09", "招标采购，是指通过公开招标方式实施采购的活动。", "F09", "test"),
            GoldItem("F09-I2", "SYN-F09", "招标公告，是指公开发布招标信息的文件。", "F09", "test"),
            GoldItem("F09-I3", "SYN-F09", "资格预审，是指对投标人资格进行预先审查的活动。", "F09", "test"),
            GoldItem("F09-I4", "SYN-F09", "评标委员会，是指负责评审投标文件的临时组织。", "F09", "test"),
            GoldItem("F09-I5", "SYN-F09", "中标候选人，是指经评标后进入候选名单的投标人。", "F09", "test"),
            GoldItem("F09-I6", "SYN-F09", "投标保证金，是指投标人提交的保证投标真实性的担保物。", "F09", "test"),
            GoldItem("F09-I7", "SYN-F09", "投标保函，是指投标人提交的保证投标真实性的担保物。", "F09", "test"),
            GoldItem("F09-I8", "SYN-F09", "评标办法，是指对投标人进行评审打分的规则。", "F09", "test"),
            GoldItem("F09-I9", "SYN-F09", "采购需求，是指采购人提出的拟采购标的与要求。", "F09", "test"),
            GoldItem("F09-I10", "SYN-F09", "由采购评审专员负责评标办法执行。", "F09", "test"),
            GoldItem("F09-I11", "SYN-F09", "非招标采购，是指不通过公开招标方式实施采购的活动。", "F09", "test"),
        ),
    ),
    # ---------------------------------------------------------------- F10
    # 人事与培训.  Covers: synonym (07/08) and a compound expression (04).
    GoldFamily(
        family="F10",
        split="test",
        title="人事与培训",
        concepts=(
            GoldConcept("GC-F10-01", "培训计划", "entity_type",
                        "针对特定对象安排的培训实施方案", family="F10", split="test"),
            GoldConcept("GC-F10-02", "培训学时", "attribute",
                        "培训课程应当安排的学时数量", family="F10", split="test"),
            GoldConcept("GC-F10-03", "考核结果", "entity_type",
                        "对人员培训成效进行评价的结论", family="F10", split="test"),
            GoldConcept("GC-F10-04", "岗位任职资格", "entity_type",
                        "担任特定岗位应当具备的条件", family="F10", split="test",
                        phenomenon="compound"),
            GoldConcept("GC-F10-05", "劳动合同", "entity_type",
                        "企业与劳动者确立劳动关系的书面协议", family="F10", split="test"),
            GoldConcept("GC-F10-06", "试用期", "entity_type",
                        "劳动合同中约定的试用期间", family="F10", split="test"),
            GoldConcept("GC-F10-07", "绩效考核", "entity_type",
                        "对人员工作业绩进行评价的活动", family="F10", split="test"),
            GoldConcept("GC-F10-08", "业绩考核", "entity_type",
                        "对人员工作业绩进行评价的活动", family="F10", split="test",
                        phenomenon="synonym"),
            GoldConcept("GC-F10-09", "培训档案", "entity_type",
                        "记录人员培训经历的资料", family="F10", split="test"),
            GoldConcept("GC-F10-10", "职业健康检查", "entity_type",
                        "对从业人员健康状况进行检查的活动", family="F10", split="test"),
            GoldConcept("GC-F10-11", "劳动保护用品", "entity_type",
                        "为从业人员提供的劳动防护物品", family="F10", split="test"),
        ),
        mentions=(
            GoldMention("GM-F10-01", "F10-I1", "培训计划", "GC-F10-01", "F10", "test"),
            GoldMention("GM-F10-02", "F10-I2", "培训学时", "GC-F10-02", "F10", "test"),
            GoldMention("GM-F10-03", "F10-I3", "考核结果", "GC-F10-03", "F10", "test"),
            GoldMention("GM-F10-04", "F10-I4", "岗位任职资格", "GC-F10-04", "F10", "test"),
            GoldMention("GM-F10-05", "F10-I5", "劳动合同", "GC-F10-05", "F10", "test"),
            GoldMention("GM-F10-06", "F10-I6", "试用期", "GC-F10-06", "F10", "test"),
            GoldMention("GM-F10-07", "F10-I7", "绩效考核", "GC-F10-07", "F10", "test"),
            GoldMention("GM-F10-08", "F10-I8", "业绩考核", "GC-F10-08", "F10", "test"),
            GoldMention("GM-F10-09", "F10-I9", "培训档案", "GC-F10-09", "F10", "test"),
            GoldMention("GM-F10-10", "F10-I10", "职业健康检查", "GC-F10-10", "F10", "test"),
            GoldMention("GM-F10-11", "F10-I11", "劳动保护用品", "GC-F10-11", "F10", "test"),
        ),
        relations=(
            GoldRelation("equivalent", "GC-F10-07", "GC-F10-08", "synonym",
                         "两条定义逐字相同，均为对人员工作业绩进行评价的活动", "F10", "test"),
        ),
        items=(
            GoldItem("F10-I1", "SYN-F10", "培训计划，是指针对特定对象安排的培训实施方案。", "F10", "test"),
            GoldItem("F10-I2", "SYN-F10", "培训学时，是指培训课程应当安排的学时数量。", "F10", "test"),
            GoldItem("F10-I3", "SYN-F10", "考核结果，是指对人员培训成效进行评价的结论。", "F10", "test"),
            GoldItem("F10-I4", "SYN-F10", "岗位任职资格，是指担任特定岗位应当具备的条件。", "F10", "test"),
            GoldItem("F10-I5", "SYN-F10", "劳动合同，是指企业与劳动者确立劳动关系的书面协议。", "F10", "test"),
            GoldItem("F10-I6", "SYN-F10", "试用期，是指劳动合同中约定的试用期间。", "F10", "test"),
            GoldItem("F10-I7", "SYN-F10", "绩效考核，是指对人员工作业绩进行评价的活动。", "F10", "test"),
            GoldItem("F10-I8", "SYN-F10", "业绩考核，是指对人员工作业绩进行评价的活动。", "F10", "test"),
            GoldItem("F10-I9", "SYN-F10", "培训档案，是指记录人员培训经历的资料。", "F10", "test"),
            GoldItem("F10-I10", "SYN-F10", "职业健康检查，是指对从业人员健康状况进行检查的活动。", "F10", "test"),
            GoldItem("F10-I11", "SYN-F10", "劳动保护用品，是指为从业人员提供的劳动防护物品。", "F10", "test"),
        ),
    ),
    # ---------------------------------------------------------------- F11
    # 应急与事故处置.  Covers: synonym (05/06) and a new concept (11).
    GoldFamily(
        family="F11",
        split="test",
        title="应急与事故处置",
        concepts=(
            GoldConcept("GC-F11-01", "应急预案", "entity_type",
                        "针对突发事件编制的处置方案", family="F11", split="test"),
            GoldConcept("GC-F11-02", "应急演练", "entity_type",
                        "针对预案开展实战检验的活动", family="F11", split="test"),
            GoldConcept("GC-F11-03", "事故隐患", "entity_type",
                        "可能导致事故的不安全状态和行为", family="F11", split="test"),
            GoldConcept("GC-F11-04", "隐患排查", "entity_type",
                        "对事故隐患进行查找确认的活动", family="F11", split="test"),
            GoldConcept("GC-F11-05", "应急救援队伍", "entity_type",
                        "承担突发事件救援任务的队伍", family="F11", split="test"),
            GoldConcept("GC-F11-06", "抢险救援队伍", "entity_type",
                        "承担突发事件救援任务的队伍", family="F11", split="test",
                        phenomenon="synonym"),
            GoldConcept("GC-F11-07", "事故报告", "entity_type",
                        "对事故情况向上级报告的文件", family="F11", split="test"),
            GoldConcept("GC-F11-08", "应急值守", "entity_type",
                        "在应急状态下承担值班值守的安排", family="F11", split="test"),
            GoldConcept("GC-F11-09", "救援物资", "entity_type",
                        "用于突发事件救援的装备与物品", family="F11", split="test"),
            GoldConcept("GC-F11-10", "应急保障专员", "role",
                        "负责应急物资与值守保障的人员", family="F11", split="test"),
            GoldConcept("GC-F11-11", "事故调查组", "entity_type",
                        "对事故原因进行调查的组织", family="F11", split="test",
                        phenomenon="new_concept"),
        ),
        mentions=(
            GoldMention("GM-F11-01", "F11-I1", "应急预案", "GC-F11-01", "F11", "test"),
            GoldMention("GM-F11-02", "F11-I2", "应急演练", "GC-F11-02", "F11", "test"),
            GoldMention("GM-F11-03", "F11-I3", "事故隐患", "GC-F11-03", "F11", "test"),
            GoldMention("GM-F11-04", "F11-I4", "隐患排查", "GC-F11-04", "F11", "test"),
            GoldMention("GM-F11-05", "F11-I5", "应急救援队伍", "GC-F11-05", "F11", "test"),
            GoldMention("GM-F11-06", "F11-I6", "抢险救援队伍", "GC-F11-06", "F11", "test"),
            GoldMention("GM-F11-07", "F11-I7", "事故报告", "GC-F11-07", "F11", "test"),
            GoldMention("GM-F11-08", "F11-I8", "应急值守", "GC-F11-08", "F11", "test"),
            GoldMention("GM-F11-09", "F11-I9", "救援物资", "GC-F11-09", "F11", "test"),
            GoldMention("GM-F11-10", "F11-I10", "应急保障专员", "GC-F11-10", "F11", "test"),
            GoldMention("GM-F11-11", "F11-I11", "事故调查组", "GC-F11-11", "F11", "test"),
        ),
        relations=(
            GoldRelation("equivalent", "GC-F11-05", "GC-F11-06", "synonym",
                         "两条定义逐字相同，均为承担突发事件救援任务的队伍", "F11", "test"),
        ),
        items=(
            GoldItem("F11-I1", "SYN-F11", "应急预案，是指针对突发事件编制的处置方案。", "F11", "test"),
            GoldItem("F11-I2", "SYN-F11", "应急演练，是指针对预案开展实战检验的活动。", "F11", "test"),
            GoldItem("F11-I3", "SYN-F11", "事故隐患，是指可能导致事故的不安全状态和行为。", "F11", "test"),
            GoldItem("F11-I4", "SYN-F11", "隐患排查，是指对事故隐患进行查找确认的活动。", "F11", "test"),
            GoldItem("F11-I5", "SYN-F11", "应急救援队伍，是指承担突发事件救援任务的队伍。", "F11", "test"),
            GoldItem("F11-I6", "SYN-F11", "抢险救援队伍，是指承担突发事件救援任务的队伍。", "F11", "test"),
            GoldItem("F11-I7", "SYN-F11", "事故报告，是指对事故情况向上级报告的文件。", "F11", "test"),
            GoldItem("F11-I8", "SYN-F11", "应急值守，是指在应急状态下承担值班值守的安排。", "F11", "test"),
            GoldItem("F11-I9", "SYN-F11", "救援物资，是指用于突发事件救援的装备与物品。", "F11", "test"),
            GoldItem("F11-I10", "SYN-F11", "由应急保障专员负责救援物资储备。", "F11", "test"),
            GoldItem("F11-I11", "SYN-F11", "事故调查组，是指对事故原因进行调查的组织。", "F11", "test"),
        ),
    ),
    # ---------------------------------------------------------------- F12
    # 信息安全与权限管理.  Covers: synonym (06/07) and a compound (03).
    GoldFamily(
        family="F12",
        split="test",
        title="信息安全与权限管理",
        concepts=(
            GoldConcept("GC-F12-01", "用户权限", "entity_type",
                        "用户在信息系统中的操作权限", family="F12", split="test"),
            GoldConcept("GC-F12-02", "权限审批", "entity_type",
                        "对权限授予进行审批的行为", family="F12", split="test"),
            GoldConcept("GC-F12-03", "最小权限原则", "entity_type",
                        "按照履行职责需要授予权限的原则", family="F12", split="test",
                        phenomenon="compound"),
            GoldConcept("GC-F12-04", "账号管理", "entity_type",
                        "对信息系统账号进行设立与注销的活动", family="F12", split="test"),
            GoldConcept("GC-F12-05", "数据备份", "entity_type",
                        "对业务数据进行备份保存的操作", family="F12", split="test"),
            GoldConcept("GC-F12-06", "密钥管理", "entity_type",
                        "对加密密钥进行生成保管的活动", family="F12", split="test"),
            GoldConcept("GC-F12-07", "密钥保管", "entity_type",
                        "对加密密钥进行生成保管的活动", family="F12", split="test",
                        phenomenon="synonym"),
            GoldConcept("GC-F12-08", "安全审计", "entity_type",
                        "对信息系统行为进行审计的活动", family="F12", split="test"),
            GoldConcept("GC-F12-09", "访问控制", "entity_type",
                        "对系统资源访问实施控制的机制", family="F12", split="test"),
            GoldConcept("GC-F12-10", "安全管理专员", "role",
                        "负责账号权限与密钥安全的人员", family="F12", split="test"),
            GoldConcept("GC-F12-11", "数据恢复", "entity_type",
                        "将备份数据还原到运行状态的操作", family="F12", split="test"),
        ),
        mentions=(
            GoldMention("GM-F12-01", "F12-I1", "用户权限", "GC-F12-01", "F12", "test"),
            GoldMention("GM-F12-02", "F12-I2", "权限审批", "GC-F12-02", "F12", "test"),
            GoldMention("GM-F12-03", "F12-I3", "最小权限原则", "GC-F12-03", "F12", "test"),
            GoldMention("GM-F12-04", "F12-I4", "账号管理", "GC-F12-04", "F12", "test"),
            GoldMention("GM-F12-05", "F12-I5", "数据备份", "GC-F12-05", "F12", "test"),
            GoldMention("GM-F12-06", "F12-I6", "密钥管理", "GC-F12-06", "F12", "test"),
            GoldMention("GM-F12-07", "F12-I7", "密钥保管", "GC-F12-07", "F12", "test"),
            GoldMention("GM-F12-08", "F12-I8", "安全审计", "GC-F12-08", "F12", "test"),
            GoldMention("GM-F12-09", "F12-I9", "访问控制", "GC-F12-09", "F12", "test"),
            GoldMention("GM-F12-10", "F12-I10", "安全管理专员", "GC-F12-10", "F12", "test"),
            GoldMention("GM-F12-11", "F12-I11", "数据恢复", "GC-F12-11", "F12", "test"),
        ),
        relations=(
            GoldRelation("equivalent", "GC-F12-06", "GC-F12-07", "synonym",
                         "两条定义逐字相同，均为对加密密钥进行生成保管的活动", "F12", "test"),
        ),
        items=(
            GoldItem("F12-I1", "SYN-F12", "用户权限，是指用户在信息系统中的操作权限。", "F12", "test"),
            GoldItem("F12-I2", "SYN-F12", "权限审批，是指对权限授予进行审批的行为。", "F12", "test"),
            GoldItem("F12-I3", "SYN-F12", "最小权限原则，是指按照履行职责需要授予权限的原则。", "F12", "test"),
            GoldItem("F12-I4", "SYN-F12", "账号管理，是指对信息系统账号进行设立与注销的活动。", "F12", "test"),
            GoldItem("F12-I5", "SYN-F12", "数据备份，是指对业务数据进行备份保存的操作。", "F12", "test"),
            GoldItem("F12-I6", "SYN-F12", "密钥管理，是指对加密密钥进行生成保管的活动。", "F12", "test"),
            GoldItem("F12-I7", "SYN-F12", "密钥保管，是指对加密密钥进行生成保管的活动。", "F12", "test"),
            GoldItem("F12-I8", "SYN-F12", "安全审计，是指对信息系统行为进行审计的活动。", "F12", "test"),
            GoldItem("F12-I9", "SYN-F12", "访问控制，是指对系统资源访问实施控制的机制。", "F12", "test"),
            GoldItem("F12-I10", "SYN-F12", "由安全管理专员负责账号权限核查。", "F12", "test"),
            GoldItem("F12-I11", "SYN-F12", "数据恢复，是指将备份数据还原到运行状态的操作。", "F12", "test"),
        ),
    ),
)


FAMILIES: tuple[GoldFamily, ...] = _FAMILY_DEV + _FAMILY_TEST


def gold_families(split: str = "") -> list[GoldFamily]:
    """Every family, optionally restricted to one split."""
    if not split:
        return list(FAMILIES)
    return [f for f in FAMILIES if f.split == split]


def gold_concepts(split: str = "") -> list[GoldConcept]:
    """Every gold concept, optionally restricted to one split."""
    out: list[GoldConcept] = []
    for family in gold_families(split):
        out.extend(family.concepts)
    return out


def gold_mentions(split: str = "") -> list[GoldMention]:
    """Every gold mention, optionally restricted to one split."""
    out: list[GoldMention] = []
    for family in gold_families(split):
        out.extend(family.mentions)
    return out


def gold_relations(split: str = "") -> list[GoldRelation]:
    """Every gold relation, optionally restricted to one split."""
    out: list[GoldRelation] = []
    for family in gold_families(split):
        out.extend(family.relations)
    return out


def gold_items(split: str = "") -> list[GoldItem]:
    """Every synthetic clause, optionally restricted to one split."""
    out: list[GoldItem] = []
    for family in gold_families(split):
        out.extend(family.items)
    return out


def split_of(family: str) -> str:
    """The dev/test split of a family."""
    for candidate in FAMILIES:
        if candidate.family == family:
            return candidate.split
    raise KeyError(family)

def build_items(split: str = "") -> list:
    """The synthetic clauses as frozen Item objects of the shared contract."""
    from policy_comparison.hashing import text_hash
    from policy_comparison.schemas import Item, Side, SourceSpan

    out = []
    for gold_item in gold_items(split):
        out.append(
            Item(
                id=gold_item.id,
                side=Side.EXTERNAL,
                doc_id=gold_item.doc_id,
                doc_version="synthetic-1",
                article_path=(gold_item.family,),
                text=gold_item.text,
                source_span=SourceSpan(start=0, end=len(gold_item.text)),
                context=gold_item.text,
                scope_facets=gold_item.scope_facets,
                content_hash=text_hash(gold_item.text),
            )
        )
    return out


def mention_spans() -> dict:
    """The character span of every gold mention inside its own clause.

    The span is *derived* from the clause text and the annotated surface; it
    is never read back from the extractor, so the gold stays independent of
    the system under test.
    """
    texts = {item.id: item.text for item in gold_items()}
    out: dict = {}
    for mention in gold_mentions():
        text = texts[mention.item_id]
        start = text.find(mention.surface)
        if start < 0:
            raise ValueError(
                "gold mention " + mention.id + " does not occur in " + mention.item_id
            )
        out[mention.id] = (start, start + len(mention.surface))
    return out


def ambiguous_mentions() -> list:
    """The gold mentions whose surface occurs more than once in its clause.

    The gold span is the *first* occurrence, which is the one the definitional
    pattern picks.  The list is kept so that the test can check that the
    extractor anchors the same occurrence.
    """
    texts = {item.id: item.text for item in gold_items()}
    out = []
    for mention in gold_mentions():
        text = texts[mention.item_id]
        start = text.find(mention.surface)
        if start < 0:
            continue
        if text.find(mention.surface, start + 1) >= 0:
            out.append(mention.id)
    return out


def gold_clusters() -> dict:
    """The gold cluster of every gold mention: its concept node id."""
    return {m.id: m.concept_id for m in gold_mentions()}


def gold_equivalent_pairs() -> list:
    """The gold pairs of concept nodes that carry the same meaning."""
    return [(r.lhs, r.rhs) for r in gold_relations() if r.type == "equivalent"]


def export_gold_json(path) -> str:
    """Write the gold as the JSON that the experiment runner reads.

    The file is synthetic and may be committed; it carries no real regulation
    text and no annotation of a real document.
    """
    import json
    from pathlib import Path

    spans = mention_spans()
    payload = {
        "items": [
            {
                "id": item.id,
                "doc_id": item.doc_id,
                "article_path": [item.family],
                "text": item.text,
                "family": item.family,
                "split": item.split,
            }
            for item in gold_items()
        ],
        "mentions": [
            {
                "id": mention.id,
                "item_id": mention.item_id,
                "surface": mention.surface,
                "concept_id": mention.concept_id,
                "start": spans[mention.id][0],
                "end": spans[mention.id][1],
                "family": mention.family,
                "split": mention.split,
            }
            for mention in gold_mentions()
        ],
        "relations": [
            {
                "type": relation.type,
                "lhs": relation.lhs,
                "rhs": relation.rhs,
                "phenomenon": relation.phenomenon,
                "reasoning": relation.reasoning,
                "family": relation.family,
                "split": relation.split,
            }
            for relation in gold_relations()
        ],
        "concepts": [
            {
                "id": concept.id,
                "name": concept.name,
                "kind": concept.kind,
                "definition": concept.definition,
                "family": concept.family,
                "split": concept.split,
                "phenomenon": concept.phenomenon,
            }
            for concept in gold_concepts()
        ],
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return str(target)


def phenomenon_coverage() -> dict:
    """The gold evidence of every phenomenon class the acceptance list needs."""
    out: dict = {}
    for concept in gold_concepts():
        if concept.phenomenon:
            out.setdefault(concept.phenomenon, []).append(concept.id)
    for relation in gold_relations():
        out.setdefault(relation.phenomenon, []).append(
            relation.lhs + "/" + relation.rhs + " (" + relation.type + ")"
        )
    return out
