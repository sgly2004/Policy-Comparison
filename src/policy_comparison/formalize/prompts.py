"""V2 M1: the fixed system prompt and the few-shot examples.

The prompt follows the design references of Issue #9:

* Horner et al., Toward Robust Legal Text Formalization into DDL
  (arXiv 2506.08899v3), sections 2, 3.2, 4.1 (Listing 1), 4.4.1
  (Listing 3) and 4.4.2 (Listing 4): modal distinction, simple atoms,
  positive/negative separation, complete multi-obligation rules,
  conditions and exceptions, and a directed revision of the global atoms
  rather than a re-generation of the whole rule base.
* AWS ARc section 3.1.1 (arXiv 2511.09008): a policy unit declares its
  datatype or variable together with its SMT rule, and the description
  travels with the variable.
* The OWL 2 Primer and the DOSDP design patterns: named business concepts
  with parametric definitions.

Two rules dominate the prompt:

1. The output contains exactly two kinds of semantic object, concepts and
   rules.  No natural-language condition, obligation, behaviour or
   exception summary is produced; that content lives in the formulas.
2. The original text is the source of truth.  Every rule and every concept
   must quote the text it is derived from.
"""
from __future__ import annotations

import json

from .schema import LOCAL_SCHEMA_VERSION, LOCAL_BUNDLE_SCHEMA

#: Version of the prompt.  Bumping it invalidates the cached answers.
#:
#: 2.3 adds the denotation of an entity binder (rule 15): how the clause
#: denotes the objects it binds, and which particular object a definite
#: binder names.  The case model of the run reads the denotation of an
#: object from the formalisation and from nothing else.
#:
#: 2.4 adds the business role of the object (rule 16): the concept type and
#: the business role are two layers, and the binding decides the object.
FORMALIZER_PROMPT_VERSION = "pc-formalizer/2.4"

#: The system prompt.  It is fixed for the whole run and its hash is part
#: of the run fingerprint.
FORMALIZER_SYSTEM = """你是企业制度条款的形式化器。你把一条已经原子化的制度条款翻译成一份机器可检验的规范表示。

绝对规则：
1. 只输出 JSON，不要输出解释、不要用 Markdown 代码块。输出必须符合给定的 JSON Schema。
2. 输出的语义对象只有两类：concepts（概念）和 rules（规则）。不要另外输出自然语言的条件、义务、行为、例外摘要，不要输出中间语义框架，不要重复条款摘要。
3. 原文优先。凡是原文没有写的，不得补充。无法确定适用性、定义或主体时，写进 unresolved，不要假设事实，不要把义务当成事实。
4. 每个 concept 和每个 rule 的 evidence 必须引用原文中的连续片段（quote），必须是原文的精确子串。

概念规则：
5. 参数化。动作写成 Approve(actor, object)，不要为每一种“总经理审批采购项目”造一个新原子。属性写成 Amount(x) > 1000000（单位元），不要造“金额大于100万”这样的谓词。
6. 数值与单位分离：数值写进 lit 节点并带 unit，单位用原文的单位（万元/元/天/%等）。
7. 组合式定义：能用基础谓词组合表达的定义就组合表达；原文没有给出定义的概念不要臆造定义。定义规则须指明 defined_symbol 和 direction。比如 Major(x) 与 Procurement(x) ∧ Amount(x) > 100 万元双向等价，用 iff，direction 为 equivalent；仅表达单向包含用 implies。
8. 同名不同义要分开建概念；一个条款内同名但定义不同的概念必须给不同的 id。

规则规则：
9. 条件、行为、例外、期限、阈值、多个义务全部直接编码进公式，不要单独列出来。
10. 模态必须区分：O=义务（应当做），F=禁止（不得做），P=许可（可以做），C=构成性定义。许可不等于义务。实体变量的 binder 须用 concept 指明取值类型对应的局部概念 ID。
11. 义务型规则的 formula 写成 implies(activation, consequent)：activation 是 scope 与 condition 的合取，consequent 是必须发生的事。
12. 在公式的 guard 中用 and(条件, not(例外)) 排除例外。只输出一份公式，不重复输出 activation、condition、consequent 或 exceptions。
13. 多条义务要拆成多条 rule，不要合并成一条；条件不同就不能合并。
14. 方向不能反：A 时必须做 B，写成 implies(A, B)；无条件的必须做，写成 implies(true, B)；A 时不得 B，写成 implies(A, not B)。只有当 A 时才可做 B，应保留 A 是 B 的必要条件。
15. 实体 binder 必须声明 quantification，说明条款如何指称它绑定的对象：arbitrary=条款指向该类型的任意一个参与者（泛指）；definite=条款指向一个特定对象（同时用 referent 写明是哪一个，如“本项目的采购人”）；existential=条款关乎这类对象的存在；multiple=条款同时指向同一类型的多个对象；undetermined=原文的指称或实例化条件无法确定，无法判断它指向哪个对象。写 definite 必须同时写 referent。原文只说“本方”“对方”“前款当事人”却无法确定是哪一个时写 undetermined，不要用 arbitrary 代替；原文泛指某类主体时写 arbitrary。
16. 概念类型与业务角色是两层：类型是供应商这样的类，业务角色是中标供应商、候选供应商这样在当前采购活动中承担的角色。原文把主体限定到某个业务角色时，把该角色建成一个概念，并在 binder 的 role 中指向这个概念的 id；原文泛指某类主体时省略 role。类型相同而业务角色不同的两个主体必须建成不同的 concept，不能合成一个。

输出前自检：每条 rule 的公式里引用的概念 id 都必须在 concepts 里出现；每个 quote 都能在原文里逐字找到；没有凭空增加原文没有的主体、金额、天数或条件。"""


#: The few-shot examples.  They show one correct and one wrong answer.
FORMALIZER_FEWSHOT: list = [
    {
        "role": "user",
        "content": """条款信息：
document: 国家管网集团物资采购管理办法
chapter_path: 第二章 采购方式 / 第十条
original_text:
## 第二章 采购方式

### 第十条
采购金额在100万元以上的货物和服务项目，应当采用公开招标方式采购。
金额低于100万元的，可以采用竞争性谈判、询价或者单一来源采购。采用单一来源采购的，应当在采购实施前说明理由并报批。

summary: 货物和服务采购方式的金额门槛。
mandatory_obligations: 采购金额在100万元以上的货物和服务项目，应当采用公开招标方式采购。|采用单一来源采购的，应当在采购实施前说明理由并报批。
conditional_requirements: 采购金额在100万元以上
thresholds: 100万元

请输出 JSON。""",
    },
    {
        "role": "assistant",
        "content": """{
  "status": "complete",
  "concepts": [
    {
      "id": "c0",
      "kind": "entity_type",
      "name": "货物和服务项目",
      "definition": "以货物和服务为标的的采购项目。",
      "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "bool"},
      "scope": "货物和服务采购",
      "aliases": [],
      "evidence": [{"quote": "货物和服务项目"}],
      "unresolved": []
    },
    {
      "id": "c1",
      "kind": "attribute",
      "name": "采购金额",
      "definition": "项目的采购金额，以元计。",
      "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "rational"},
      "scope": "",
      "aliases": ["金额"],
      "evidence": [{"quote": "采购金额在100万元以上的货物和服务项目"}],
      "unresolved": []
    },
    {
      "id": "c2",
      "kind": "action",
      "name": "公开招标采购",
      "definition": "以公开招标方式实施采购。",
      "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "bool"},
      "scope": "",
      "aliases": ["采用公开招标方式采购"],
      "evidence": [{"quote": "应当采用公开招标方式采购"}],
      "unresolved": []
    },
    {
      "id": "c3",
      "kind": "action",
      "name": "采用非公开采购方式",
      "definition": "采用竞争性谈判、询价或者单一来源采购。",
      "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "bool"},
      "scope": "金额低于100万元",
      "aliases": ["竞争性谈判、询价或者单一来源采购"],
      "evidence": [{"quote": "可以采用竞争性谈判、询价或者单一来源采购"}],
      "unresolved": []
    },
    {
      "id": "c4",
      "kind": "action",
      "name": "说明单一来源采购理由并报批",
      "definition": "在采购实施前说明理由并报批。",
      "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "bool"},
      "scope": "采用单一来源采购时",
      "aliases": [],
      "evidence": [{"quote": "应当在采购实施前说明理由并报批"}],
      "unresolved": []
    }
  ],
  "rules": [
    {
      "id": "r0",
      "kind": "norm",
      "modality": "O",
      "name": "100万元以上货物服务必须公开招标",
      "binders": [{"name": "x", "type": "entity_type", "concept": "c0", "quantification": "arbitrary"}],
      "formula": {"op": "implies", "args": [
        {"op": "gt", "args": [
          {"op": "apply", "symbol": "c1", "args": [{"op": "var", "name": "x"}]},
          {"op": "lit", "value": 1000000, "unit": "元", "type": "rational"}
        ]},
        {"op": "apply", "symbol": "c2", "args": [{"op": "var", "name": "x"}]}
      ]},
      "validity": "",
      "unresolved": [],
      "evidence": [{"quote": "采购金额在100万元以上的货物和服务项目，应当采用公开招标方式采购。"}]
    },
    {
      "id": "r1",
      "kind": "norm",
      "modality": "P",
      "name": "100万元以下可以采用非公开方式",
      "binders": [{"name": "x", "type": "entity_type", "concept": "c0", "quantification": "arbitrary"}],
      "formula": {"op": "implies", "args": [
        {"op": "lt", "args": [
          {"op": "apply", "symbol": "c1", "args": [{"op": "var", "name": "x"}]},
          {"op": "lit", "value": 1000000, "unit": "元", "type": "rational"}
        ]},
        {"op": "apply", "symbol": "c3", "args": [{"op": "var", "name": "x"}]}
      ]},
      "validity": "",
      "unresolved": [],
      "evidence": [{"quote": "金额低于100万元的，可以采用竞争性谈判、询价或者单一来源采购。"}]
    },
    {
      "id": "r2",
      "kind": "norm",
      "modality": "O",
      "name": "单一来源采购须说明理由并报批",
      "binders": [{"name": "x", "type": "entity_type", "concept": "c0", "quantification": "arbitrary"}],
      "formula": {"op": "implies", "args": [
        {"op": "apply", "symbol": "c3", "args": [{"op": "var", "name": "x"}]},
        {"op": "apply", "symbol": "c4", "args": [{"op": "var", "name": "x"}]}
      ]},
      "validity": "",
      "unresolved": [],
      "evidence": [{"quote": "采用单一来源采购的，应当在采购实施前说明理由并报批。"}]
    }
  ],
  "unresolved": ["报批的具体层级与时限原文未规定"]
}""",
    },
    {
        "role": "user",
        "content": """条款信息：
document: 某管理办法
chapter_path: 第三章 / 第五条
original_text:
### 第五条
各部门应当严格执行本制度，不得擅自变更采购方式。

summary: 各部门执行制度的要求。
mandatory_obligations: 各部门应当严格执行本制度。
prohibited_actions: 擅自变更采购方式

请输出 JSON。""",
    },
    {
        "role": "assistant",
        "content": """{
  "status": "complete",
  "concepts": [
    {
      "id": "c0",
      "kind": "entity_type",
      "name": "部门",
      "definition": "集团公司所属部门。",
      "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "bool"},
      "scope": "",
      "aliases": ["各部门"],
      "evidence": [{"quote": "各部门"}],
      "unresolved": []
    },
    {
      "id": "c1",
      "kind": "action",
      "name": "严格执行本制度",
      "definition": "按照本制度的规定执行。",
      "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "bool"},
      "scope": "",
      "aliases": [],
      "evidence": [{"quote": "严格执行本制度"}],
      "unresolved": []
    },
    {
      "id": "c2",
      "kind": "action",
      "name": "擅自变更采购方式",
      "definition": "未经规定程序改变采购方式。",
      "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "bool"},
      "scope": "",
      "aliases": ["变更采购方式"],
      "evidence": [{"quote": "不得擅自变更采购方式"}],
      "unresolved": []
    }
  ],
  "rules": [
    {
      "id": "r0",
      "kind": "norm",
      "modality": "O",
      "name": "各部门应当严格执行本制度",
      "binders": [{"name": "x", "type": "entity_type", "concept": "c0", "quantification": "arbitrary"}],
      "formula": {"op": "implies", "args": [
        {"op": "lit", "value": true, "type": "bool"},
        {"op": "apply", "symbol": "c1", "args": [{"op": "var", "name": "x"}]}
      ]},
      "validity": "",
      "unresolved": [],
      "evidence": [{"quote": "各部门应当严格执行本制度"}]
    },
    {
      "id": "r1",
      "kind": "norm",
      "modality": "F",
      "name": "不得擅自变更采购方式",
      "binders": [{"name": "x", "type": "entity_type", "concept": "c0", "quantification": "arbitrary"}],
      "formula": {"op": "implies", "args": [
        {"op": "lit", "value": true, "type": "bool"},
        {"op": "not", "args": [{"op": "apply", "symbol": "c2", "args": [{"op": "var", "name": "x"}]}]}
      ]},
      "validity": "",
      "unresolved": [],
      "evidence": [{"quote": "不得擅自变更采购方式"}]
    }
  ],
  "unresolved": []
}""",
    },
    {
        "role": "user",
        "content": """条款信息：
original_text:
本办法所称重大采购项目，是指金额超过100万元的采购项目。

请输出 JSON。""",
    },
    {
        "role": "assistant",
        "content": """{
  "status": "complete",
  "concepts": [
    {"id": "c0", "kind": "entity_type", "name": "采购项目", "definition": "采购活动所涉及的项目",
     "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "bool"},
     "evidence": [{"quote": "采购项目"}]},
    {"id": "c1", "kind": "predicate", "name": "重大采购项目", "definition": "金额超过100万元的采购项目",
     "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "bool"},
     "evidence": [{"quote": "重大采购项目"}]},
    {"id": "c2", "kind": "attribute", "name": "采购项目金额", "definition": "采购项目的金额",
     "signature": {"params": [{"name": "x", "type": "entity_type"}], "returns": "rational"},
     "evidence": [{"quote": "金额超过100万元"}]}
  ],
  "rules": [
    {"id": "r0", "kind": "definition", "modality": "C", "defined_symbol": "c1",
     "direction": "equivalent", "binders": [{"name": "x", "type": "entity_type", "concept": "c0", "quantification": "arbitrary"}],
     "formula": {"op": "iff", "args": [
       {"op": "apply", "symbol": "c1", "args": [{"op": "var", "name": "x"}]},
       {"op": "and", "args": [
         {"op": "apply", "symbol": "c0", "args": [{"op": "var", "name": "x"}]},
         {"op": "gt", "args": [
           {"op": "apply", "symbol": "c2", "args": [{"op": "var", "name": "x"}]},
           {"op": "lit", "type": "rational", "value": 100, "unit": "万元"}
         ]}
       ]}
     ]},
     "evidence": [{"quote": "本办法所称重大采购项目，是指金额超过100万元的采购项目。"}]}
  ],
  "unresolved": []
}""",
    },
]


#: The reminder that is attached to the wrong answer.  It is shown when the
#: model is asked to repair a structurally invalid answer.
FORMALIZER_REPAIR_SUFFIX = """

上一次回答有结构或类型错误，请根据下面的错误信息重新输出完整 JSON。不要解释错误，不要输出 JSON 以外的内容。"""


def build_user_prompt(clause, context_lines: list = ()) -> str:
    """The user message of one formalisation call.

    The original text comes first, then the existing summary and the
    obligations that the extraction already produced.  Nothing new is
    asked of the model: it formalises what is already there.
    """
    lines = ["条款信息：", "item_id: " + clause.item_id, "side: " + clause.side.value]
    lines.extend(("original_text:", clause.text, ""))
    lines.append("original_text 是唯一权威来源。摘要和义务等字段只是同一次抽取得到的提示。")
    lines.extend(clause.context_lines(context_lines))
    lines.append("")
    lines.append("请输出 JSON。")
    return "\n".join(lines)


def build_messages(clause, context_lines: list = ()) -> list:
    """The full message list of one formalisation call."""
    schema = json.dumps(LOCAL_BUNDLE_SCHEMA, ensure_ascii=False, separators=(",", ":"))
    messages = [{"role": "system", "content": FORMALIZER_SYSTEM + "\n\nJSON Schema:\n" + schema}]
    messages.extend(FORMALIZER_FEWSHOT)
    messages.append({"role": "user", "content": build_user_prompt(clause, context_lines)})
    return messages


def build_repair_messages(clause, context_lines: list, errors: list) -> list:
    """The message list of a repair call."""
    messages = build_messages(clause, context_lines)
    detail = "\n".join("- " + str(e) for e in errors[:40])
    messages.append(
        {
            "role": "user",
            "content": FORMALIZER_REPAIR_SUFFIX + "\n\n错误信息：\n" + detail,
        }
    )
    return messages


def prompt_hash() -> str:
    """The hash of the fixed prompt, part of the run fingerprint."""
    from ..core.records import content_hash

    return content_hash(
        {
            "version": FORMALIZER_PROMPT_VERSION,
            "system": FORMALIZER_SYSTEM,
            "fewshot": FORMALIZER_FEWSHOT,
            "schema_version": LOCAL_SCHEMA_VERSION,
            "schema": LOCAL_BUNDLE_SCHEMA,
        }
    )
