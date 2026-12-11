"""R5-02 的冻结文本语料 (Issue #6 / R5-02).

Issue #6 要求混合 oracle 的四个配置"全部输入来自同一冻结文本/事实/标注集":

* **Gold ontology + auto IR**  : 概念库用 gold, IR 由模型从原文编译;
* **auto ontology + Gold IR**  : 概念库由 M1 自动构建, IR 用 gold;
* **D-auto**                   : 概念库与 IR 全部自动;
* **D-oracle**                 : 概念库与 IR 全部 gold (上界)。

要跑这四个配置, 冻结矩阵 (tests/fixtures/m5_matrix.py) 还缺一样东西: 条款原文。
本模块用 policy_comparison.evaluation.textual 把矩阵的 typed AST **确定性地**
渲染成中文原文, 于是"原文"与"gold IR"同源且逐字可复现, 四个配置拿到的是
同一份输入。

**口径限制 (必须随结果披露)**: 原文由 gold IR 反向渲染, 因此 auto IR 一臂
测的是编译管线 (概念绑定、单位换算、阈值方向、AND/OR、模态) 是否走得通,
而不是自然语言的抗噪能力; 自然语言难度由 M2 的真实条款与 R5-01 的真实数据
承担。把本实验的 auto IR 分数说成"制度理解能力"是错误的。

语料指纹 FINGERPRINT 覆盖 (条款原文, 背景事实, 冻结期望) 三者; 任何一项
变化都会改变指纹, 便于识别"换了测试集还当同一集复验"。
"""
from __future__ import annotations

import json

from dataclasses import dataclass

from policy_comparison.evaluation.textual import concept_names, render_norm
from policy_comparison.hashing import content_hash
from policy_comparison.schemas import Fact, Norm
from tests.fixtures.m5_matrix import CONCEPTS, MATRIX


#: 概念 id -> 中文名 (渲染时用)。
NAMES: dict[str, str] = concept_names({c.id: c for c in CONCEPTS})


@dataclass(frozen=True)
class TextClause:
    """一条条款的原文与它对应的 gold IR。"""

    rule_id: str
    text: str
    gold: Norm


@dataclass(frozen=True)
class TextCase:
    """一条查询: 外规原文 + 内规原文 + 事实 + 冻结期望。"""

    id: str
    t_code: str
    title: str
    target: TextClause
    internals: tuple[TextClause, ...]
    facts: tuple[Fact, ...]
    expected: dict
    notes: str


def _clause(norm: Norm) -> TextClause:
    return TextClause(rule_id=norm.rule_id, text=render_norm(norm, NAMES), gold=norm)


def _build() -> tuple[TextCase, ...]:
    cases: list[TextCase] = []
    for q in MATRIX:
        cases.append(
            TextCase(
                id=q.id,
                t_code=q.t_code,
                title=q.title,
                target=_clause(q.target),
                internals=tuple(_clause(r) for r in q.rules),
                facts=tuple(q.facts),
                expected=dict(q.expected),
                notes=q.notes,
            )
        )
    return tuple(cases)


CORPUS: tuple[TextCase, ...] = _build()


def corpus_fingerprint() -> str:
    """(原文, 事实, 期望) 三者的联合指纹。"""
    payload = [
        {
            "id": c.id,
            "target": c.target.text,
            "internals": [[r.rule_id, r.text] for r in c.internals],
            "facts": [f.model_dump(mode="json") for f in c.facts],
            "expected": c.expected,
        }
        for c in CORPUS
    ]
    return content_hash(payload)


FINGERPRINT: str = corpus_fingerprint()


__all__ = [
    "CORPUS",
    "FINGERPRINT",
    "NAMES",
    "TextCase",
    "TextClause",
    "corpus_fingerprint",
]
