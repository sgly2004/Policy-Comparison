"""逐例错误分类 (Issue #3, R2-02).

消融实验要回答的是"低准确率主要来自哪一环", 所以每个失败案例必须落到
**一个**可判定的错误类别上, 而不是笼统地记成"不匹配"。

分类完全确定性: 只用 gold 槽位、生成 AST 的投影、候选表与审查结果做比较,
不使用模型判断。

类别 (Issue #3 指定):

* source_semantics_missing  源语义漏抽: gold 有的语义成分在生成结果里没有;
* candidate_recall_failure   候选召回失败: 该概念根本不在给模型的候选表里;
* wrong_binding              错绑: 绑定到了候选表里的另一个概念;
* signature_arity_unit       签名 / arity / 单位 / 阈值不符;
* logic_structure            逻辑结构或模态不符 (多义务、OR、否定、例外);
* source_span                来源 span 不落在原文里;
* review_false_reject        独立审查错拒了本该可编译的规范;
* not_expressible            真实不可表达 (gold 预期不可编译);
* hallucinated_symbol        生成了注册表里不存在的符号。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

from ..schemas import Norm
from .metrics import SLOT_NAMES, slots_of

#: Issue #3 指定的错误类别 (顺序即报告顺序)
ERROR_CLASSES: tuple[str, ...] = (
    "source_semantics_missing",
    "candidate_recall_failure",
    "wrong_binding",
    "signature_arity_unit",
    "logic_structure",
    "source_span",
    "review_false_reject",
    "not_expressible",
    "hallucinated_symbol",
)

#: 槽位 -> 概念符号所在的槽 (用于区分漏抽与错绑)
SYMBOL_SLOTS = (
    "action",
    "scope_concept",
    "condition_concept",
    "proposition_concept",
    "carrier",
)


@dataclass(frozen=True)
class ErrorFinding:
    """一个失败案例的归因。"""

    item_id: str
    error_class: str
    detail: str
    slot: str = ""
    expected: str = ""
    actual: str = ""

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "error_class": self.error_class,
            "detail": self.detail,
            "slot": self.slot,
            "expected": self.expected,
            "actual": self.actual,
        }


def _evidence_in_text(norm: Norm, text: str) -> bool:
    """规范的每条证据引文都必须逐字落在原文中。"""
    for ref in norm.evidence:
        if ref.span is None:
            continue
        start = ref.span.start
        end = ref.span.end
        if start < 0 or end > len(text) or end <= start:
            return False
        if not text[start:end].strip():
            return False
    return True


def classify_item(
    item_id: str,
    gold_slots: dict[str, set[str]],
    rules: Sequence[Norm],
    *,
    text: str = "",
    candidate_ids: Optional[Iterable[str]] = None,
    registry_ids: Optional[Iterable[str]] = None,
    rejected_rules: Sequence[Norm] = (),
    expect_compilable: bool = True,
) -> list[ErrorFinding]:
    """把一条条款的失败归因到错误类别。"""
    findings: list[ErrorFinding] = []
    if not expect_compilable:
        return [
            ErrorFinding(
                item_id=item_id,
                error_class="not_expressible",
                detail="gold 标注该条款预期不可编译",
            )
        ]

    candidates = set(candidate_ids or ())
    registry = set(registry_ids or ())

    generated_slots: dict[str, set[str]] = {name: set() for name in SLOT_NAMES}
    for rule in rules:
        for name, values in slots_of(rule).items():
            generated_slots.setdefault(name, set()).update(values)

    # 1. 源语义漏抽 / 候选召回失败
    for name in SLOT_NAMES:
        want = set(gold_slots.get(name, set()))
        got = generated_slots.get(name, set())
        for value in sorted(want - got):
            if name in SYMBOL_SLOTS and candidates and value not in candidates:
                findings.append(
                    ErrorFinding(
                        item_id=item_id,
                        error_class="candidate_recall_failure",
                        detail=f"gold 的 {name}={value} 不在候选表里",
                        slot=name,
                        expected=value,
                    )
                )
            elif name == "threshold":
                findings.append(
                    ErrorFinding(
                        item_id=item_id,
                        error_class="signature_arity_unit",
                        detail=f"阈值 {value} 未被生成",
                        slot=name,
                        expected=value,
                    )
                )
            else:
                findings.append(
                    ErrorFinding(
                        item_id=item_id,
                        error_class="source_semantics_missing",
                        detail=f"gold 的 {name}={value} 在生成结果里缺失",
                        slot=name,
                        expected=value,
                    )
                )

    # 2. 错绑: 生成的符号与 gold 的符号不同, 且都在候选表里
    for name in SYMBOL_SLOTS:
        want = set(gold_slots.get(name, set()))
        got = generated_slots.get(name, set())
        for value in sorted(got - want):
            if registry and value not in registry:
                findings.append(
                    ErrorFinding(
                        item_id=item_id,
                        error_class="hallucinated_symbol",
                        detail=f"{name}={value} 不在概念库里",
                        slot=name,
                        actual=value,
                    )
                )
            elif want:
                findings.append(
                    ErrorFinding(
                        item_id=item_id,
                        error_class="wrong_binding",
                        detail=(
                            f"{name} 绑定到 {value}, gold 要求 "
                            + "/".join(sorted(want))
                        ),
                        slot=name,
                        expected="/".join(sorted(want)),
                        actual=value,
                    )
                )

    # 3. 逻辑结构 / 模态
    want_modality = set(gold_slots.get("modality", set()))
    got_modality = generated_slots.get("modality", set())
    if want_modality and got_modality and want_modality != got_modality:
        findings.append(
            ErrorFinding(
                item_id=item_id,
                error_class="logic_structure",
                detail=(
                    "模态不符: gold "
                    + "/".join(sorted(want_modality))
                    + ", 生成 "
                    + "/".join(sorted(got_modality))
                ),
                slot="modality",
                expected="/".join(sorted(want_modality)),
                actual="/".join(sorted(got_modality)),
            )
        )
    want_shape = set(gold_slots.get("connective", set()))
    got_shape = generated_slots.get("connective", set())
    if want_shape and got_shape and want_shape != got_shape:
        findings.append(
            ErrorFinding(
                item_id=item_id,
                error_class="logic_structure",
                detail=(
                    "连接结构不符: gold "
                    + "/".join(sorted(want_shape))
                    + ", 生成 "
                    + "/".join(sorted(got_shape))
                ),
                slot="connective",
                expected="/".join(sorted(want_shape)),
                actual="/".join(sorted(got_shape)),
            )
        )

    # 4. 来源 span
    if text:
        for rule in rules:
            if not _evidence_in_text(rule, text):
                findings.append(
                    ErrorFinding(
                        item_id=item_id,
                        error_class="source_span",
                        detail=f"规范 {rule.rule_id} 的证据引文不落在原文里",
                        actual=rule.rule_id,
                    )
                )

    # 5. 审查错拒
    for rule in rejected_rules:
        findings.append(
            ErrorFinding(
                item_id=item_id,
                error_class="review_false_reject",
                detail=f"规范 {rule.rule_id} 被审查拒绝",
                actual=rule.rule_id,
            )
        )

    return findings


def summarise(findings: Sequence[ErrorFinding]) -> dict[str, int]:
    """按类别计数 (分母另计, 类别之和可能大于条款数)。"""
    out = {name: 0 for name in ERROR_CLASSES}
    for finding in findings:
        out[finding.error_class] = out.get(finding.error_class, 0) + 1
    return out
