"""独立双向审查与修订 (Issue #3 / M2-03).

审查器与编译器是两个独立调用：独立提示词、独立模型、独立 pass。审查做
两件事：

1. 双向审查: 原文 -> AST 找遗漏 (关键条件丢失、作用域漂移)；
   AST -> 原文 找幻觉 (原文没有的概念、数值、结论)。
2. 结构化修订: 只允许 patch 操作，补丁打在草稿上，重新编译得到修订后的
   typed AST。拒绝项与原始结果全部保留，不做覆盖式替换。

行为案例由审查器给出正例/反例/不适用例，随后由 evaluate.py 实际执行。
"""
from __future__ import annotations

import copy
import threading
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from ..schemas import Modality, Norm
from .compile import CompileResult, compile_draft
from .draft import Atom, CompileDraft, DraftException, DraftNorm
from .ports import LLMBackend, LLMRequest
from .prompts import REVIEWER_PROMPT_VERSION, build_reviewer_prompt
from .render import render_norm

REVIEW_PATCH_VERSION = "m2-review-patch-v1"


class ReviewFinding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[
        "omission",
        "scope_drift",
        "hallucination",
        "numeric_hallucination",
        "conclusion_drift",
        "modality_error",
        "other",
    ]
    draft_id: str = ""
    slot: str = ""
    quote: str = ""
    detail: str = ""
    severity: Literal["critical", "major", "minor"] = "major"


class ReviewCase(BaseModel):
    """审查器给出的行为案例。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    kind: Literal["positive", "negative", "inactive"]
    draft_id: str = ""
    binders: dict[str, str] = Field(default_factory=dict)
    facts: dict[str, dict[str, Any]] = Field(default_factory=dict)
    expected: Literal["satisfaction", "violation", "inactive"]
    description: str = ""


class ReviewPatch(BaseModel):
    """结构化修订操作。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    op: Literal[
        "add_condition",
        "set_condition",
        "set_scope",
        "add_exception",
        "remove_exception",
        "set_modality",
        "set_consequent",
        "reject",
    ]
    draft_id: str
    condition: Optional[Atom] = None
    scope: Optional[Atom] = None
    consequent: Optional[Atom] = None
    exception: Optional[DraftException] = None
    exception_id: Optional[str] = None
    modality: Optional[Modality] = None
    reason: str = ""


class ReviewDraft(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: Literal["accept", "revise", "reject"] = "accept"
    findings: tuple[ReviewFinding, ...] = ()
    cases: tuple[ReviewCase, ...] = ()
    patches: tuple[ReviewPatch, ...] = ()
    notes: str = ""


_REVIEW_SCHEMA: dict[str, Any] | None = None
_REVIEW_SCHEMA_LOCK = threading.Lock()


def review_json_schema() -> dict[str, Any]:
    """给模型的审查输出 Schema。

    与 ``draft_json_schema()`` 同理: pydantic 2.10 的 ``model_json_schema()``
    并发调用会在 native 层段错误, 因此只生成一次并缓存, 返回深拷贝。
    """
    global _REVIEW_SCHEMA
    if _REVIEW_SCHEMA is None:
        with _REVIEW_SCHEMA_LOCK:
            if _REVIEW_SCHEMA is None:
                _REVIEW_SCHEMA = ReviewDraft.model_json_schema()
    return copy.deepcopy(_REVIEW_SCHEMA)


@dataclass
class ReviewOutcome:
    """一次审查的完整结果 (原始结果全部保留)。"""

    item_id: str
    verdict: str
    findings: tuple[ReviewFinding, ...] = ()
    cases: tuple[ReviewCase, ...] = ()
    patches: tuple[ReviewPatch, ...] = ()
    applied_patches: tuple[str, ...] = ()
    failed_patches: tuple[str, ...] = ()
    revised_rules: tuple[Norm, ...] = ()
    rejected_draft_ids: tuple[str, ...] = ()
    original_rules: tuple[Norm, ...] = ()
    notes: str = ""
    errors: tuple[str, ...] = ()
    prompt_version: str = REVIEWER_PROMPT_VERSION
    usage: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "verdict": self.verdict,
            "prompt_version": self.prompt_version,
            "findings": [f.model_dump() for f in self.findings],
            "cases": [c.model_dump() for c in self.cases],
            "patches": [p.model_dump(mode="json") for p in self.patches],
            "applied_patches": list(self.applied_patches),
            "failed_patches": list(self.failed_patches),
            "rejected_draft_ids": list(self.rejected_draft_ids),
            "notes": self.notes,
            "errors": list(self.errors),
        }


def apply_patches(
    draft: CompileDraft,
    patches: Sequence[ReviewPatch],
) -> tuple[CompileDraft, list[str], list[str], list[str]]:
    """把补丁打到草稿上。返回 (新草稿, 已应用说明, 失败说明, 被拒草稿 id)。

    补丁只做局部结构化修改；任何非法补丁都记为失败并保留原草稿，
    绝不"尽力而为"地改写语义。
    """
    norms: dict[str, DraftNorm] = {n.draft_id: n for n in draft.norms}
    order = [n.draft_id for n in draft.norms]
    applied: list[str] = []
    failed: list[str] = []
    rejected: list[str] = []

    for patch in patches:
        target = norms.get(patch.draft_id)
        if target is None:
            failed.append(f"{patch.op}: 未知 draft_id={patch.draft_id}")
            continue
        try:
            updated = _apply_one(target, patch)
        except ValueError as exc:
            failed.append(f"{patch.op}@{patch.draft_id}: {exc}")
            continue
        if updated is None:
            rejected.append(patch.draft_id)
            applied.append(f"{patch.op}@{patch.draft_id}: 拒绝该草稿")
            continue
        norms[patch.draft_id] = updated
        applied.append(f"{patch.op}@{patch.draft_id}")

    new_norms = tuple(norms[d] for d in order if d in norms)
    new_draft = CompileDraft(norms=new_norms, new_concepts=draft.new_concepts)
    return new_draft, applied, failed, rejected


def _apply_one(norm: DraftNorm, patch: ReviewPatch) -> Optional[DraftNorm]:
    data = norm.model_dump()
    if patch.op == "add_condition":
        if patch.condition is None:
            raise ValueError("add_condition 缺少 condition")
        current = data.get("condition")
        if current is None:
            data["condition"] = patch.condition.model_dump()
        else:
            data["condition"] = {
                "kind": "and",
                "args": [current, patch.condition.model_dump()],
                "evidence": patch.condition.evidence,
            }
        return DraftNorm.model_validate(data)
    if patch.op == "set_condition":
        data["condition"] = patch.condition.model_dump() if patch.condition else None
        return DraftNorm.model_validate(data)
    if patch.op == "set_scope":
        data["scope"] = patch.scope.model_dump() if patch.scope else None
        return DraftNorm.model_validate(data)
    if patch.op == "add_exception":
        if patch.exception is None:
            raise ValueError("add_exception 缺少 exception")
        exceptions = list(data.get("exceptions") or [])
        exceptions.append(patch.exception.model_dump())
        data["exceptions"] = exceptions
        return DraftNorm.model_validate(data)
    if patch.op == "remove_exception":
        excs = [e for e in (data.get("exceptions") or []) if e.get("id") != patch.exception_id]
        data["exceptions"] = excs
        return DraftNorm.model_validate(data)
    if patch.op == "set_modality":
        if patch.modality is None:
            raise ValueError("set_modality 缺少 modality")
        data["modality"] = patch.modality.value
        return DraftNorm.model_validate(data)
    if patch.op == "set_consequent":
        if patch.consequent is None:
            raise ValueError("set_consequent 缺少 consequent")
        data["consequent"] = patch.consequent.model_dump()
        return DraftNorm.model_validate(data)
    if patch.op == "reject":
        return None
    raise ValueError(f"未知补丁 {patch.op}")


def run_review(
    item,
    compile_result: CompileResult,
    backend: LLMBackend,
    candidates: Sequence = (),
    max_tokens: int = 4096,
) -> ReviewOutcome:
    """对一次编译结果做独立审查，并应用结构化修订。"""
    from .draft import extract_json_object

    if compile_result.draft is None:
        return ReviewOutcome(item_id=item.id, verdict="accept", errors=("没有草稿可审",))

    rendered = "\n".join(render_norm(n) for n in compile_result.rules) or "(无通过校验的规则)"
    system, user = build_reviewer_prompt(
        item,
        rendered,
        candidates=candidates,
        schema=review_json_schema(),
    )
    request = LLMRequest(
        system=system,
        user=user,
        json_schema=review_json_schema(),
        temperature=0.0,
        max_tokens=max_tokens,
        tag="review",
    )
    try:
        response = backend.chat(request)
    except Exception as exc:  # noqa: BLE001 - 审查失败必须显式记录
        return ReviewOutcome(
            item_id=item.id,
            verdict="reject",
            original_rules=compile_result.rules,
            errors=(f"审查调用失败: {exc}",),
        )

    try:
        payload = extract_json_object(response.text)
        review = ReviewDraft.model_validate(payload)
    except Exception as exc:  # noqa: BLE001
        return ReviewOutcome(
            item_id=item.id,
            verdict="reject",
            original_rules=compile_result.rules,
            errors=(f"审查输出无法解析: {exc}",),
            usage=response.usage,
        )

    new_draft, applied, failed, rejected = apply_patches(compile_result.draft, review.patches)
    if review.verdict == "reject":
        # 审查员整体否决: 不产出修订后的规则, 原始结果全部保留。
        rejected = tuple(n.draft_id for n in compile_result.draft.norms)
        return ReviewOutcome(
            item_id=item.id,
            verdict=review.verdict,
            findings=review.findings,
            cases=review.cases,
            patches=review.patches,
            applied_patches=tuple(applied),
            failed_patches=tuple(failed),
            revised_rules=(),
            rejected_draft_ids=rejected,
            original_rules=compile_result.rules,
            notes=review.notes,
            usage=response.usage,
        )
    revised = compile_draft(item, new_draft, compile_result.effective_snapshot, strict_registry=True)

    return ReviewOutcome(
        item_id=item.id,
        verdict=review.verdict,
        findings=review.findings,
        cases=review.cases,
        patches=review.patches,
        applied_patches=tuple(applied),
        failed_patches=tuple(failed),
        revised_rules=revised.rules,
        rejected_draft_ids=tuple(rejected),
        original_rules=compile_result.rules,
        notes=review.notes,
        usage=response.usage,
    )
