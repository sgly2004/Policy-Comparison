"""M2 编译流水线 (Issue #3).

    compiler(item, registry_snapshot, contexts) -> rules / bindings / unresolved / proposals

两种编译模式：

* free        -- 自由抽取：不提供候选概念，模型自定概念名；自造概念记为
                proposal 并使相关规则带 unresolved (不允许直接臆造 id)。
* registry    -- 受约束：先检索候选概念，模型只能绑定候选 id；缺失概念
                作为新提议提出，不得直接使用。

两条模式都经过同一套确定性 AST 编译、来源锚定与类型/来源校验。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

from ..schemas import Item, RegistrySnapshot
from .compile import COMPILER_VERSION, CompileResult, compile_draft
from .draft import CompileDraft, draft_json_schema, extract_json_object
from .ports import LLMBackend, LLMRequest
from .prompts import (
    COMPILER_PROMPT_VERSION,
    COMPILER_PROMPT_VERSION_V2,
    build_compiler_prompt,
    build_compiler_prompt_v2,
)

MODE_FREE = "free"
MODE_REGISTRY = "registry"


@dataclass
class PipelineResult:
    """一次条款编译的完整产物 (原始 / 审阅 / 修订链的起点)。"""

    item_id: str
    mode: str
    compile_result: Optional[CompileResult] = None
    raw_output: str = ""
    errors: tuple[str, ...] = ()
    prompt_version: str = COMPILER_PROMPT_VERSION
    compiler_version: str = COMPILER_VERSION
    usage: object = None
    latency_ms: float = 0.0
    candidates: tuple[str, ...] = ()
    #: 逐概念检索的原始结果 (Mention-Level Retrieval), 供审计
    retrieval: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        payload = {
            "item_id": self.item_id,
            "mode": self.mode,
            "prompt_version": self.prompt_version,
            "compiler_version": self.compiler_version,
            "candidates": list(self.candidates),
            "retrieval": self.retrieval,
            "errors": list(self.errors),
            "latency_ms": round(self.latency_ms, 2),
        }
        if self.usage is not None:
            payload["usage"] = {
                "prompt_tokens": getattr(self.usage, "prompt_tokens", 0),
                "completion_tokens": getattr(self.usage, "completion_tokens", 0),
                "total_tokens": getattr(self.usage, "total_tokens", 0),
            }
        if self.compile_result is not None:
            payload.update(self.compile_result.to_dict())
        return payload


def compile_item(
    item: Item,
    registry_snapshot: RegistrySnapshot,
    contexts: Optional[Sequence[str]] = None,
    backend: Optional[LLMBackend] = None,
    mode: str = MODE_REGISTRY,
    max_tokens: int = 4096,
    draft: Optional[CompileDraft] = None,
    candidate_limit: int = 12,
    prompt_version: str = COMPILER_PROMPT_VERSION_V2,
    candidates_override: Optional[Sequence[object]] = None,
    hints: Optional[Sequence[str]] = None,
    semantic_encoder: Optional[object] = None,
) -> PipelineResult:
    """把一条 Item 编译成 typed Norm。

    draft 参数允许直接注入草稿 (单元测试与"模型不可用时"的确定性路径)。

    受约束模式的候选概念由**逐概念检索**给出 (Mention-Level Retrieval):
    每个提及单独召回候选概念, 做消歧与绑定判定, 再合并成候选词表; 提示词
    同时给出逐概念的绑定结论。
    """
    if mode not in (MODE_FREE, MODE_REGISTRY):
        raise ValueError(f"unknown compile mode {mode!r}")

    candidates = ()
    bindings: tuple[str, ...] = ()
    retrieval_payload: dict = {}
    if candidates_override is not None:
        # 消融实验 (E3/E4/E5) 直接指定候选表: 候选来源被显式固定, 便于
        # 把"候选召回"与"绑定/编译"分开测量。
        candidates = tuple(candidates_override)
    elif mode == MODE_REGISTRY:
        from ..ontology.retrieval import retrieve_for_clause

        retrieval = retrieve_for_clause(
            registry_snapshot,
            item,
            limit=candidate_limit,
            semantic_encoder=semantic_encoder,
        )
        candidates = retrieval.candidates
        bindings = tuple(retrieval.binding_lines())
        retrieval_payload = retrieval.to_dict()

    if draft is None:
        if backend is None:
            raise ValueError("compile_item needs either a draft or a backend")
        if prompt_version == COMPILER_PROMPT_VERSION:
            system, user = build_compiler_prompt(
                item,
                contexts=contexts,
                candidates=candidates,
                schema=draft_json_schema(),
            )
        else:
            system, user = build_compiler_prompt_v2(
                item,
                contexts=contexts,
                candidates=candidates,
                bindings=bindings,
                hints=hints,
                schema=draft_json_schema(),
            )
        request = LLMRequest(
            system=system,
            user=user,
            json_schema=draft_json_schema(),
            temperature=0.0,
            max_tokens=max_tokens,
            tag="compile",
        )
        try:
            response = backend.chat(request)
        except Exception as exc:  # noqa: BLE001 - 失败必须显式记录
            return PipelineResult(
                item_id=item.id,
                mode=mode,
                prompt_version=prompt_version,
                errors=(f"模型调用失败: {exc}",),
                candidates=tuple(c.id for c in candidates),
                retrieval=retrieval_payload,
            )
        try:
            payload = extract_json_object(response.text)
            parsed = CompileDraft.model_validate(payload)
        except Exception as exc:  # noqa: BLE001
            return PipelineResult(
                item_id=item.id,
                mode=mode,
                prompt_version=prompt_version,
                raw_output=response.text,
                errors=(f"草稿解析失败: {exc}",),
                usage=response.usage,
                latency_ms=response.latency_ms,
                candidates=tuple(c.id for c in candidates),
                retrieval=retrieval_payload,
            )
        result = compile_draft(
            item,
            parsed,
            registry_snapshot,
            strict_registry=(mode == MODE_REGISTRY),
        )
        return PipelineResult(
            item_id=item.id,
            mode=mode,
            prompt_version=prompt_version,
            compile_result=result,
            raw_output=response.text,
            usage=response.usage,
            latency_ms=response.latency_ms,
            candidates=tuple(c.id for c in candidates),
            retrieval=retrieval_payload,
        )

    result = compile_draft(
        item,
        draft,
        registry_snapshot,
        strict_registry=(mode == MODE_REGISTRY),
    )
    return PipelineResult(
        item_id=item.id,
        mode=mode,
        prompt_version=prompt_version,
        compile_result=result,
        candidates=tuple(c.id for c in candidates),
        retrieval=retrieval_payload,
    )
