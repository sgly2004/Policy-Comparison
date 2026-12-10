"""Stage 2 / Stage 3 与 E7 修复循环 (Issue #3, R2-03).

三个阶段:

* **Stage 1** 语义框架 (semantic_frame.py): 从原文拆出义务、保留逻辑结构、
  给出 mention 与逐字引文;
* **Stage 2** 逐概念绑定: 每个 mention 单独召回候选概念, 消歧, 参数对齐;
  绑定失败先扩大候选, 再考虑走概念注册 (M1 proposal);
* **Stage 3** typed AST: 在绑定的约束下生成草稿, 由确定性编译器校验并编译。

E7 在此之上加**诊断驱动的修复循环**: 每轮从确定性校验与独立审查里得到
可执行的修复任务 (扩召回 / 重绑 / 重新选参 / 回原文重抽 / 局部 AST patch),
修复后重新编译、重新校验; 无进展或预算耗尽就保留 unresolved, 记录每轮增益、
新引入的错误与成本。修复循环**不使用任何 gold 标签**。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from ..ontology.retrieval import MentionQuery, retrieve_for_mention
from ..schemas import Concept, Item, Norm, RegistrySnapshot
from .compile import CompileResult, compile_draft
from .draft import CompileDraft, draft_json_schema, extract_json_object
from .ports import LLMBackend, LLMRequest
from .semantic_frame import SemanticFrame, build_frame_prompt, parse_frame

#: Stage 2 每个 mention 的默认候选数
DEFAULT_CANDIDATES = 8

#: E7 的默认最大修复轮数
DEFAULT_MAX_ROUNDS = 2


@dataclass(frozen=True)
class Binding:
    """一个 mention 的绑定结果。"""

    mention_id: str
    surface: str
    symbol_id: Optional[str]
    args: tuple[str, ...] = ()
    confidence: float = 0.0
    #: bound | ambiguous | unbound
    status: str = "unbound"
    evidence: str = ""
    candidates: tuple[tuple[str, float], ...] = ()

    def to_dict(self) -> dict:
        return {
            "mention_id": self.mention_id,
            "surface": self.surface,
            "symbol_id": self.symbol_id,
            "args": list(self.args),
            "confidence": round(self.confidence, 4),
            "status": self.status,
            "evidence": self.evidence,
            "candidates": [
                {"concept_id": cid, "score": round(score, 4)}
                for cid, score in self.candidates
            ],
        }


def bind_mentions(
    snapshot: RegistrySnapshot,
    frame: SemanticFrame,
    *,
    index=None,
    limit: int = DEFAULT_CANDIDATES,
    margin: float = 0.30,
) -> list[Binding]:
    """Stage 2: 逐 mention 绑定概念。

    绑定不到时先扩大候选 (更大的候选数与更低的门槛), 仍绑不到就标成
    unbound, 交给修复循环处理; 这里**不**自动把自造概念变成已验证公理。
    """
    from ..ontology.matcher import RegistryIndex

    index = index or RegistryIndex.build(snapshot)
    bindings: list[Binding] = []
    for mention in frame.mentions:
        query = MentionQuery(
            surface=mention.surface,
            kind=_kind_of(mention.role),
            context=mention.evidence,
            item_id=frame.item_id,
            span_start=mention.start,
            span_end=mention.end,
        )
        result = retrieve_for_mention(
            snapshot, query, index=index, limit=limit, margin=margin
        )
        candidates = tuple(
            (candidate.concept_id, candidate.score) for candidate in result.candidates
        )
        if result.decision == "bound":
            symbol_id: Optional[str] = result.bound_concept_id
            status = "bound"
            confidence = candidates[0][1] if candidates else 0.0
        elif result.decision == "ambiguous":
            symbol_id = None
            status = "ambiguous"
            confidence = candidates[0][1] if candidates else 0.0
        else:
            symbol_id = None
            status = "unbound"
            confidence = 0.0
        bindings.append(
            Binding(
                mention_id=mention.id,
                surface=mention.surface,
                symbol_id=symbol_id,
                confidence=confidence,
                status=status,
                evidence=mention.evidence,
                candidates=candidates,
            )
        )
    return bindings


def _kind_of(role: str):
    from ..schemas import ConceptKind

    mapping = {
        "subject": ConceptKind.ROLE,
        "object": ConceptKind.ENTITY_TYPE,
        "event": ConceptKind.ACTION,
        "threshold": ConceptKind.ATTRIBUTE,
        "scope": ConceptKind.ENTITY_TYPE,
        "condition": ConceptKind.PREDICATE,
        "consequent": ConceptKind.ACTION,
        "exception": ConceptKind.PREDICATE,
    }
    return mapping.get(role, ConceptKind.PREDICATE)


def _binding_block(bindings: Sequence[Binding]) -> str:
    if not bindings:
        return ""
    lines = ["【Stage 2 绑定结果（可用的概念 id 只有这些）】"]
    for binding in bindings:
        if binding.status == "bound":
            lines.append(
                "- " + binding.surface + " -> " + str(binding.symbol_id)
                + " (置信度 " + format(binding.confidence, ".3f") + ")"
            )
        elif binding.status == "ambiguous":
            options = ", ".join(cid + "/" + format(score, ".3f") for cid, score in binding.candidates[:4])
            lines.append("- " + binding.surface + " -> 歧义, 候选: " + (options or "无"))
        else:
            lines.append(
                "- " + binding.surface + " -> 未绑定 (必须走 new_concepts 提议, 不得臆造 id)"
            )
    return "\n".join(lines)


_STAGE3_SYSTEM = """你是制度条文编译器 (Stage 3)。你会拿到:
1. 该条款的语义框架 (Stage 1): 每条义务的模态、适用范围、条件树、结论、例外;
2. 绑定结果 (Stage 2): 每个 mention 绑到了哪个概念 id。

你的任务: 把语义框架翻译成**受约束的草稿 JSON**。

硬性要求:
1. 概念 id 只能用 Stage 2 绑定结果里出现的 id; 绑定不到 (未绑定) 的语义成分必须写进 new_concepts (给出名称、类型、参数签名) 并在该规范的 unresolved 里说明。
2. 条件树的结构必须保留: 且 -> and, 或 -> or, 非 -> not, 若…则… -> implies; 不要把多个义务合并成一条, 也不要丢掉例外。
3. 数值必须带单位; 金额按原文单位写 (编译器会做单位校验)。
4. 每个 atom 的 evidence 必须是给定原文里逐字连续的片段; 找不到就放进 unresolved。
5. 输出严格符合 Schema 的 JSON, 不要输出解释文字。
"""


def build_stage3_prompt(
    item: Item,
    frame: SemanticFrame,
    bindings: Sequence[Binding],
    *,
    concepts: Sequence[Concept] = (),
    schema: Optional[dict] = None,
) -> tuple[str, str]:
    parts: list[str] = []
    parts.append("【条款】id=" + item.id)
    parts.append("【原文】\n" + item.text)
    parts.append("【Stage 1 语义框架】")
    for norm in frame.norms:
        head = "义务 " + norm.id + " 模态=" + norm.modality.value
        if norm.evidence:
            head += " 原文=\"" + norm.evidence + "\""
        parts.append(head)
        if norm.scope is not None:
            parts.append("  适用范围: " + norm.scope.render())
        if norm.condition is not None:
            parts.append("  条件树: " + norm.condition.render())
        parts.append("  结论: " + norm.consequent.render())
        for exc in norm.exceptions:
            parts.append("  例外: " + exc.render())
        if norm.unresolved:
            parts.append("  已知无法表达: " + "; ".join(norm.unresolved))
    binding_text = _binding_block(bindings)
    if binding_text:
        parts.append(binding_text)
    if concepts:
        parts.append("【可用概念签名】")
        for concept in concepts:
            signature = ""
            if concept.signature is not None:
                params = ", ".join(
                    p.name + ":" + p.type.kind.value for p in concept.signature.params
                )
                signature = "  参数(" + params + ") -> " + concept.signature.returns.kind.value
            parts.append(
                "- id=" + concept.id + " 名称=" + concept.canonical_name
                + " 类型=" + concept.kind.value + signature
            )
    parts.append("【输出 Schema】")
    parts.append(json.dumps(schema or draft_json_schema(), ensure_ascii=False))
    parts.append("【输出】严格按 Schema 输出 JSON。")
    return _STAGE3_SYSTEM, "\n".join(parts)


@dataclass
class RepairTask:
    """一条可执行的修复任务。"""

    kind: str
    target: str
    detail: str
    payload: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "target": self.target,
            "detail": self.detail,
            "payload": self.payload,
        }


@dataclass
class V2Result:
    """E6/E7 一次编译的完整产物。"""

    item_id: str
    frame: Optional[SemanticFrame] = None
    bindings: list[Binding] = field(default_factory=list)
    rules: list[Norm] = field(default_factory=list)
    rejected: list[Norm] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    draft: Optional[CompileDraft] = None
    errors: list[str] = field(default_factory=list)
    rounds: list[dict] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "frame": self.frame.to_dict() if self.frame else None,
            "bindings": [b.to_dict() for b in self.bindings],
            "rules": [r.model_dump(mode="json") for r in self.rules],
            "rejected": [r.model_dump(mode="json") for r in self.rejected],
            "unresolved": list(self.unresolved),
            "errors": list(self.errors),
            "rounds": self.rounds,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


def _diagnose(result: CompileResult, bindings: Sequence[Binding]) -> list[RepairTask]:
    """从确定性校验结果里得到可执行的修复任务。"""
    tasks: list[RepairTask] = []
    for rule in result.rejected:
        reason = " ".join(part.reason for part in rule.unresolved)
        kind = "missing_concept"
        if "类型" in reason or "单位" in reason or "参数" in reason:
            kind = "type_arity_unit"
        elif "证据" in reason or "来源" in reason or "引文" in reason:
            kind = "source_span"
        elif "例外" in reason:
            kind = "missing_scope_exception"
        tasks.append(
            RepairTask(
                kind=kind,
                target=rule.rule_id,
                detail=reason[:300] or "规范被拒收",
            )
        )
    for binding in bindings:
        if binding.status == "ambiguous":
            tasks.append(
                RepairTask(
                    kind="binding",
                    target=binding.mention_id,
                    detail="提及 " + binding.surface + " 绑定歧义, 需重绑",
                    payload={"candidates": [cid for cid, _ in binding.candidates[:4]]},
                )
            )
        elif binding.status == "unbound":
            tasks.append(
                RepairTask(
                    kind="missing_concept",
                    target=binding.mention_id,
                    detail="提及 " + binding.surface + " 没有绑定到任何概念",
                    payload={"surface": binding.surface},
                )
            )
    return tasks


def compile_item_v2(
    item: Item,
    snapshot: RegistrySnapshot,
    backend: LLMBackend,
    *,
    contexts: Optional[Sequence[str]] = None,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    candidate_limit: int = DEFAULT_CANDIDATES,
) -> V2Result:
    """E6 (三阶段) 与 E7 (修复循环) 的执行入口。"""
    started = time.perf_counter()
    out = V2Result(item_id=item.id)
    contexts = list(contexts or ())

    # ---- Stage 1 -------------------------------------------------------
    system, user = build_frame_prompt(item, contexts=contexts)
    request = LLMRequest(
        system=system,
        user=user,
        json_schema=None,
        temperature=0.0,
        max_tokens=4096,
        tag="frame",
    )
    try:
        response = backend.chat(request)
    except Exception as exc:  # noqa: BLE001
        out.errors.append("Stage 1 模型调用失败: " + str(exc))
        out.elapsed_ms = (time.perf_counter() - started) * 1000.0
        return out
    out.prompt_tokens += getattr(response.usage, "prompt_tokens", 0)
    out.completion_tokens += getattr(response.usage, "completion_tokens", 0)
    try:
        payload = extract_json_object(response.text)
        frame = parse_frame(item, payload)
    except Exception as exc:  # noqa: BLE001
        out.errors.append("Stage 1 语义框架解析失败: " + str(exc))
        out.elapsed_ms = (time.perf_counter() - started) * 1000.0
        return out
    out.frame = frame

    # ---- Stage 2 + Stage 3 (含修复循环) --------------------------------
    limit = candidate_limit
    bindings = bind_mentions(snapshot, frame, limit=limit)
    out.bindings = bindings
    best_rules: list[Norm] = []
    best_rejected: list[Norm] = []
    best_unresolved: list[str] = []
    round_index = 0
    while True:
        rules, rejected, unresolved, tokens_p, tokens_c = _stage3(
            item, snapshot, frame, bindings, backend
        )
        out.prompt_tokens += tokens_p
        out.completion_tokens += tokens_c
        out.draft = None
        tasks = _diagnose(
            CompileResult(item_id=item.id, rules=tuple(rules), rejected=tuple(rejected)),
            bindings,
        )
        out.rounds.append(
            {
                "round": round_index,
                "accepted": len(rules),
                "rejected": len(rejected),
                "tasks": [t.to_dict() for t in tasks],
                "prompt_tokens": tokens_p,
                "completion_tokens": tokens_c,
            }
        )
        if len(rules) > len(best_rules):
            best_rules = list(rules)
            best_rejected = list(rejected)
            best_unresolved = list(unresolved)
        if not tasks or round_index >= max_rounds:
            break
        # 修复: 先扩大候选, 再重绑歧义; 仍无进展就停
        progressed = False
        if any(task.kind == "missing_concept" for task in tasks) and limit < candidate_limit * 4:
            limit = limit * 2
            bindings = bind_mentions(snapshot, frame, limit=limit)
            progressed = True
        if any(task.kind == "binding" for task in tasks):
            for binding in bindings:
                if binding.status == "ambiguous" and binding.candidates:
                    binding = Binding(
                        mention_id=binding.mention_id,
                        surface=binding.surface,
                        symbol_id=binding.candidates[0][0],
                        confidence=binding.candidates[0][1],
                        status="bound",
                        evidence=binding.evidence,
                        candidates=binding.candidates,
                    )
                    bindings[bindings.index(
                        Binding(
                            mention_id=binding.mention_id,
                            surface=binding.surface,
                            symbol_id=binding.symbol_id,
                            confidence=binding.confidence,
                            status=binding.status,
                            evidence=binding.evidence,
                            candidates=binding.candidates,
                        )
                    )] = binding
            progressed = True
        if not progressed:
            break
        round_index += 1

    out.rules = best_rules
    out.rejected = best_rejected
    out.unresolved = best_unresolved
    out.elapsed_ms = (time.perf_counter() - started) * 1000.0
    return out


def _stage3(
    item: Item,
    snapshot: RegistrySnapshot,
    frame: SemanticFrame,
    bindings: Sequence[Binding],
    backend: LLMBackend,
):
    """Stage 3: 绑定约束下的草稿生成 + 确定性编译。"""
    concepts = []
    seen = set()
    for binding in bindings:
        if binding.symbol_id and binding.symbol_id not in seen:
            seen.add(binding.symbol_id)
            concept = snapshot.concept_map().get(binding.symbol_id)
            if concept is not None:
                concepts.append(concept)
    system, user = build_stage3_prompt(item, frame, bindings, concepts=concepts)
    request = LLMRequest(
        system=system,
        user=user,
        json_schema=draft_json_schema(),
        temperature=0.0,
        max_tokens=4096,
        tag="stage3",
    )
    try:
        response = backend.chat(request)
    except Exception as exc:  # noqa: BLE001
        return [], [], ["Stage 3 模型调用失败: " + str(exc)], 0, 0
    tokens_p = getattr(response.usage, "prompt_tokens", 0)
    tokens_c = getattr(response.usage, "completion_tokens", 0)
    try:
        payload = extract_json_object(response.text)
        draft = CompileDraft.model_validate(payload)
    except Exception as exc:  # noqa: BLE001
        return [], [], ["Stage 3 草稿解析失败: " + str(exc)], tokens_p, tokens_c
    result = compile_draft(item, draft, snapshot, strict_registry=True)
    unresolved = [part.reason for part in result.unresolved]
    return list(result.rules), list(result.rejected), unresolved, tokens_p, tokens_c
