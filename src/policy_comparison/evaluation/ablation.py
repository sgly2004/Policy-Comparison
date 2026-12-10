"""M5 端到端四组消融 (Issue #6 / M5-03).

Doc/03 要求的四组消融, 在同一语料、同一任务、同一模型预算下运行:

* **A  基线**: 文本检索 + LLM 判定。没有共享概念库、没有企业事实。
  Doc/03 允许"明确标明近似的文本检索+LLM"作为基线, 本实现照此标注,
  不把它当作真实旧系统的复现。
* **B  A + 企业事实/作用域**: 在 A 的基础上把背景事实 B 与作用域纳入
  检索与判定。
* **C  共享概念库 + 依赖聚合 + LLM 判定**: 用 M3 的依赖闭包 (slice)
  取代文本检索, 用 M1 概念库做符号绑定, 最终判定仍由 LLM 给出。
* **D  C + IR solver**: 在 C 的基础上, 最终判定改由形式化求解器给出
  (SAT/UNSAT 判定 + 多维 disposition)。

四组共用同一批查询、同一份候选池与同一套指标, 因此精度可直接横向比较。

**候选池的构造纪律** (重要, 影响实验的解释力):

冻结矩阵里每条查询是一个独立场景, 各自带自己的内规集合与背景事实。
若把全部场景的内规混进一个池, 依赖闭包会因符号高度重叠而把其它场景的
规则全部拉进来, 场景结论就会被跨场景的阈值污染 —— 那是矩阵设计的产物,
不是方法本身的性质。

因此每条查询的候选池 = **该场景自身的内规 + 确定性抽取的干扰规则**:

* 干扰规则与目标、场景内规、背景事实**不共享任何符号**, 因此不可能改变
  场景结论 (求解器对无关规则不敏感);
* 加入干扰规则后, 参考结论 (只用场景内规算出的结论) 必须保持不变,
  否则该干扰规则被丢弃;
* 抽取顺序固定 (排序 + 固定种子), 因此完全可复现。

干扰项带来的真实可测量量是**求解器对无关规则的稳健性** (可安全加入多少
条无关规则才会翻转结论), 以及 LLM 判定是否会被无关规则误导。

**分母纪律**: 被拒收 / 无法判定 / 超时的查询一律计入分母, 不从分母中隐去。
"""
from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

from ..compiler.ports import LLMBackend, LLMRequest
from ..compiler.render import render_expr, render_norm
from ..indexing.consistency import check_domain_consistency
from ..indexing.index import DependencyIndex, expr_symbols
from ..indexing.slice import get_slice
from ..schemas import Disposition, Fact, Norm, RegistrySnapshot, SolverStatus
from .classify import classify
from .protocol import CompareProtocol

#: 四组消融的名字, 顺序即 Doc/03 的定义顺序
ARMS = ("A", "B", "C", "D")

ARM_DESCRIPTIONS = {
    "A": "基线: 文本检索 + LLM 判定 (无概念库、无企业事实)",
    "B": "A + 企业事实/作用域",
    "C": "共享概念库 + 依赖聚合 + LLM 判定",
    "D": "C + IR solver (最终判定由形式化求解器给出)",
}

#: LLM 判定期望输出的结构
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "disposition": {
            "type": "string",
            "enum": [d.value for d in Disposition],
        },
        "reason": {"type": "string"},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "support_rule_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["disposition", "reason"],
}

_DISPOSITION_HELP = """- covered_in_model: 内规已蕴含外规要求 (在模型中可推出)。
- model_gap: 存在满足内规但不满足外规要求的可能, 即存在缺口。
- explicit_conflict_candidate: 内规与外规就同一事项方向相反或强度冲突。
- omission_candidate: 外规要求的义务在内规中找不到承接 (沉默或无载体)。
- not_applicable: 外规在该事实范围/作用域下不适用。
- inconsistent: 相关规则集合自身矛盾。
- unknown: 证据不足, 无法判定。
- unsupported: 该片段无法按现有语义处理。"""


def rule_symbols(norm: Norm) -> set[str]:
    """一条规则用到的全部符号 (scope/condition/consequent/exceptions)。"""
    out: set[str] = set()
    for expr in (norm.scope, norm.condition, norm.consequent):
        out |= expr_symbols(expr)
    for exc in norm.exceptions:
        out |= expr_symbols(exc.condition)
        if exc.authorization is not None:
            out |= expr_symbols(exc.authorization)
    return out


@dataclass
class Corpus:
    """消融共用的语料与共享概念库。

    rules 是候选规则的全局全集 (干扰项从这里取); snapshot 是共享概念库;
    texts 给出每条规则用于文本检索的文本。矩阵场景没有原始条款文本,
    此时退回渲染后的 typed AST —— 这是"近似文本检索"的一部分, 必须在
    实验记录里写明。
    """

    rules: tuple[Norm, ...] = ()
    snapshot: RegistrySnapshot = field(default_factory=RegistrySnapshot)
    texts: dict[str, str] = field(default_factory=dict)
    scopes: dict[str, str] = field(default_factory=dict)

    def rule_by_id(self, rule_id: str) -> Optional[Norm]:
        for rule in self.rules:
            if rule.rule_id == rule_id:
                return rule
        return None

    def text_of(self, rule: Norm) -> str:
        text = self.texts.get(rule.rule_id)
        if text:
            return text
        return render_norm(rule)


@dataclass
class ArmTask:
    """一条待判定的外规目标及其候选池。"""

    id: str
    target: Norm
    #: 该场景自身的内规 (gold 认为相关的内规)
    scenario_rule_ids: tuple[str, ...] = ()
    #: 候选池 = 场景内规 + 干扰规则 (干扰规则 id 记在 distractors 里)
    pool_rule_ids: tuple[str, ...] = ()
    distractors: tuple[str, ...] = ()
    #: 该场景的背景事实 B
    facts: tuple[Fact, ...] = ()
    text: str = ""
    expected: Optional[str] = None
    gold_support_rule_ids: tuple[str, ...] = ()
    scope_hint: str = ""
    #: 该任务额外的未决语义 (来自编译阶段)
    unresolved: tuple[str, ...] = ()
    #: 只用场景内规算出的参考结论 (干扰项不得改变它)
    reference_disposition: Optional[str] = None


@dataclass
class ArmResult:
    """一组消融的完整产物。"""

    arm: str
    description: str = ""
    dispositions: dict[str, str] = field(default_factory=dict)
    solver_statuses: dict[str, str] = field(default_factory=dict)
    witnesses: dict[str, dict[str, object]] = field(default_factory=dict)
    raw_responses: dict[str, str] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)
    support_rule_ids: dict[str, tuple[str, ...]] = field(default_factory=dict)
    evidence: dict[str, tuple[str, ...]] = field(default_factory=dict)
    retrieved: dict[str, tuple[str, ...]] = field(default_factory=dict)
    rejected_ids: tuple[str, ...] = ()
    errors: dict[str, str] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_ms: float = 0.0
    slice_completeness: dict[str, str] = field(default_factory=dict)
    #: 全域一致性检查结果 (arm D)
    consistency: dict[str, dict] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "arm": self.arm,
            "description": self.description,
            "total": len(self.dispositions),
            "rejected": len(self.rejected_ids),
            "dispositions": self.dispositions,
            "solver_statuses": self.solver_statuses,
            "witnesses": self.witnesses,
            "raw_responses": self.raw_responses,
            "reasons": self.reasons,
            "support_rule_ids": {k: list(v) for k, v in self.support_rule_ids.items()},
            "evidence": {k: list(v) for k, v in self.evidence.items()},
            "retrieved": {k: list(v) for k, v in self.retrieved.items()},
            "rejected_ids": list(self.rejected_ids),
            "errors": self.errors,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "slice_completeness": self.slice_completeness,
            "consistency": self.consistency,
        }


# --------------------------------------------------------------------- 文本检索


def _bigrams(text: str) -> set[str]:
    squashed = re.sub(r"\s+", "", text)
    if len(squashed) < 2:
        return {squashed} if squashed else set()
    return {squashed[i : i + 2] for i in range(len(squashed) - 1)}


def lexical_score(query: str, doc: str) -> float:
    """字符二元组重合度 (中文没有空格, 用字符 bigram 做稳健的词面匹配)。"""
    q = _bigrams(query)
    d = _bigrams(doc)
    if not q or not d:
        return 0.0
    hit = len(q & d)
    if not hit:
        return 0.0
    return hit / ((len(q) ** 0.5) * (len(d) ** 0.5))


def lexical_retrieve(
    query: str,
    corpus: Corpus,
    candidates: Sequence[Norm],
    top_k: int = 10,
    extra_text: str = "",
) -> tuple[str, ...]:
    """文本检索 arm 用的候选召回 (分数降序, 同分按 rule_id 排序, 可复现)。"""
    scored: list[tuple[float, str]] = []
    for rule in candidates:
        score = lexical_score(query + extra_text, corpus.text_of(rule))
        scored.append((score, rule.rule_id))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return tuple(rule_id for score, rule_id in scored[:top_k] if score > 0.0)


# --------------------------------------------------------------------- 候选池


def build_distractor_pool(
    task: ArmTask,
    corpus: Corpus,
    *,
    max_distractors: int = 8,
    seed: int = 20260101,
    protocol: Optional[CompareProtocol] = None,
) -> tuple[tuple[str, ...], int]:
    """为一条任务构造干扰规则池。

    返回 (可安全加入的干扰规则 id, 被丢弃的干扰规则数)。

    规则:
      1. 干扰规则与目标、场景内规、背景事实不共享任何符号;
      2. 加入后参考结论必须不变, 否则丢弃;
      3. 顺序由排序 + 固定种子决定, 完全可复现。
    """
    protocol = protocol or CompareProtocol()
    scenario = set(task.scenario_rule_ids)
    protected: set[str] = set()
    for rule_id in scenario:
        rule = corpus.rule_by_id(rule_id)
        if rule is not None:
            protected |= rule_symbols(rule)
    protected |= rule_symbols(task.target)
    for fact in task.facts:
        protected |= expr_symbols(fact.expr)

    universe: list[Norm] = []
    for rule in corpus.rules:
        if rule.rule_id in scenario:
            continue
        if rule_symbols(rule) & protected:
            continue
        universe.append(rule)

    rng = random.Random(seed)
    order = sorted(universe, key=lambda r: r.rule_id)
    rng.shuffle(order)

    accepted: list[str] = []
    dropped = 0
    for rule in order:
        if len(accepted) >= max_distractors:
            break
        trial = list(task.scenario_rule_ids) + accepted + [rule.rule_id]
        rules = [corpus.rule_by_id(rid) for rid in trial]
        rules = [r for r in rules if r is not None]
        try:
            outcome = classify(
                protocol.compare(task.target, rules, task.facts, snapshot=corpus.snapshot)
            )
        except Exception:  # noqa: BLE001 - 不可编码的片段不作为干扰项
            dropped += 1
            continue
        if task.reference_disposition is None:
            accepted.append(rule.rule_id)
            continue
        if outcome.disposition.value == task.reference_disposition:
            accepted.append(rule.rule_id)
        else:
            dropped += 1
    return tuple(accepted), dropped


# --------------------------------------------------------------------- LLM 判定


def _concept_legend(snapshot: RegistrySnapshot) -> str:
    lines = []
    for concept in snapshot.concepts:
        if concept.replaced_by:
            continue
        lines.append("- " + concept.id + " = " + concept.canonical_name)
    return "\n".join(lines)


def _judge_prompt(
    arm: str,
    task: ArmTask,
    candidates: Sequence[tuple[str, str]],
    corpus: Corpus,
    include_facts: bool,
    include_scope: bool,
    include_concepts: bool,
) -> str:
    parts: list[str] = []
    parts.append("【外规目标 id=" + task.id + "】")
    if include_scope and task.scope_hint:
        parts.append("【外规作用域】" + task.scope_hint)
    parts.append("【外规原文】\n" + (task.text or render_norm(task.target)))
    parts.append("【候选内规】")
    if not candidates:
        parts.append("(没有候选内规)")
    for rule_id, text in candidates:
        parts.append("-- 内规 " + rule_id + " --\n" + text)
    if include_facts and task.facts:
        parts.append("【企业背景事实 B】")
        for fact in task.facts:
            parts.append("- " + fact.id + ": " + render_expr(fact.expr))
    if include_concepts:
        legend = _concept_legend(corpus.snapshot)
        if legend:
            parts.append("【共享概念库】\n" + legend)
    parts.append(
        "【判定要求】\n"
        "判断这条外规目标与候选内规之间的覆盖/冲突/遗漏关系。\n"
        + _DISPOSITION_HELP
        + "\n要求:\n"
        "1. 只输出一个 JSON 对象, 不要输出解释文字。\n"
        "2. reason 用中文说明依据, 必须引用你实际看到的原文措辞。\n"
        "3. evidence 列出你据以判定的原文片段 (逐字)。\n"
        "4. support_rule_ids 列出支撑你结论的内规 rule id; 判定为 "
        "covered_in_model 时必须列出, 判定为 omission_candidate 时应为空。\n"
        "5. 证据不足时给 unknown, 不要硬猜。"
    )
    parts.append("【输出 Schema】\n" + json.dumps(JUDGE_SCHEMA, ensure_ascii=False))
    return "\n".join(parts)


_JUDGE_SYSTEM = (
    "你是外规内化审查员, 判断一条外规目标与候选内规之间的覆盖关系。"
    "你只依据给出的原文下结论, 证据不足时必须给 unknown。"
)


def _parse_judge(text: str) -> dict:
    from ..compiler.draft import extract_json_object

    payload = extract_json_object(text)
    disposition = str(payload.get("disposition", ""))
    if disposition not in {d.value for d in Disposition}:
        raise ValueError("非法 disposition: " + repr(disposition))
    return payload


# --------------------------------------------------------------------- 各 arm


def _pool_rules(task: ArmTask, corpus: Corpus) -> list[Norm]:
    wanted = set(task.pool_rule_ids or task.scenario_rule_ids)
    return [r for r in corpus.rules if r.rule_id in wanted]


def run_llm_arm(
    arm: str,
    tasks: Sequence[ArmTask],
    corpus: Corpus,
    backend: LLMBackend,
    *,
    use_facts: bool,
    use_scope: bool,
    use_concepts: bool,
    use_dependency_closure: bool,
    top_k: int = 10,
    max_tokens: int = 2048,
) -> ArmResult:
    """运行 A / B / C 三个需要 LLM 判定的 arm。

    use_dependency_closure=True 时用 M3 的依赖闭包取候选 (arm C),
    否则用文本检索 (arm A / B)。
    """
    result = ArmResult(arm=arm, description=ARM_DESCRIPTIONS[arm])

    for task in tasks:
        started = time.perf_counter()
        extra = task.scope_hint if (use_scope and task.scope_hint) else ""
        try:
            pool = _pool_rules(task, corpus)
            candidates: list[tuple[str, str]] = []
            if use_dependency_closure:
                index = DependencyIndex.build(
                    corpus.snapshot, pool, task.facts
                )
                slice_result = get_slice(task.target, index)
                result.slice_completeness[task.id] = slice_result.completeness
                candidate_ids = slice_result.rule_ids
            else:
                candidate_ids = lexical_retrieve(
                    task.text or render_norm(task.target),
                    corpus,
                    pool,
                    top_k=top_k,
                    extra_text=extra,
                )
            result.retrieved[task.id] = tuple(candidate_ids)
            for rule_id in candidate_ids:
                rule = corpus.rule_by_id(rule_id)
                if rule is None:
                    continue
                candidates.append((rule_id, corpus.text_of(rule)))

            user = _judge_prompt(
                arm,
                task,
                candidates,
                corpus,
                include_facts=use_facts,
                include_scope=use_scope,
                include_concepts=use_concepts,
            )
            request = LLMRequest(
                system=_JUDGE_SYSTEM,
                user=user,
                json_schema=JUDGE_SCHEMA,
                temperature=0.0,
                max_tokens=max_tokens,
                tag="m5-" + arm,
            )
            response = backend.chat(request)
            result.raw_responses[task.id] = response.text
            if response.usage is not None:
                result.prompt_tokens += getattr(response.usage, "prompt_tokens", 0)
                result.completion_tokens += getattr(response.usage, "completion_tokens", 0)
            payload = _parse_judge(response.text)
            result.dispositions[task.id] = payload["disposition"]
            result.reasons[task.id] = str(payload.get("reason", ""))
            result.evidence[task.id] = tuple(
                str(x) for x in (payload.get("evidence") or [])
            )
            result.support_rule_ids[task.id] = tuple(
                str(x) for x in (payload.get("support_rule_ids") or [])
            )
        except Exception as exc:  # noqa: BLE001 - 失败必须显式记录并计入分母
            result.errors[task.id] = type(exc).__name__ + ": " + str(exc)
            result.dispositions[task.id] = Disposition.UNKNOWN.value
            result.reasons[task.id] = "判定失败: " + str(exc)
            result.rejected_ids = result.rejected_ids + (task.id,)
        result.elapsed_ms += (time.perf_counter() - started) * 1000.0
    return result


def run_solver_arm(
    tasks: Sequence[ArmTask],
    corpus: Corpus,
    *,
    timeout_ms: int = 5000,
    use_dependency_closure: bool = True,
) -> ArmResult:
    """运行 D 组: 最终判定由形式化求解器给出。

    候选集合用 M3 依赖闭包 (arm D = C + solver), 判定用 Doc/02 的五步协议
    与多维 disposition 分类。
    """
    result = ArmResult(arm="D", description=ARM_DESCRIPTIONS["D"])
    protocol = CompareProtocol(timeout_ms=timeout_ms)

    for task in tasks:
        started = time.perf_counter()
        try:
            pool = _pool_rules(task, corpus)
            # 切片完备性在两种模式下都计算: full 模式用全部候选规则求解,
            # 但"切片是否完备"是同一条依赖闭包的性质, 两边必须同口径, 否则
            # full/slice 对拍会把完备性差异误读成语义差异。
            index = DependencyIndex.build(corpus.snapshot, pool, task.facts)
            slice_result = get_slice(task.target, index)
            result.slice_completeness[task.id] = slice_result.completeness
            if use_dependency_closure:
                rule_ids = slice_result.rule_ids
            else:
                rule_ids = tuple(r.rule_id for r in pool)
            result.retrieved[task.id] = rule_ids
            wanted = set(rule_ids)
            rules = [r for r in pool if r.rule_id in wanted]
            # D 臂必须使用 #4 编译的同一背景理论 B (Issue #6): 注册表里
            # validated 的关系必须真正进入求解, 否则 E=A/I=B/A≡B 会被误判成缺口。
            protocol_result = protocol.compare(
                task.target, rules, task.facts, snapshot=corpus.snapshot
            )
            # 未决语义必须传播: 目标规则自身带 unresolved (例如"原则上适用,
            # 例外边界未定义") 时, 结论只能是 unknown, 不能报成 covered。
            # 背景编译的未决项与切片不完备同样不得被认证为覆盖 (Issue #4)。
            merged_unresolved = (
                tuple(str(u.reason) for u in task.target.unresolved)
                + tuple(task.unresolved)
                + tuple(protocol_result.background_unresolved)
            )
            if slice_result.completeness != "complete":
                merged_unresolved = merged_unresolved + (
                    "切片完备性为 " + slice_result.completeness
                    + ": " + "; ".join(slice_result.completeness_reasons),
                )
            outcome = classify(protocol_result, unresolved=merged_unresolved)

            # 全域一致性: Doc/03 明确指出"无符号重叠的独立矛盾也会令全库
            # 无解, 故全域/分区 consistency 独立检查"。因此切片判定的同时
            # 必须独立检查候选池自身是否矛盾; 若矛盾, 结论是 inconsistent,
            # 而不是把它当作缺口。
            consistency = check_domain_consistency(
                pool,
                DependencyIndex.build(corpus.snapshot, pool, task.facts),
                task.facts,
                target_id=task.target.rule_id,
                timeout_ms=timeout_ms,
            )
            result.consistency[task.id] = consistency.to_dict()
            if not consistency.satisfiable and consistency.status == "unsat":
                outcome.disposition = Disposition.INCONSISTENT
                outcome.solver_status = SolverStatus.UNSAT
                outcome.witness = {}
                outcome.reason = (
                    "内规集合自身矛盾: " + consistency.reason
                )
            result.dispositions[task.id] = outcome.disposition.value
            result.solver_statuses[task.id] = outcome.solver_status.value
            if outcome.witness:
                result.witnesses[task.id] = outcome.witness
            result.reasons[task.id] = outcome.reason
            result.support_rule_ids[task.id] = tuple(r.rule_id for r in rules)
            result.evidence[task.id] = tuple(
                ev.item_id or "" for ev in task.target.evidence
            )
        except Exception as exc:  # noqa: BLE001
            result.errors[task.id] = type(exc).__name__ + ": " + str(exc)
            result.dispositions[task.id] = Disposition.UNKNOWN.value
            result.reasons[task.id] = "求解失败: " + str(exc)
            result.rejected_ids = result.rejected_ids + (task.id,)
        result.elapsed_ms += (time.perf_counter() - started) * 1000.0
    return result


# --------------------------------------------------------------------- 指标


def retrieval_metrics(arm: ArmResult, tasks: Sequence[ArmTask]) -> dict:
    """检索层指标: 候选 recall 与 precision。

    recall 的分母只算有人工 gold 支撑规则的任务 (gold 为空的那些不参与),
    precision 的分母是全部召回条数。
    """
    recall_num = recall_den = 0
    retrieved_total = 0
    relevant_total = 0
    for task in tasks:
        gold = set(task.gold_support_rule_ids)
        got = set(arm.retrieved.get(task.id, ()))
        retrieved_total += len(got)
        relevant_total += len(gold & got)
        if gold:
            recall_num += len(gold & got)
            recall_den += len(gold)
    return {
        "arm": arm.arm,
        "recall": round(recall_num / recall_den, 4) if recall_den else None,
        "recall_num": recall_num,
        "recall_den": recall_den,
        "precision": round(relevant_total / retrieved_total, 4)
        if retrieved_total
        else None,
        "relevant_retrieved": relevant_total,
        "retrieved_total": retrieved_total,
    }


def arm_report(arm: ArmResult, expected: dict[str, str]) -> dict:
    """按 arm 计算分类指标。

    分母是 expected 的条数 (全部进入判定的查询)。被拒收的查询计入分母,
    视为未命中, 不从分母中隐去。
    """
    confusion: dict[str, dict[str, int]] = {}
    matched = 0
    tp = fp = fn = 0
    positive = (
        Disposition.MODEL_GAP.value,
        Disposition.EXPLICIT_CONFLICT_CANDIDATE.value,
        Disposition.OMISSION_CANDIDATE.value,
    )
    pos_tp = pos_fp = pos_fn = pos_tn = 0
    unknown = 0

    for qid, want in expected.items():
        got = arm.dispositions.get(qid)
        label = got or "not_produced"
        confusion.setdefault(want, {})
        confusion[want][label] = confusion[want].get(label, 0) + 1
        if got == want:
            matched += 1
            tp += 1
        elif got is None:
            fn += 1
        else:
            fp += 1
        if want in positive and got == want:
            pos_tp += 1
        elif want in positive and got != want:
            pos_fn += 1
        elif got in positive:
            pos_fp += 1
        else:
            pos_tn += 1
        if got == Disposition.UNKNOWN.value:
            unknown += 1

    total = len(expected)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    pp = pos_tp / (pos_tp + pos_fp) if (pos_tp + pos_fp) else 0.0
    pr = pos_tp / (pos_tp + pos_fn) if (pos_tp + pos_fn) else 0.0
    pf1 = 2 * pp * pr / (pp + pr) if (pp + pr) else 0.0
    return {
        "arm": arm.arm,
        "description": arm.description,
        "total": total,
        "matched": matched,
        "accuracy": round(matched / total, 4) if total else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "problem_precision": round(pp, 4),
        "problem_recall": round(pr, 4),
        "problem_f1": round(pf1, 4),
        "problem_tp": pos_tp,
        "problem_fp": pos_fp,
        "problem_fn": pos_fn,
        "problem_tn": pos_tn,
        "unknown": unknown,
        "unknown_rate": round(unknown / total, 4) if total else 0.0,
        "automatic_coverage": round((total - unknown) / total, 4) if total else 0.0,
        "rejected": len(arm.rejected_ids),
        "confusion": confusion,
        "prompt_tokens": arm.prompt_tokens,
        "completion_tokens": arm.completion_tokens,
        "total_tokens": arm.prompt_tokens + arm.completion_tokens,
        "elapsed_ms": round(arm.elapsed_ms, 2),
    }


def compare_arms(arms: Sequence[ArmResult]) -> dict:
    """逐对比较两组消融在同一批查询上的结论差异, 用于逐例归因。"""
    out: dict[str, dict] = {}
    for i in range(len(arms)):
        for j in range(i + 1, len(arms)):
            left, right = arms[i], arms[j]
            shared = sorted(set(left.dispositions) & set(right.dispositions))
            diffs = [
                {
                    "query_id": qid,
                    "left": left.dispositions[qid],
                    "right": right.dispositions[qid],
                    "left_reason": left.reasons.get(qid, ""),
                    "right_reason": right.reasons.get(qid, ""),
                }
                for qid in shared
                if left.dispositions[qid] != right.dispositions[qid]
            ]
            out[left.arm + "_vs_" + right.arm] = {
                "shared_queries": len(shared),
                "differing_queries": len(diffs),
                "agreement_rate": round(
                    (len(shared) - len(diffs)) / len(shared), 4
                )
                if shared
                else 0.0,
                "differences": diffs,
            }
    return out


def upstream_error_localization(
    arms: Sequence[ArmResult],
    expected: dict[str, str],
) -> dict:
    """上游误差定位 (Doc/03)。

    把两组之间的分歧归到"只有一边命中"与"两边都错", 用于判断误差来自
    检索、编译还是求解。
    """
    out: dict[str, dict] = {}
    for i in range(len(arms)):
        for j in range(i + 1, len(arms)):
            left, right = arms[i], arms[j]
            shared = sorted(set(left.dispositions) & set(right.dispositions))
            left_only: list[str] = []
            right_only: list[str] = []
            both_wrong: list[str] = []
            for qid in shared:
                want = expected.get(qid)
                l = left.dispositions[qid]
                r = right.dispositions[qid]
                if l == want and r != want:
                    left_only.append(qid)
                elif r == want and l != want:
                    right_only.append(qid)
                elif l != want and r != want:
                    both_wrong.append(qid)
            out[left.arm + "_vs_" + right.arm] = {
                "shared_queries": len(shared),
                "left_only_correct": len(left_only),
                "right_only_correct": len(right_only),
                "both_wrong": len(both_wrong),
                "left_only_correct_ids": left_only,
                "right_only_correct_ids": right_only,
                "both_wrong_ids": both_wrong,
            }
    return out
