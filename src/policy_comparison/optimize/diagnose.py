"""V2 M4: the semantic diagnosis of a counterexample.

The diagnosis asks the model one question: does the concrete situation of
the counterexample fit the real definition and the real business
condition, which of the two semantic readings is right, and what is
missing from the knowledge base.

The rules of the diagnosis:

* the model sees the original text, the two candidates, the mathematical
  counterexample with the concrete facts, the current knowledge base and
  the retrieved evidence -- never a historical label;
* a real difference between the two systems is a finding, not a defect.
  It is not revised away;
* "it does not look right" is not a reason to add an axiom.  A proposal
  without independent evidence is refused;
* when both readings are plausible the issue stays unresolved.  An
  unresolved issue is a legitimate end state.

The reference is CEGAR (Clarke et al., CAV 2000): the counterexample
guides the revision and the result is checked again.  The difference is
that the evidence here is natural language, so the method cannot claim
mathematical completeness; the report says so.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from ..core.records import DiagnosticIssue, KnowledgeSnapshot
from ..core.rewrite import render_term, rule_symbol_refs
from ..io.clients import LLMClient
from .patches import (
    ALLOWED_EXPRESSION_OPS,
    ALLOWED_EXPRESSION_TYPE_KINDS,
    ALLOWED_OPERATIONS,
    ALLOWED_RELATION_KINDS,
    operation_schema_text,
)

DIAGNOSE_PROMPT_VERSION = "pc-diagnose/2.5"

DIAGNOSE_SYSTEM = """你是外规内化核验的语义诊断器。你会看到一条数学反例、两版互相竞争的语义解释、相关原文证据和当前共享知识。

绝对规则：
1. 只输出 JSON，不要输出解释或 Markdown 代码块。
2. 先判断这条反例属于哪一类：
   - real_difference：内外规确实存在真实制度差异，两版语义都对。不要修订，把它保留下来。
   - formalization_error：其中一版的形式化不忠实于原文（方向反了、模态错、阈值错、漏了义务、例外写错、AND/OR 写错）。指出要改哪一版、改什么。
   - missing_relation：两版之间缺少一个明确的关系或绑定（概念没有归一、参数绑定错了、定义缺失）。给出要补的关系。
   - insufficient_evidence：证据不足，无法判定。保持未决。
   - unresolved：两种解释都合理，保持未决。
3. 修订必须有独立证据。仅仅因为“消除了反例”不构成修订理由；没有原文依据就不要提修订。
4. 不得把待证明的外规要求本身当作背景来证明它被满足。
5. 每一个引用的原文片段必须逐字出现在给出的证据里。
6. 只能使用输入里 allowed 中列出的 id：rule_ids、local_ids、canonical_ids 里的 id 必须逐字照抄，不得自造 id，不得把 local id 写成 canonical id（除非 symbol_bindings 里给出的那一对）。canonical_ids 里的 id 才是可以写进 lhs/rhs/symbol_id 的 id。 rebind 的 lhs 可以取 allowed.bindable_local_ids 里的 id：该局部符号在独立形式化产物中真实存在，但尚未与共享概念库绑定，这条操作就是为它建立绑定；rhs 必须取 allowed.canonical_ids 里的 id。
7. formula 与 guard 只能用 allowed.expression_ops 里的算子，type.kind 只能用 allowed.expression_types 里的取值；没有 iff 算子，双向蕴含写成 and(implies(A,B), implies(B,A))。
8. relation 的 kind 只能是 allowed.relation_kinds 里的取值；op 只能是 allowed.operations 里的取值。

输出格式：
{
  "classification": "real_difference|formalization_error|missing_relation|insufficient_evidence|unresolved",
  "reason": "中文说明为什么",
  "evidence_quotes": ["原文片段"],
  "affected_rule_ids": ["规则id"],
  "affected_symbol_ids": ["概念id"],
  "operations": [
    {
      "op": "merge|split|rebind|add_or_revise_definition|relation|revise_norm|mark_unknown",
      "lhs": "",
      "rhs": "",
      "detail": {},
      "reason": "",
      "evidence_quotes": [],
      "scope": ""
    }
  ],
  "confidence": "high|medium|low",
  "needs_user_confirmation": true
}

""" + operation_schema_text()


@dataclass
class DiagnosticDecision:
    """The outcome of one diagnosis."""

    issue_id: str
    classification: str = "unresolved"
    reason: str = ""
    evidence_quotes: list = field(default_factory=list)
    affected_rule_ids: list = field(default_factory=list)
    affected_symbol_ids: list = field(default_factory=list)
    operations: list = field(default_factory=list)
    translations: list = field(default_factory=list)
    confidence: str = ""
    needs_user_confirmation: bool = False
    error: str = ""
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "issue_id": self.issue_id,
            "classification": self.classification,
            "reason": self.reason,
            "evidence_quotes": list(self.evidence_quotes),
            "affected_rule_ids": list(self.affected_rule_ids),
            "affected_symbol_ids": list(self.affected_symbol_ids),
            "operations": list(self.operations),
            "translations": list(self.translations),
            "confidence": self.confidence,
            "needs_user_confirmation": self.needs_user_confirmation,
            "error": self.error,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


def rule_payload(rule) -> dict:
    """One rule, as the diagnosis reads it.

    The rendering is the structural one of the intermediate
    representation: it says what the rule states, not what it was called.
    """
    return {
        "rule_id": rule.rule_id,
        "kind": rule.kind.value,
        "modality": rule.modality.value,
        "side": rule.side.value,
        "item_ids": list(rule.item_ids),
        "binders": [
            {
                "name": binder.name,
                "concept_id": binder.concept_id,
                "type": binder.type.kind.value,
            }
            for binder in rule.binders
        ],
        "formula": render_term(rule.formula),
        # The reason a rule does not type check travels with it: a
        # revision that repairs the rule has to know what is wrong
        # with it.
        "unresolved": list(rule.unresolved),
    }


def items_of(issue: DiagnosticIssue) -> set:
    """The clauses the issue is about.

    A rule id carries the item it comes from: the rule of an item is
    named "<item>|<role>|<n>".
    """
    out: set = set()
    for rule_id in issue.rule_ids:
        item = str(rule_id).partition("|")[0]
        if item:
            out.add(item)
    query = str(issue.origin_query or "")
    for prefix in ("cov:", "eq:"):
        if query.startswith(prefix):
            item = query[len(prefix):].partition("|")[0]
            if item:
                out.add(item)
    return out


def target_rule_ids(issue: DiagnosticIssue) -> list:
    """The id of the rule the issue is about.

    A query names the rule it asks about: "cov:<item>|<rule>" or
    "eq:<item>".  The diagnosis is about that rule, so it has to be in
    the payload even when the payload is limited.
    """
    query = str(issue.origin_query or "")
    for prefix in ("cov:", "eq:"):
        if query.startswith(prefix):
            rest = query[len(prefix):]
            if "|" in rest:
                return [rest]
    return []


def rules_payload(
    issue: DiagnosticIssue,
    snapshot: KnowledgeSnapshot,
    limit: int = 12,
    independent: Sequence = (),
) -> list:
    """The rules of the issue, in the intermediate representation.

    The diagnosis has to see the rule it is about: the formula, the
    binders and the modality, and not only the ids.  The rule the issue
    is about therefore comes first and is never dropped by the limit: a
    truncated list without its subject is a diagnosis of nothing.

    The rules that do not type check are part of the payload as well.
    They are not valid rules of the library, but they are kept in the
    knowledge base, and a revision may name them: a rule that can only
    be moved out of the valid set could never be repaired.
    """
    ids = {str(x) for x in issue.rule_ids}
    rules = (
        list(snapshot.i_norms)
        + list(snapshot.e_norms)
        + list(snapshot.unsupported_norms)
    )
    out: list = []
    seen: set = set()

    def add(rule) -> None:
        key = str(getattr(rule, "rule_id", "") or "")
        if key in seen:
            return
        seen.add(key)
        out.append(rule_payload(rule))

    for rule_id in target_rule_ids(issue):
        for rule in rules:
            if rule.rule_id == rule_id:
                add(rule)
                break
    for rule in rules:
        if ids and rule.rule_id not in ids:
            continue
        add(rule)
        if len(out) >= limit:
            break
    items = items_of(issue)
    for rule in rules:
        if items and not (set(rule.item_ids) & items):
            continue
        add(rule)
        if len(out) >= limit:
            break
    return out




def allowed_vocabulary(
    issue: DiagnosticIssue,
    snapshot: KnowledgeSnapshot,
    independent: Sequence = (),
) -> dict:
    """The ids and the operators a proposal may use.

    The model is told what exists and not what it should invent: the
    rules of the issue, the local symbols of the knowledge base with
    the canonical symbol they are bound to, the canonical symbols the
    rules of the issue speak about, and the operators of the
    intermediate representation.  A proposal that names an id that is
    not in this list cannot be applied, and the reason of the refusal
    says so.

    The independent formalisation of the same clause is part of the
    issue, so its rules and its local symbols are part of the
    vocabulary: a local symbol of the independent version that has no
    binding yet is exactly what a rebind has to name.

    The rules that do not type check are part of the vocabulary too.
    They are kept in the knowledge base, they are named in the payload
    of the issue and a revision may name them, so that a rule which was
    moved out of the valid set can come back into it.
    """
    items = items_of(issue)
    rules = [
        rule
        for rule in list(snapshot.i_norms)
        + list(snapshot.e_norms)
        + list(snapshot.unsupported_norms)
        if not items or (set(rule.item_ids) & items)
    ]
    rule_ids = [rule.rule_id for rule in rules]
    bindable: set = set()
    for entry in independent or []:
        if not isinstance(entry, dict):
            continue
        entry_items = set(entry.get("item_ids") or [])
        rid = str(entry.get("rule_id") or "")
        if rid and (not items or (entry_items & items)):
            rule_ids.append(rid)
        for binder in entry.get("binders") or []:
            cid = str(binder.get("concept_id") or "")
            if cid:
                bindable.add(cid)
    symbols: set = {str(x) for x in issue.symbol_ids}
    for rule in rules:
        symbols.update(rule_symbol_refs(rule))
    canonical_ids = sorted(
        concept.id for concept in snapshot.canonical_symbols if concept.id in symbols
    )
    local_ids: list = []
    bindings: list = []
    bound: set = set()
    for mapping in snapshot.local_to_canonical:
        if not mapping.canonical_id:
            continue
        local = str(mapping.local_id)
        bound.add(local)
        if not (
            mapping.canonical_id in symbols
            or (items and _item_of(local) in items)
        ):
            continue
        local_ids.append(local)
        bindings.append(
            {"local_id": local, "canonical_id": str(mapping.canonical_id)}
        )
    bindable -= bound
    return {
        "operations": list(ALLOWED_OPERATIONS),
        "relation_kinds": list(ALLOWED_RELATION_KINDS),
        "expression_ops": list(ALLOWED_EXPRESSION_OPS),
        "expression_types": list(ALLOWED_EXPRESSION_TYPE_KINDS),
        "rule_ids": rule_ids[:60],
        "local_ids": sorted(local_ids)[:60],
        "canonical_ids": canonical_ids[:120],
        "bindable_local_ids": sorted(bindable)[:60],
        "symbol_bindings": sorted(
            bindings, key=lambda entry: entry["local_id"]
        )[:60],
    }




def _item_of(local_id: str) -> str:
    """The item a local symbol comes from."""
    return local_id.split("|", 1)[0] if "|" in local_id else ""


def _translate_ids(operation: dict, snapshot: KnowledgeSnapshot) -> tuple:
    """Write the ids of an operation in the vocabulary of the transaction.

    The transaction names the canonical symbols and the local symbols;
    the model names the symbol it saw in the formalisation and often
    writes the local id where the canonical id belongs, or the other way
    round.  The two denote the same symbol, so the translation is
    deterministic -- and it is recorded, because a translation that
    nobody reads is a silent change.
    """
    local_to_canonical: dict = {}
    canonical_to_locals: dict = {}
    for mapping in snapshot.local_to_canonical:
        if not mapping.canonical_id:
            continue
        local_to_canonical[str(mapping.local_id)] = str(mapping.canonical_id)
        canonical_to_locals.setdefault(str(mapping.canonical_id), []).append(
            str(mapping.local_id)
        )
    out = dict(operation)
    notes: list = []

    def to_canonical(value: str) -> str:
        target = local_to_canonical.get(value)
        if target and target != value:
            notes.append(value + " -> " + target)
            return target
        return value

    def to_local(value: str) -> str:
        locals_ = canonical_to_locals.get(value) or []
        if len(locals_) == 1 and locals_[0] != value:
            notes.append(value + " -> " + locals_[0])
            return locals_[0]
        return value

    op = str(operation.get("op") or "")
    detail = operation.get("detail")
    detail = dict(detail) if isinstance(detail, dict) else {}
    if op in ("merge", "relation"):
        for field in ("lhs", "rhs"):
            if operation.get(field):
                out[field] = to_canonical(str(operation[field]))
    elif op == "split":
        if operation.get("lhs"):
            out["lhs"] = to_canonical(str(operation["lhs"]))
    elif op == "rebind":
        if operation.get("lhs"):
            out["lhs"] = to_local(str(operation["lhs"]))
        if operation.get("rhs"):
            out["rhs"] = to_canonical(str(operation["rhs"]))
    elif op == "add_or_revise_definition":
        if detail.get("symbol_id"):
            detail["symbol_id"] = to_canonical(str(detail["symbol_id"]))
    if detail:
        out["detail"] = detail
    return out, notes


class Diagnoser:
    """The LLM diagnosis of the diagnostic issues."""

    def __init__(self, client: LLMClient, *, store: Any = None) -> None:
        self.client = client
        self.store = store

    def diagnose(
        self,
        issue: DiagnosticIssue,
        *,
        evidence_text: str,
        snapshot: KnowledgeSnapshot,
        extra: Sequence[str] = (),
        formalisations: Optional[dict] = None,
    ) -> DiagnosticDecision:
        _independent_payload = list((formalisations or {}).get("independent") or [])
        payload = {
            "issue": {
                "id": issue.id,
                "kind": issue.kind,
                "phase": issue.phase,
                "origin_query": issue.origin_query,
                "rule_ids": list(issue.rule_ids),
                "symbol_ids": list(issue.symbol_ids),
                "detail": issue.detail,
                "witness": issue.witness.model_dump(mode="json") if issue.witness else {},
            },
            "evidence": evidence_text,
            # The rule the issue is about, and the two readings of it.
            # The ids alone do not tell the model what the rule says.
            "rules": rules_payload(
                issue, snapshot, independent=_independent_payload
            ),
            "formalisations": dict(formalisations or {}),
            "known_symbols": [
                {
                    "id": concept.id,
                    "name": concept.name,
                    "kind": concept.kind.value,
                    "definition": concept.definition,
                    "scope": concept.scope,
                }
                for concept in snapshot.canonical_symbols
                if not issue.symbol_ids or concept.id in issue.symbol_ids
            ][:40],
            "extra": list(extra),
            "allowed": allowed_vocabulary(
                issue, snapshot, independent=_independent_payload
            ),
        }
        messages = [
            {"role": "system", "content": DIAGNOSE_SYSTEM},
            {
                "role": "user",
                "content": "诊断下列反例：\n" + json.dumps(payload, ensure_ascii=False),
            },
        ]
        result = self.client.chat(
            messages,
            temperature=0.0,
            schema=DIAGNOSE_PROMPT_VERSION,
            subject="diagnose." + issue.id,
        )
        parsed = result.get("parsed") or {}
        decision = DiagnosticDecision(issue_id=issue.id)
        if not isinstance(parsed, dict) or not parsed.get("classification"):
            decision.error = "the diagnosis answer could not be parsed"
            if self.store is not None:
                self.store.write_artifact(
                    "optimize", "diagnose." + issue.id + ".json", decision.to_dict()
                )
            return decision
        classification = str(parsed.get("classification") or "unresolved")
        if classification not in (
            "real_difference",
            "formalization_error",
            "missing_relation",
            "insufficient_evidence",
            "unresolved",
        ):
            classification = "unresolved"
        decision.classification = classification
        decision.reason = str(parsed.get("reason") or "")
        decision.evidence_quotes = [str(x) for x in (parsed.get("evidence_quotes") or [])]
        decision.affected_rule_ids = [str(x) for x in (parsed.get("affected_rule_ids") or [])]
        decision.affected_symbol_ids = [str(x) for x in (parsed.get("affected_symbol_ids") or [])]
        operations: list = []
        translations: list = []
        for op in (parsed.get("operations") or []):
            if not isinstance(op, dict):
                continue
            translated, notes = _translate_ids(op, snapshot)
            operations.append(translated)
            translations.extend(notes)
        decision.operations = operations
        decision.translations = translations
        decision.confidence = str(parsed.get("confidence") or "")
        decision.needs_user_confirmation = bool(parsed.get("needs_user_confirmation"))
        if self.store is not None:
            self.store.write_artifact(
                "optimize", "diagnose." + issue.id + ".json", decision.to_dict()
            )
        return decision
