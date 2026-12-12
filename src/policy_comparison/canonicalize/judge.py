"""V2 M2: the LLM judgement of the candidate relations.

The judge works on *clusters*, not on pairs: one call decides the relations
of a whole group of candidates, which is the difference between a few
hundred calls and a few tens of thousands.  The references of Issue #10
are followed:

* KGGen (arXiv 2502.09956v2, sections 4.2 and 4.3, and the source files
  llm_deduplicate.py and _3_deduplicate.py): aggregate, cluster, recall,
  then let a model judge the duplicates and the aliases of a cluster.  The
  cluster size is a configurable initial value, not a hard limit.
* EDC (aclanthology.org/2024.emnlp-main.548, schema_canonicalization.py):
  the definition vector recall and the candidate selection are separated,
  and the model may answer that there is no match.
* AWS ARc (arXiv 2511.09008, section 3.1.1): a local variable is renamed
  only when the model says so, and the rename is applied programmatically
  to every rule, never by asking the model to rewrite the rule base.

The judgement is a *proposal*.  Only an unconditional equivalence with
compatible signatures and verified evidence becomes a merge; everything
else stays a pending semantic.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from ..core.records import LocalConcept
from ..core.types import RelationKind, SourceRef
from ..io.clients import LLMClient
from ..core.records import content_hash

JUDGE_PROMPT_VERSION = "pc-judge/2.2"

JUDGE_SYSTEM = """你是业务概念关系判定器。你看到一组候选概念，它们来自不同制度条款，可能同义、可能同名异义、也可能毫无关系。

绝对规则：
1. 只输出 JSON，不要输出解释或 Markdown 代码块。
2. 只判定 candidate_pairs 里的概念对；无法确定的对可省略，系统会保留为未决。每对最多输出一种关系：equivalent（无条件等价）、subclass（子类，lhs 是 rhs 的子类）、implies（单向蕴含，lhs 蕴含 rhs）、disjoint（互斥）、related（仅相关）、unknown（无法判定）。
3. equivalent 的条件：语义完全相同、参数含义一致、适用范围一致、没有条件或例外。同名不同义绝不能判为 equivalent。单向蕴含绝不能判为 equivalent。
4. 每一个非 unknown 的判断都必须给出 evidence_quote：原文中的精确片段。引用不存在的片段会让整个判断作废。
5. 每一对都要给出 reason：一句话说明区分依据；如果判为 unrelated 或 unknown，也要说明为什么不能确定。
6. 允许输出 no_match：表示该候选与组内其它概念都不建立关系。

输出格式：
{
  "pairs": [
    {
      "a": "局部概念id",
      "b": "局部概念id",
      "relation": "equivalent|subclass|implies|disjoint|related|unknown",
      "direction": "a_to_b|b_to_a|symmetric|na",
      "guard": "",
      "argument_mapping": {"a参数名": "b参数名"},
      "canonical_name": "规范名",
      "canonical_definition": "简洁规范定义",
      "evidence_quote": "原文片段",
      "reason": "区分依据",
      "confidence": "high|medium|low"
    }
  ],
  "no_match": ["局部概念id"]
}"""


@dataclass
class Judgement:
    """One judged pair."""

    a: str
    b: str
    relation: str
    direction: str = "na"
    guard: str = ""
    argument_mapping: dict = field(default_factory=dict)
    canonical_name: str = ""
    canonical_definition: str = ""
    evidence_quote: str = ""
    reason: str = ""
    confidence: str = ""
    evidence_verified: bool = False
    cluster: str = ""

    def to_dict(self) -> dict:
        return {
            "a": self.a,
            "b": self.b,
            "relation": self.relation,
            "direction": self.direction,
            "guard": self.guard,
            "argument_mapping": dict(self.argument_mapping),
            "canonical_name": self.canonical_name,
            "canonical_definition": self.canonical_definition,
            "evidence_quote": self.evidence_quote,
            "reason": self.reason,
            "confidence": self.confidence,
            "evidence_verified": self.evidence_verified,
            "cluster": self.cluster,
        }


@dataclass
class JudgementBatch:
    """The judgements of one cluster."""

    cluster_id: str
    judgements: list = field(default_factory=list)
    no_match: list = field(default_factory=list)
    error: str = ""
    elapsed_ms: float = 0.0
    replayed: bool = False

    def to_dict(self) -> dict:
        return {
            "cluster_id": self.cluster_id,
            "judgements": [j.to_dict() for j in self.judgements],
            "no_match": list(self.no_match),
            "error": self.error,
            "elapsed_ms": self.elapsed_ms,
            "replayed": self.replayed,
        }


def _concept_block(concept: LocalConcept, texts: dict) -> dict:
    signature = None
    if concept.signature is not None:
        signature = {
            "params": [
                {"name": p.name, "type": p.type.kind.value, "unit": p.type.unit}
                for p in concept.signature.params
            ],
            "returns": concept.signature.returns.kind.value,
        }
    quotes = []
    for ref in concept.source_refs:
        quotes.append(ref.quote)
    if not quotes:
        text = texts.get(concept.item_id, "")
        quotes = [text[:200]] if text else []
    return {
        "local_id": concept.local_id,
        "name": concept.name,
        "kind": concept.kind.value,
        "definition": concept.definition,
        "scope": concept.scope,
        "aliases": list(concept.aliases),
        "signature": signature,
        "source_item_id": concept.item_id,
        "evidence_quotes": quotes,
    }


class RelationJudge:
    """The LLM judge of the candidate relations."""

    def __init__(
        self,
        client: LLMClient,
        *,
        cluster_size: int = 128,
        store: Any = None,
    ) -> None:
        self.client = client
        self.cluster_size = cluster_size
        self.store = store
        self.batches: list = []

    def judge(
        self,
        clusters: Sequence,
        concepts: dict,
        texts: dict,
    ) -> list:
        """Judge the actual retrieval edges in bounded batches."""
        pairs = sorted({pair for cluster in clusters for pair in cluster})
        if not pairs:
            return []
        size = min(24, max(1, self.cluster_size // 2))
        chunks = [pairs[start : start + size] for start in range(0, len(pairs), size)]
        def classify(chunk):
            member_ids = sorted({key for pair in chunk for key in pair})
            batch_id = content_hash(chunk)[:20]
            return self.judge_cluster(batch_id, [concepts[key] for key in member_ids], texts, chunk)
        import time

        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as executor:
            batches = list(executor.map(classify, chunks))
        if self.store is not None:
            self.store.event("judge.workload", "M2", {
                "input_edges": sum(len(cluster) for cluster in clusters),
                "unique_edges": len(pairs), "batches": len(batches),
                "new_batches": sum(not b.replayed for b in batches),
                "replayed_batches": sum(b.replayed for b in batches),
                "elapsed_s": time.perf_counter() - started,
            })
        return [row for batch in batches for row in batch.judgements]

    def judge_cluster(self, cluster_id: str, members: Sequence, texts: dict, candidate_pairs: Sequence) -> JudgementBatch:
        payload = {
            "cluster_id": cluster_id,
            "concepts": [_concept_block(c, texts) for c in members],
            "candidate_pairs": list(candidate_pairs),
        }
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {
                "role": "user",
                "content": "判定下列候选概念之间的关系：\n"
                + json.dumps(payload, ensure_ascii=False),
            },
        ]
        result = self.client.chat(
            messages,
            temperature=0.0,
            schema=JUDGE_PROMPT_VERSION,
            subject="judge." + cluster_id,
        )
        parsed = result.get("parsed") or {}
        batch = JudgementBatch(
            cluster_id=cluster_id,
            replayed=bool(result.get("replayed")),
        )
        pairs = parsed.get("pairs")
        if not isinstance(pairs, list):
            batch.error = "the judge answer has no pairs"
            pairs = []
        declared = {frozenset(pair): pair for pair in candidate_pairs}
        seen: set = set()
        member_ids = {c.local_id for c in members}
        for raw in pairs:
            if not isinstance(raw, dict):
                continue
            a = str(raw.get("a") or "")
            b = str(raw.get("b") or "")
            key = frozenset((a, b))
            if key not in declared or key in seen:
                continue
            seen.add(key)
            relation = str(raw.get("relation") or "unknown").strip().lower()
            if relation not in (
                "equivalent",
                "subclass",
                "implies",
                "disjoint",
                "related",
                "unknown",
            ):
                relation = "unknown"
            quote = str(raw.get("evidence_quote") or "")
            verified = self._verify_quote(quote, [concept for concept in members if concept.local_id in (a, b)])
            batch.judgements.append(
                Judgement(
                    a=a,
                    b=b,
                    relation=relation,
                    direction=str(raw.get("direction") or "na"),
                    guard=str(raw.get("guard") or ""),
                    argument_mapping={
                        str(k): str(v)
                        for k, v in (raw.get("argument_mapping") or {}).items()
                        if isinstance(raw.get("argument_mapping"), dict)
                    },
                    canonical_name=str(raw.get("canonical_name") or ""),
                    canonical_definition=str(raw.get("canonical_definition") or ""),
                    evidence_quote=quote,
                    reason=str(raw.get("reason") or ""),
                    confidence=str(raw.get("confidence") or ""),
                    evidence_verified=verified,
                    cluster=cluster_id,
                )
            )
        for key, (a, b) in declared.items():
            if key not in seen:
                batch.judgements.append(Judgement(
                    a=a, b=b, relation="unknown", cluster=cluster_id,
                    reason="the gateway did not return a decision for this candidate pair",
                ))
        no_match = parsed.get("no_match")
        if isinstance(no_match, list):
            batch.no_match = [str(x) for x in no_match if str(x) in member_ids]
        self.batches.append(batch)
        if self.store is not None:
            self.store.write_artifact("judge", cluster_id + ".json", batch.to_dict())
        return batch

    @staticmethod
    def _verify_quote(quote: str, members: Sequence) -> bool:
        """The evidence of a judgement must exist in the original text."""
        needle = quote.strip()
        if not needle:
            return False
        for concept in members:
            for ref in concept.source_refs:
                if needle in ref.quote or ref.quote in needle:
                    return True
        return False
