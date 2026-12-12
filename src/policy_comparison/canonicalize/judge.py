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

import heapq
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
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


GROUP_PROMPT_VERSION = "pc-judge-groups/2"
REPRESENTATIVE_PROMPT_VERSION = "pc-judge-representatives/1"
GROUP_INPUT_BUDGET = 32_000

DEFERRED = "candidate retained for evidence-driven investigation"

GROUP_SYSTEM = """在给定语义邻域中识别有原文证据支持的无条件等价概念组。
只输出 JSON，格式为 {"groups":[{"representative":"id","members":[{"id":"id",
"argument_mapping":{"成员参数":"代表参数"},"evidence_quote":"准确原文","reason":"依据"}]}],
"conflicts":[{"a":"id","b":"id","kind":"distinct|disjoint","evidence_quote":"准确原文","reason":"依据"}]}。
成员与代表必须是一条 candidate_pairs 候选边；不得通过名称或描述相同推断等价。
作用域、角色、参数含义、单位和同名异义必须检查。两个概念含义不同用 distinct，明确不能同时成立才用 disjoint。
只输出有证据的等价和冲突；其他包含、蕴含与未决边由后续受影响的核验调查。"""


def group_requests(clusters, concepts, texts, cluster_size):
    """Pack candidate neighborhoods without deleting cross-neighborhood edges."""
    aliases = {}
    blocks = {}
    keys = {}
    originals = {}
    for cluster in clusters:
        for left, right in cluster:
            if left == right:
                continue
            for local_id in (left, right):
                if local_id in aliases:
                    continue
                concept = concepts[local_id]
                block = _concept_block(concept, texts)
                block["role"] = concept.role
                block["signature"] = concept.signature.model_dump(mode="json") if concept.signature else None
                refs = [ref.model_dump(mode="json") for ref in concept.source_refs]
                block["evidence_quotes"] = list(dict.fromkeys(block["evidence_quotes"]))
                identity = content_hash({
                    "input": {k: v for k, v in block.items() if k != "local_id"},
                    "source_refs": refs,
                })
                representative = keys.setdefault(identity, local_id)
                aliases[local_id] = representative
                blocks.setdefault(representative, block)
            key = tuple(sorted((aliases[left], aliases[right])))
            bucket = originals.setdefault(key, [])
            if (left, right) not in bucket and (right, left) not in bucket:
                bucket.append((left, right))
    neighbors = {}
    for left, right in originals:
        if left == right:
            continue
        neighbors.setdefault(left, set()).add(right)
        neighbors.setdefault(right, set()).add(left)
    limit = max(2, cluster_size)
    groups = []
    remaining = set(originals)
    sizes = {node: len(json.dumps(block, ensure_ascii=False)) + 2 for node, block in blocks.items()}
    members, edges, size = set(), [], 64
    for anchor in sorted(neighbors, key=lambda node: (-len(neighbors[node]), node)):
        for target in sorted(neighbors[anchor], key=lambda node: (-len(neighbors[node]), node)):
            edge = tuple(sorted((anchor, target)))
            if edge not in remaining:
                continue
            fresh = set(edge) - members
            edge_size = len(json.dumps(edge, ensure_ascii=False)) + 2
            added = sum(sizes[node] for node in fresh) + edge_size
            if edges and (len(members) + len(fresh) > limit or size + added > GROUP_INPUT_BUDGET):
                groups.append((sorted(members), edges))
                members, edges, size = set(), [], 64
                fresh = set(edge)
                added = sum(sizes[node] for node in fresh) + edge_size
            members.update(fresh)
            edges.append(edge)
            size += added
            remaining.remove(edge)
    if edges:
        groups.append((sorted(members), edges))
    return groups, blocks, originals, aliases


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
        self.grouped = False
        self.iterative = False

    def judge(
        self,
        clusters: Sequence,
        concepts: dict,
        texts: dict,
    ) -> list:
        """Judge the actual retrieval edges in bounded batches."""
        if self.grouped:
            return self._judge_groups(clusters, concepts, texts)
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

    def _judge_groups(self, clusters, concepts, texts):
        import time

        started = time.perf_counter()
        groups, blocks, originals, aliases = group_requests(clusters, concepts, texts, self.cluster_size)
        if not originals:
            return []

        def classify(group):
            return self._classify_group(group, blocks, concepts, GROUP_PROMPT_VERSION)

        with ThreadPoolExecutor(max_workers=max(1, min(4, len(groups)))) as executor:
            results = list(executor.map(classify, groups))
        proposals = {key: row for decisions, _ in results for key, row in decisions.items()}
        out = []
        for key, pairs in originals.items():
            proposal = proposals.get(key)
            for a, b in pairs:
                if proposal is None:
                    out.append(Judgement(a=a, b=b, relation="unknown", reason=DEFERRED))
                    continue
                mapping = proposal.argument_mapping
                if aliases[a] != proposal.a:
                    if len(set(mapping.values())) != len(mapping):
                        out.append(Judgement(a=a, b=b, relation="unknown", reason=DEFERRED))
                        continue
                    mapping = {value: name for name, value in mapping.items()}
                out.append(replace(proposal, a=a, b=b, argument_mapping=mapping,
                                   evidence_verified=self._verify_quote(
                                       proposal.evidence_quote, [concepts[a], concepts[b]], exact=True)))
        if self.store is not None:
            self.store.write_artifact("judge", "group-members." + content_hash([aliases, groups]) + ".json", {
                "representatives": aliases,
                "groups": groups,
                "source_edges": [[key, pairs] for key, pairs in originals.items()],
            })
            self.store.event("judge.workload", "M2-groups", {
                "unique_edges": len(out), "representative_edges": len(originals),
                "unique_semantic_inputs": len(blocks), "concept_rows_sent": sum(len(m) for m, _ in groups),
                "batches": len(groups), "deferred": sum(j.reason == DEFERRED for j in out),
                "new_batches": sum(not r.get("replayed") for _, r in results),
                "replayed_batches": sum(bool(r.get("replayed")) for _, r in results),
                "elapsed_s": time.perf_counter() - started,
            })
        return out

    def _classify_group(self, group, blocks, concepts, schema):
        members, edges = group
        payload = {"concepts": [blocks[i] for i in members], "candidate_pairs": edges}
        identity = content_hash(payload)
        result = self.client.chat(
            [{"role": "system", "content": GROUP_SYSTEM},
             {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            temperature=0.0, schema=schema, subject="judge.group." + identity[:20],
        )
        decisions = self.group_proposals(edges, concepts, result.get("parsed"), identity)
        if self.store is not None:
            self.store.write_artifact("judge", "group." + identity + ".json", {
                "members": members, "edges": edges,
                "judgements": [j.to_dict() for j in decisions.values()],
                "replayed": bool(result.get("replayed")), "usage": result.get("usage", {}),
            })
        return decisions, result


    def group_proposals(self, edges, concepts, response, identity):
        """Validate grouped output against the actual requested edges and evidence."""
        response = response if isinstance(response, dict) else {}
        declared = set(edges)
        decisions = {}

        def add(a, b, item, relation):
            if not isinstance(a, str) or not isinstance(b, str) or a == b:
                return
            key = tuple(sorted((a, b)))
            if key not in declared:
                return
            quote = str(item.get("evidence_quote") or "")
            verified = self._verify_quote(quote, [concepts[a], concepts[b]], exact=True)
            mapping = item.get("argument_mapping")
            mapping = mapping if isinstance(mapping, dict) else {}
            if not all(isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()):
                return
            proposal = Judgement(
                a=a, b=b, relation=relation,
                direction=str(item.get("direction") or "symmetric"),
                guard=str(item.get("guard") or ""), argument_mapping=mapping,
                evidence_quote=quote, reason=str(item.get("reason") or ""),
                evidence_verified=verified, cluster=identity,
            )
            old = decisions.get(key)
            if old is None or (verified and (not old.evidence_verified or relation in {"distinct", "disjoint"})):
                decisions[key] = proposal

        groups = response.get("groups")
        for cluster in groups if isinstance(groups, list) else ():
            if not isinstance(cluster, dict):
                continue
            members_out = cluster.get("members")
            for member in members_out if isinstance(members_out, list) else ():
                if isinstance(member, dict):
                    add(member.get("id"), cluster.get("representative"), member, "equivalent")
        conflicts = response.get("conflicts")
        for conflict in conflicts if isinstance(conflicts, list) else ():
            if isinstance(conflict, dict):
                kind = conflict.get("kind")
                if kind in ("distinct", "disjoint"):
                    add(conflict.get("a"), conflict.get("b"), conflict, kind)
        return decisions

    def iterate(self, candidates, concepts, texts, reconciler, *, inherited=(), sources=None,
                settle=None, section="K0"):
        """Send disjoint neighborhoods of the current representatives one round at a time."""
        started = time.perf_counter()
        adjacency = {k: {} for k in concepts}
        strong = set()
        for source, entries in candidates.candidates.items():
            for row in entries:
                target, score = row.target_local_id, row.fused()
                if not row.kind_compatible or score <= 0 or source == target:
                    continue
                if sources is not None and (source not in sources or target in sources):
                    continue
                score = max(score, adjacency[source].get(target, 0))
                adjacency[source][target] = adjacency[target][source] = score
                key = tuple(sorted((source, target)))
                if row.same_name or {"lexical_definition", "semantic_definition"} <= row.scores.keys():
                    strong.add(key)

        initial_edges = sum(map(len, adjacency.values())) // 2
        remaining = initial_edges
        inspected, attempted, blocks, sizes = set(), set(), {}, {}
        priorities = []
        versions = {}
        sent_concepts = set()
        new_concepts = set()
        counters = {"original_edges": initial_edges, "new_batches": 0, "replayed_batches": 0,
                    "new_prompt_tokens": 0, "new_completion_tokens": 0, "replayed_prompt_tokens": 0,
                    "replayed_completion_tokens": 0, "concept_rows_sent": 0, "new_concept_rows": 0,
                    "inherited_proposals": len(inherited), "inherited_edges_inspected": 0,
                    "duplicate_judgements_eliminated": 0, "internal_edges_resolved": 0,
                    "sent_edges": 0, "settled_bindings": 0, "rounds": 0}

        def remove(a, b):
            nonlocal remaining
            if b in adjacency[a]:
                del adjacency[a][b]
                del adjacency[b][a]
                remaining -= 1

        def contract(keep, drop, changed):
            nonlocal remaining
            if drop in adjacency[keep]:
                remove(keep, drop)
                counters["internal_edges_resolved"] += 1
            for other, score in list(adjacency[drop].items()):
                key = tuple(sorted((keep, other)))
                provenance = tuple(sorted((drop, other)))
                old = adjacency[keep].get(other)
                remove(drop, other)
                if old is not None or key in attempted:
                    counters["duplicate_judgements_eliminated"] += 1
                if old is not None or key not in attempted:
                    remaining += old is None
                    adjacency[keep][other] = adjacency[other][keep] = max(old or 0, score)
                    if provenance in strong:
                        strong.add(key)
                changed.add(other)
            if drop in inspected:
                inspected.add(keep)
            changed.update((keep, drop))

        def refresh(nodes):
            keys = {tuple(sorted((a, b))) for a in nodes for b in adjacency[a]}
            for key in keys:
                a, b = key
                d = len(adjacency[a].keys() & adjacency[b].keys())
                serial = versions.get(key, 0) + 1
                versions[key] = serial
                heapq.heappush(priorities, (-adjacency[a][b] * (1+d), a, b, serial, d))
            if len(priorities) > max(1024, 3 * remaining):
                priorities[:] = [entry for entry in priorities
                                 if entry[2] in adjacency[entry[1]]
                                 and versions[(entry[1],entry[2])] == entry[3]]
                heapq.heapify(priorities)

        def eligible(a, b, overlap):
            return (a not in inspected or b not in inspected or overlap > 0
                    or (a,b) in strong)

        def block(local_id):
            if local_id not in blocks:
                concept = concepts[local_id]
                row = _concept_block(concept, texts)
                row["role"] = concept.role
                row["signature"] = concept.signature.model_dump(mode="json") if concept.signature else None
                row["evidence_quotes"] = list(dict.fromkeys(row["evidence_quotes"]))
                blocks[local_id] = row
                sizes[local_id] = len(json.dumps(row, ensure_ascii=False)) + 2
            return sizes[local_id]

        if inherited:
            for j in inherited:
                key = tuple(sorted((j.a,j.b)))
                if j.b in adjacency.get(j.a,{}) and j.evidence_verified and not j.guard:
                    remove(j.a,j.b)
                    attempted.add(key)
                    inspected.update(key)
                    counters["inherited_edges_inspected"] += 1
            for keep, drop in reconciler.apply(inherited):
                contract(keep, drop, set())

        refresh(adjacency)
        decisions = list(inherited)
        while priorities:
            jobs, occupied, skipped = [], set(), []
            while priorities and len(jobs) < 4:
                entry = heapq.heappop(priorities)
                _, a, b, serial, d = entry
                if b not in adjacency[a] or versions[(a,b)] != serial or (a,b) in attempted:
                    continue
                if a in occupied or b in occupied:
                    skipped.append(entry)
                    continue
                if not eligible(a,b,d):
                    continue
                anchor = (a if a in sources else b) if sources is not None else a
                anchors = (anchor,) if sources is not None else (a,b)
                neighbors = []
                for src in anchors:
                    for dst, sim in adjacency[src].items():
                        pair = tuple(sorted((src,dst)))
                        if pair == (a,b) or dst in occupied or pair in attempted:
                            continue
                        overlap = len(adjacency[src].keys() & adjacency[dst].keys())
                        if (sources is not None or (eligible(*pair,overlap) and 2*overlap >= d)):
                            neighbors.append((-sim*(1+overlap),pair))
                members, edges = {a,b}, [(a,b)]
                size = 64 + block(a) + block(b) + len(json.dumps((a,b),ensure_ascii=False))+2
                for _, pair in sorted(set(neighbors)):
                    fresh = set(pair) - members
                    added = sum(block(k) for k in fresh) + len(json.dumps(pair,ensure_ascii=False))+2
                    if len(members)+len(fresh) <= self.cluster_size and size+added <= GROUP_INPUT_BUDGET:
                        members.update(fresh)
                        edges.append(pair)
                        size += added
                jobs.append((sorted(members),sorted(edges)))
                occupied.update(members)
            for entry in skipped:
                heapq.heappush(priorities,entry)
            if not jobs:
                break

            def classify(job):
                return self._classify_group(job, blocks, concepts, REPRESENTATIVE_PROMPT_VERSION)

            with ThreadPoolExecutor(max_workers=len(jobs)) as executor:
                completed = list(executor.map(classify,jobs))
            current, changed = [], set()
            for (members, edges), (proposals,result) in zip(jobs,completed):
                mode = "replayed" if result.get("replayed") else "new"
                counters[mode+"_batches"] += 1
                for field in ("prompt_tokens","completion_tokens"):
                    counters[mode+"_"+field] += int(result.get("usage",{}).get(field) or 0)
                counters["concept_rows_sent"] += len(members)
                sent_concepts.update(members)
                if mode == "new":
                    counters["new_concept_rows"] += len(members)
                    new_concepts.update(members)
                counters["sent_edges"] += len(edges)
                inspected.update(members)
                for a,b in edges:
                    attempted.add((a,b))
                    remove(a,b)
                    changed.update((a,b))
                current.extend(proposals.values())
                if settle is not None:
                    source = next(node for node in members if node in sources)
                    if settle(source, current, set(adjacency[source])):
                        counters["settled_bindings"] += 1
                        for other in list(adjacency[source]):
                            remove(source,other)
                            changed.add(other)
            decisions.extend(current)
            if reconciler is not None:
                for keep,drop in reconciler.apply(current):
                    contract(keep,drop,changed)
            refresh(changed)
            counters["rounds"] += 1
            counters["representatives"] = len(reconciler.members) if reconciler is not None else len(concepts)
            counters["remaining_edges"] = remaining
            counters["distinct_concepts_sent"] = len(sent_concepts)
            counters["average_input_repeats"] = counters["concept_rows_sent"] / max(1, len(sent_concepts))
            counters["average_new_input_repeats"] = counters["new_concept_rows"] / max(1, len(new_concepts))
            if self.store is not None:
                self.store.event("judge.representative_round", section, {
                    **counters, "elapsed_s": time.perf_counter()-started,
                })
        counters["remaining_edges"] = remaining
        counters["representatives"] = len(reconciler.members) if reconciler is not None else len(concepts)
        counters["elapsed_s"] = time.perf_counter()-started
        if self.store is not None:
            self.store.write_artifact("judge", f"representatives.{section}.json", {
                "stats":counters, "attempted_pairs":sorted(attempted),
                "remaining_pairs":sorted((a,b) for a in adjacency for b in adjacency[a] if a < b),
            })
        return decisions,counters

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
    def _verify_quote(quote: str, members: Sequence, *, exact: bool = False) -> bool:
        """The evidence of a judgement must exist in the original text."""
        needle = quote.strip()
        if not needle:
            return False
        for concept in members:
            for ref in concept.source_refs:
                if needle in ref.quote or (not exact and ref.quote in needle):
                    return True
        return False
