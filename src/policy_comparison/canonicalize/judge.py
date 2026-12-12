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
import os
import time
from pathlib import Path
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
ASSIGNMENT_PROMPT_VERSION = "pc-judge-assignment/1"
ASSIGNMENT_SYSTEM = """你负责企业制度概念归属。根据定义、类型、参数角色、单位、作用域和给到的原文证据，找出相同语义的概念。
概念的 e 指向 evidence 中实际可见的原文。绝不能只因同名、相似或相邻而合并。
若有 targets，归属只能在对应候选内选择。局部组可直接返回多个等价子组。独立与证据不足可以分别放入 independent 和 ambiguous；可以省略。
只输出 JSON：{"groups":[{"representative":"c1","members":[{"id":"c2","e":"e1","argument_mapping":{"成员参数":"代表参数"}}]}],
"conflicts":[{"a":"c1","b":"c2","kind":"distinct|disjoint","e":"e1"}],"independent":[],"ambiguous":[]}。
非恒等参数映射必须是显式双射。证据 ID 必须关联该概念对。含义不同用 distinct，确实不能同时成立才用 disjoint。无需输出解释、定义或原文。"""
ASSIGNMENT_GROUP_SIZE = 60
ASSIGNMENT_OPTIONS = 5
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

    def _assignment_payload(self, members, targets, blocks):
        aliases = {local_id:f"c{i}" for i,local_id in enumerate(sorted(members),1)}
        evidence, codes, by_concept, rows = {}, {}, {}, []
        for local_id, alias in aliases.items():
            row = blocks[local_id]
            refs = []
            for quote in row["evidence_quotes"]:
                if quote not in codes:
                    key = f"e{len(codes)+1}"
                    codes[quote] = key
                    evidence[key] = quote
                refs.append(codes[quote])
            by_concept[alias] = set(refs)
            rows.append({**{k:v for k,v in row.items() if k not in ("local_id","evidence_quotes","source_item_id")},
                         "id":alias,"e":refs})
        payload = {"concepts":rows,"evidence":evidence}
        if targets:
            payload["targets"] = {aliases[a]:[aliases[b] for b in choices] for a,choices in sorted(targets.items())}
        return payload, {alias:local_id for local_id,alias in aliases.items()}, by_concept

    def _classify_assignment(self, job, blocks, concepts, section):
        members, edges, targets = job
        payload, aliases, refs = self._assignment_payload(members,targets,blocks)
        identity = content_hash(payload)
        started = time.perf_counter()
        result = self.client.chat(
            [{"role":"system","content":ASSIGNMENT_SYSTEM},
             {"role":"user","content":json.dumps(payload,ensure_ascii=False,separators=(",",":"))}],
            temperature=0.0, schema=ASSIGNMENT_PROMPT_VERSION,
            subject="judge.assignment."+identity[:20],
        )
        answer = result.get("parsed")
        answer = answer if isinstance(answer,dict) else {}
        unpacked = self.assignment_response(answer,aliases,refs,payload["evidence"])
        decisions = self.group_proposals(edges,concepts,unpacked,identity)
        labels = {aliases[item]:status for status in ("independent","ambiguous")
                  for item in (answer[status] if isinstance(answer.get(status),list) else ())
                  if isinstance(item,str) and item in aliases}
        elapsed = time.perf_counter()-started
        if self.store is not None:
            self.store.write_artifact("judge","assignment."+identity+".json",{
                "members":members,"edges":edges,"targets":targets,
                "judgements":[j.to_dict() for j in decisions.values()],"labels":labels,
                "replayed":bool(result.get("replayed")),"usage":result.get("usage",{}),
                "elapsed_s":elapsed,"phase":section,
            })
        return decisions,result,labels,elapsed

    @staticmethod
    def assignment_response(answer, aliases, refs, evidence):
        """Resolve short IDs and only accept evidence visible to either participant."""
        def convert(a,b,row):
            if not isinstance(a,str) or not isinstance(b,str) or a not in aliases or b not in aliases:
                return None
            key = row.get("e")
            if not isinstance(key,str) or key not in refs[a] | refs[b]:
                return None
            return {**row,"evidence_quote":evidence[key]}
        groups, conflicts = [], []
        for group in answer["groups"] if isinstance(answer.get("groups"),list) else ():
            if not isinstance(group,dict) or not isinstance(group.get("members"),list):
                continue
            b = group.get("representative")
            normalized = []
            for member in group["members"]:
                if isinstance(member,dict):
                    a = member.get("id")
                    item = convert(a,b,member)
                    if item is not None:
                        normalized.append({**item,"id":aliases[a]})
            if normalized:
                groups.append({"representative":aliases[b],"members":normalized})
        for conflict in answer["conflicts"] if isinstance(answer.get("conflicts"),list) else ():
            if isinstance(conflict,dict):
                a,b = conflict.get("a"),conflict.get("b")
                row = convert(a,b,conflict)
                if row is not None:
                    conflicts.append({**row,"a":aliases[a],"b":aliases[b]})
        return {"groups":groups,"conflicts":conflicts}

    def iterate(self, candidates, concepts, texts, reconciler, *, inherited=(), sources=None,
                settle=None, section="K0", plan_only=False):
        """Give each representative a primary cluster and investigate its plausible matches."""
        from ..io.clients import SemanticServiceUnavailable
        from .reconcile import scope_conflict, signature_compatibility

        started = time.perf_counter()
        budget = float(os.environ.get("POLICY_M2_OBSERVE_SECONDS","0")) if not plan_only else 0
        adjacency = {k:{} for k in concepts}
        original_edges = set()
        blocks, sizes = {}, {}
        for source, entries in candidates.candidates.items():
            for row in entries:
                target, score = row.target_local_id,row.fused()
                if not row.kind_compatible or score <= 0 or source == target:
                    continue
                if sources is not None and (source not in sources or target in sources):
                    continue
                original_edges.add(tuple(sorted((source,target))))
                left,right = concepts[source],concepts[target]
                compatibility,_ = signature_compatibility(left.signature,right.signature)
                if scope_conflict(left,right) or compatibility == "incompatible":
                    continue
                score=max(score,adjacency[source].get(target,0))
                adjacency[source][target]=adjacency[target][source]=score

        accepted, studied, sent, new_sent = set(), set(), set(), set()
        known, compared, primary = set(), set(), {}
        held_targets = {}
        counters = {"original_edges":len(original_edges),"inherited_proposals":len(inherited),
                    "new_batches":0,"replayed_batches":0,"new_prompt_tokens":0,"new_completion_tokens":0,
                    "replayed_prompt_tokens":0,"replayed_completion_tokens":0,"concept_rows_sent":0,
                    "new_concept_rows":0,"duplicate_judgements_eliminated":0,"rounds":0,
                    "primary_groups":0,"cross_groups":0,"cross_anchors":0,"expanded_anchors":0,
                    "mathematical_checks":0,"mathematical_merges":0}

        def remove(a,b):
            adjacency[a].pop(b,None)
            adjacency[b].pop(a,None)

        def contract(keep,drop):
            accepted.add(keep)
            if drop in studied:
                studied.add(keep)
            if drop in primary and keep not in primary:
                primary[keep]=primary[drop]
            remove(keep,drop)
            for target, score in list(adjacency[drop].items()):
                remove(drop,target)
                previous=adjacency[keep].get(target)
                if previous is not None:
                    counters["duplicate_judgements_eliminated"]+=1
                if (tuple(sorted((keep,target))) not in known
                    and target not in (reconciler.conflicts.get(keep, ()) if reconciler is not None else ())):
                    adjacency[keep][target]=adjacency[target][keep]=max(previous or 0,score)

        def apply(proposals):
            for row in proposals:
                if row.evidence_verified and row.relation in ("distinct","disjoint") and not row.guard:
                    pair=tuple(sorted((row.a,row.b)))
                    known.add(pair)
                    remove(*pair)
            if reconciler is not None:
                for keep,drop in reconciler.apply(proposals):
                    contract(keep,drop)

        math_started=time.perf_counter()
        apply(inherited)
        counters["inherited_reconciliation_s"]=time.perf_counter()-math_started
        math_started=time.perf_counter()
        mathematical, mathematical_pairs = [], set()
        # Probe at most one supported formal neighbor per defined representative.
        if reconciler is not None:
            for a in sorted(reconciler._definitions):
                if a not in adjacency or reconciler.union.find(a)!=a:
                    continue
                eligible=[b for b in adjacency[a] if b in reconciler._definitions]
                if not eligible:
                    continue
                b=max(eligible,key=lambda b:(adjacency[a][b],b))
                pair=tuple(sorted((a,b)))
                if pair in mathematical_pairs:
                    continue
                left,right=concepts[a],concepts[b]
                if left.scope != right.scope or not (left.source_refs and right.source_refs):
                    continue
                if (left.signature is None or right.signature is None
                    or left.signature.param_names()!=right.signature.param_names()):
                    continue
                mathematical_pairs.add(pair)
                verdict=reconciler._computed_relation(left,right)
                counters["mathematical_checks"]+=1
                if verdict is None or not verdict.proven:
                    continue
                compared.add(pair)
                if verdict.kind != "equivalent":
                    known.add(pair)
                    remove(*pair)
                if verdict.kind not in ("equivalent","disjoint","implies"):
                    continue
                proposal=Judgement(a,b,verdict.kind,direction=verdict.direction,evidence_verified=True,
                                   evidence_quote=left.source_refs[0].quote,
                                   reason="shared solver established the relation")
                previous=len(reconciler.members)
                apply([proposal])
                mathematical.append(proposal)
                counters["mathematical_merges"]+=previous-len(reconciler.members)

        counters["deterministic_math_s"]=time.perf_counter()-math_started
        counters["reconciliation_s"]=0.0

        def priority(a,b):
            return adjacency[a][b]*(1+len(adjacency[a].keys() & adjacency[b].keys()))

        def ordered(node, options):
            return sorted(options,key=lambda other:(-priority(node,other),other))

        def root_ids():
            return set(reconciler.members) if reconciler is not None else set(sources or ())

        def block(c):
            if c not in blocks:
                row=_concept_block(concepts[c],texts)
                row["role"]=concepts[c].role
                if concepts[c].signature:
                    row["signature"]=concepts[c].signature.model_dump(mode="json")
                row["evidence_quotes"]=list(dict.fromkeys(row["evidence_quotes"]))
                blocks[c]=row
                sizes[c]=len(json.dumps(row,ensure_ascii=False))+10
            return sizes[c]

        def primary_jobs():
            available=root_ids()-primary.keys()-accepted
            remaining={c for c in available if adjacency[c]}
            anchors=sorted(remaining,key=lambda a:(-max(adjacency[a].values()),a))
            for anchor in anchors:
                if anchor not in remaining:
                    continue
                remaining.remove(anchor)
                members, size, frontier={anchor},block(anchor),set(adjacency[anchor]) & remaining
                while frontier and len(members)<ASSIGNMENT_GROUP_SIZE:
                    nxt=min(frontier,key=lambda b:(-max(priority(a,b) for a in members if b in adjacency[a]),b))
                    frontier.remove(nxt)
                    cost=block(nxt)
                    if size+cost>GROUP_INPUT_BUDGET:
                        continue
                    size+=cost
                    members.add(nxt)
                    remaining.remove(nxt)
                    frontier.update(adjacency[nxt].keys() & remaining)
                if len(members)>1:
                    yield sorted(members),sorted((a,b) for a in members for b in adjacency[a].keys() & members if a<b),{}
                else:
                    primary.setdefault(anchor,-1)

        def cross_jobs(todo, extension=False):
            pool={}
            active=root_ids()
            ranks={a:max(adjacency[a].values(),default=0) for a in todo & active}
            # Each live wave needs only a local window; the plan walks the full schedule.
            ordered_anchors=sorted(ranks,key=lambda a:(-ranks[a],a))
            for anchor in ordered_anchors:
                if anchor not in active or not adjacency[anchor]:
                    continue
                options=[b for b in adjacency[anchor] if tuple(sorted((anchor,b))) not in compared
                         and (extension or primary.get(anchor,-1)<0 or primary.get(anchor)!=primary.get(b))]
                if options:
                    selected=ordered(anchor,options)[:ASSIGNMENT_OPTIONS]
                    held=held_targets.get(anchor) if extension else None
                    if held in adjacency[anchor] and held not in selected:
                        selected=[held,*selected[:ASSIGNMENT_OPTIONS-1]]
                    pool[anchor]=selected
                    if not plan_only and runtime_planned and len(pool)>=256:
                        break
            ranked=sorted(pool,key=lambda a:(-priority(a,pool[a][0]),a))
            unused=set(ranked)
            while unused:
                members,targets,size=set(),{},0
                for anchor in ranked:
                    if anchor not in unused or (targets and anchor in members):
                        continue
                    choices=pool[anchor]
                    fresh={anchor,*choices}-members
                    cost=sum(block(c) for c in fresh)
                    if targets and (size+cost>GROUP_INPUT_BUDGET or len(fresh)+len(members)>ASSIGNMENT_GROUP_SIZE):
                        continue
                    members.update(fresh)
                    size+=cost
                    targets[anchor]=choices
                    unused.remove(anchor)
                edges=sorted({tuple(sorted((a,b))) for a,opts in targets.items() for b in opts})
                yield sorted(members),edges,targets

        def initial_work():
            jobs=list(primary_jobs()) if reconciler is not None else []
            for number,(members,_,_) in enumerate(jobs,1):
                for c in members:
                    primary[c]=number
            rest=root_ids()-accepted
            cross=list(cross_jobs(rest))
            plan={"initial_representatives":len(root_ids()),"primary_groups":len(jobs),
                  "cross_groups_if_no_new_merges":len(cross),"cross_anchors_if_no_new_merges":sum(len(j[2]) for j in cross),
                  "preserved_candidate_edges":len(original_edges),
                  "inherited_reconciliation_s":counters["inherited_reconciliation_s"],
                  "deterministic_math_s":counters["deterministic_math_s"],
                  "mathematical_checks":counters["mathematical_checks"],
                  "mathematical_merges":counters["mathematical_merges"],
                  "planned_prompt_characters":sum(len(json.dumps(self._assignment_payload(j[0],j[2],blocks)[0],ensure_ascii=False,separators=(",",":"))) for j in jobs+cross)}
            primary.clear()
            return plan

        runtime_planned=False
        if plan_only:
            return [],initial_work()
        if self.store is not None:
            plan=initial_work()
            counters["planned_primary_groups"]=plan["primary_groups"]
            counters["planned_cross_anchors"]=plan["cross_anchors_if_no_new_merges"]
            self.store.event("judge.assignment_plan",section, plan)
        runtime_planned=True
        gate=os.environ.get("POLICY_M2_PLAN_APPROVAL_FILE") if section=="K0" else None
        if gate:
            waiting=time.monotonic()
            while not Path(gate).is_file():
                if time.monotonic()-waiting>300:
                    raise SemanticServiceUnavailable("assignment plan not authorized for observation")
                time.sleep(2)
            counters["planning_s"]=time.perf_counter()-started
            started=time.perf_counter()

        decisions=[*inherited,*mathematical]
        terminal={}
        previous_primary = 0
        cross_remaining = 0

        def checkpoint(phase, complete=False):
            counters.update({
                "representatives":len(root_ids()),
                "merged_concepts":len(concepts)-len(root_ids()) if reconciler is not None else 0,
                "studied_concepts":len(studied),
                "primary_remaining_concepts":sum(bool(adjacency[r]) for r in root_ids()-primary.keys()-accepted) if reconciler is not None else 0,
                "cross_remaining_anchors":cross_remaining,
                "cross_queue_active":phase in ("cross","extension"),
                "studied_originals":sum(len(reconciler.members[r]) for r in root_ids() if r in studied or r in accepted) if reconciler else len(studied & root_ids()),
                "retained_representative_edges":sum(map(len,adjacency.values()))//2,
                "distinct_concepts_sent":len(sent),
                "average_input_repeats":counters["concept_rows_sent"]/max(1,len(sent)),
                "average_new_input_repeats":counters["new_concept_rows"]/max(1,len(new_sent)),
                "distinct_independent":sum(terminal.get(r)=="independent" for r in root_ids()-accepted),
                "ambiguous_representatives":sum(terminal.get(r)=="ambiguous" for r in root_ids()-accepted),
                "elapsed_s":time.perf_counter()-started,
            })
            if self.store:
                self.store.event("judge.assignment_window",section, {**counters,"phase":phase})
                if complete:
                    self.store.write_artifact("judge",f"assignments.{section}.json",{
                        "stats":counters,"status":{r:("assigned" if r in accepted else terminal.get(r,"unresolved" if r in studied else "not_investigated")) for r in sorted(root_ids())},
                        "compared_pairs":sorted(compared),
                    })

        def execute(jobs, phase):
            nonlocal previous_primary
            if not jobs:
                return
            if budget and time.perf_counter()-started>=budget:
                checkpoint("observation_paused",True)
                raise SemanticServiceUnavailable("assignment observation paused at completed request boundary")
            def classify(job):
                return self._classify_assignment(job,blocks,concepts,phase)
            with ThreadPoolExecutor(max_workers=len(jobs)) as executor:
                results=list(executor.map(classify,jobs))
            for (members,edges,targets),(proposals,result,statuses,elapsed) in zip(jobs,results):
                mode="replayed" if result.get("replayed") else "new"
                counters[mode+"_batches"]+=1
                for field in ("prompt_tokens","completion_tokens"):
                    counters[mode+"_"+field]+=int(result.get("usage",{}).get(field) or 0)
                counters["concept_rows_sent"]+=len(members)
                sent.update(members)
                if mode=="new":
                    counters["new_concept_rows"]+=len(members)
                    new_sent.update(members)
                if phase=="primary":
                    previous_primary+=1
                    primary.update(dict.fromkeys(members,previous_primary))
                    counters["primary_groups"]+=1
                    studied.update(members)
                else:
                    counters["cross_groups"]+=1
                    counters["cross_anchors"]+=len(targets)
                    if phase=="extension":
                        counters["expanded_anchors"]+=len(targets)
                    studied.update(targets)
                    compared.update(edges)
                terminal.update(statuses)
                current=list(proposals.values())
                decisions.extend(current)
                if targets and reconciler is not None:
                    alternatives={}
                    rejected=set()
                    for row in current:
                        key=tuple(sorted((row.a,row.b)))
                        if row.evidence_verified and row.relation in ("distinct","disjoint") and not row.guard:
                            rejected.add(key)
                        if row.relation=="equivalent" and row.evidence_verified:
                            for anchor,other in ((row.a,row.b),(row.b,row.a)):
                                if other in targets.get(anchor,()):
                                    alternatives.setdefault(anchor,set()).add(other)
                    for anchor,others in alternatives.items():
                        if len(others)>1:
                            terminal[anchor]="ambiguous"
                            continue
                        winner=next(iter(others))
                        peak=adjacency[anchor].get(winner,0)
                        rivalry=any(
                            other!=winner and score>=peak and tuple(sorted((anchor,other))) not in rejected
                            for other,score in adjacency[anchor].items()
                            if other in targets[anchor] or tuple(sorted((anchor,other))) not in compared
                        )
                        if rivalry:
                            held_targets[anchor]=winner
                            terminal[anchor]="ambiguous"
                        elif terminal.get(anchor)=="ambiguous" and phase=="extension":
                            terminal.pop(anchor)
                    current=[j for j in current if j.relation!="equivalent"
                             or not any(terminal.get(c)=="ambiguous" for c in (j.a,j.b) if c in targets)]
                checks_started=time.perf_counter()
                apply(current)
                if settle is not None:
                    for anchor in targets:
                        rest={b for b in adjacency[anchor] if tuple(sorted((anchor,b))) not in compared}
                        if settle(anchor,decisions,rest):
                            accepted.add(anchor)
                        elif rest and any(j.evidence_verified and j.relation=="equivalent" and anchor in (j.a,j.b)
                                          for j in current):
                            terminal[anchor]="ambiguous"
                counters["reconciliation_s"]+=time.perf_counter()-checks_started
            counters["rounds"]+=1
            checkpoint(phase)

        if reconciler is not None:
            while True:
                jobs=[]
                for job in primary_jobs():
                    jobs.append(job)
                    if len(jobs)==4:
                        break
                if not jobs:
                    break
                execute(jobs,"primary")
        todo=root_ids()-accepted
        for phase in ("cross","extension"):
            if phase=="extension":
                todo={c for c in root_ids()-accepted if terminal.get(c)=="ambiguous"}
            while todo:
                jobs, occupied = [],set()
                for job in cross_jobs(todo, phase=="extension"):
                    members,_,targets=job
                    if occupied.intersection(members):
                        continue
                    jobs.append(job)
                    occupied.update(members)
                    if len(jobs)==4:
                        break
                if not jobs:
                    break
                todo.difference_update({c for _,_,targets in jobs for c in targets})
                cross_remaining=len(todo & (root_ids()-accepted))
                execute(jobs,phase)
                todo.intersection_update(root_ids()-accepted)
        checkpoint("finished",True)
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
