"""Metrics of the M1 experiment (Issue #2).

All metrics are computed with explicit numerators and denominators; nothing is
hidden and no sample is dropped:

* candidate recall@K -- over the gold equivalent pairs and over the gold
  mentions,
* decided-equivalent precision -- over the pairs the system decided as
  equivalent, and (conservatively) over every candidate pair,
* pairwise precision / recall / F1 -- over the mention pairs,
* B-cubed F1 -- over the mention clusters,
* error merge rate -- over the merges that were performed,
* missed extraction / missed binding, unknown rate.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from typing import Iterable, Mapping, Optional, Sequence


def mention_key(item_id: str, start: int, end: int) -> str:
    """Key of a mention occurrence."""
    return item_id + "@" + str(start) + ":" + str(end)


def cluster_pairs(assignment: Mapping[str, str]) -> set[frozenset[str]]:
    """All pairs of mentions that share a cluster."""
    groups: dict[str, list[str]] = defaultdict(list)
    for key, cluster in assignment.items():
        groups[cluster].append(key)
    out: set[frozenset[str]] = set()
    for members in groups.values():
        if len(members) < 2:
            continue
        for a, b in combinations(sorted(members), 2):
            out.add(frozenset((a, b)))
    return out


def pairwise_prf(
    gold: Mapping[str, str], pred: Mapping[str, str]
) -> dict:
    """Pairwise precision / recall / F1 over the mention pairs."""
    gold_pairs = cluster_pairs(gold)
    pred_pairs = cluster_pairs(pred)
    tp = len(gold_pairs & pred_pairs)
    fp = len(pred_pairs - gold_pairs)
    fn = len(gold_pairs - pred_pairs)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "gold_pairs": len(gold_pairs),
        "pred_pairs": len(pred_pairs),
    }


def b_cubed(gold: Mapping[str, str], pred: Mapping[str, str]) -> dict:
    """B-cubed precision / recall / F1 over the mention clusters."""
    keys = sorted(set(gold) | set(pred))
    if not keys:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "n": 0}
    gold_groups: dict[str, list[str]] = defaultdict(list)
    pred_groups: dict[str, list[str]] = defaultdict(list)
    for key in keys:
        if key in gold:
            gold_groups[gold[key]].append(key)
        if key in pred:
            pred_groups[pred[key]].append(key)
    precisions: list[float] = []
    recalls: list[float] = []
    for key in keys:
        pred_cluster = pred.get(key)
        gold_cluster = gold.get(key)
        pred_members = pred_groups.get(pred_cluster, []) if pred_cluster else []
        gold_members = gold_groups.get(gold_cluster, []) if gold_cluster else []
        overlap = sum(
            1
            for other in pred_members
            if gold.get(other) is not None and gold.get(other) == gold_cluster
        )
        precisions.append(overlap / len(pred_members) if pred_members else 0.0)
        recalls.append(overlap / len(gold_members) if gold_members else 0.0)
    precision = sum(precisions) / len(precisions)
    recall = sum(recalls) / len(recalls)
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "n": len(keys),
    }


def resolve_cluster(concept_id: str, concept_clusters: Optional[Mapping[str, str]]) -> str:
    """Follow the redirects of a concept id to its surviving cluster.

    A concept that was merged away keeps its id in the decision log but no
    longer appears in the mention mapping; without this resolution every
    decision about a merged concept would be counted as wrong.
    """
    if not concept_clusters:
        return concept_id
    seen: set[str] = set()
    while concept_id in concept_clusters and concept_id not in seen:
        seen.add(concept_id)
        concept_id = concept_clusters[concept_id]
    return concept_id


def map_clusters_to_gold(
    gold: Mapping[str, str], pred: Mapping[str, str]
) -> dict[str, str]:
    """Map every predicted cluster onto the gold cluster it mostly covers."""
    votes: dict[str, Counter] = defaultdict(Counter)
    for key, cluster in pred.items():
        gold_cluster = gold.get(key)
        if gold_cluster is not None:
            votes[cluster][gold_cluster] += 1
    out: dict[str, str] = {}
    for cluster, counter in votes.items():
        out[cluster] = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return out


@dataclass
class ArmMetrics:
    """Every number of one arm, with its numerator and denominator."""

    arm: str = ""
    extraction_recall: dict = field(default_factory=dict)
    binding: dict = field(default_factory=dict)
    candidate_recall: dict = field(default_factory=dict)
    equivalent_precision: dict = field(default_factory=dict)
    pairwise: dict = field(default_factory=dict)
    b_cubed: dict = field(default_factory=dict)
    merge: dict = field(default_factory=dict)
    unknown: dict = field(default_factory=dict)
    cost: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "arm": self.arm,
            "extraction_recall": self.extraction_recall,
            "binding": self.binding,
            "candidate_recall": self.candidate_recall,
            "equivalent_precision": self.equivalent_precision,
            "pairwise": self.pairwise,
            "b_cubed": self.b_cubed,
            "merge": self.merge,
            "unknown": self.unknown,
            "cost": self.cost,
            "extra": self.extra,
        }


def extraction_metrics(
    gold_mentions: Sequence[dict], extracted_keys: Iterable[str]
) -> dict:
    """Missed extraction: gold mentions the extractor did not produce."""
    extracted = set(extracted_keys)
    total = len(gold_mentions)
    hit = sum(1 for g in gold_mentions if g["key"] in extracted)
    return {
        "hit": hit,
        "total": total,
        "missed": total - hit,
        "recall": round(hit / total, 6) if total else 0.0,
    }


def binding_metrics(
    gold: Mapping[str, str],
    pred: Mapping[str, str],
    gold_total: int,
) -> dict:
    """Missed binding: extracted mentions that are bound to the wrong concept.

    The gold clusters are the *equivalence classes* of the gold ontology, so
    a mention is bound correctly when the cluster the system assigned to it
    covers the same gold class -- the system may have picked another concept
    of the same class.
    """
    cluster_to_gold = map_clusters_to_gold(gold, pred)
    correct = 0
    wrong = 0
    for key, gold_cluster in gold.items():
        pred_cluster = pred.get(key)
        if pred_cluster is None:
            wrong += 1
            continue
        if cluster_to_gold.get(pred_cluster) == gold_cluster:
            correct += 1
        else:
            wrong += 1
    total = gold_total or len(gold)
    return {
        "correct": correct,
        "wrong": wrong,
        "gold_mentions": total,
        "precision": round(correct / (correct + wrong), 6) if (correct + wrong) else 0.0,
        "recall": round(correct / total, 6) if total else 0.0,
    }


def candidate_recall_metrics(
    gold_nodes: Mapping[str, str],
    premerge: Mapping[str, str],
    candidates_by_mention: Mapping[str, Sequence[str]],
    gold_equivalent_pairs: Sequence[tuple[str, str]],
    k: int = 20,
    node_components: Optional[Mapping[str, str]] = None,
    ks: Sequence[int] = (1, 5, 10, 20),
) -> dict:
    """Measure retrieval against the raw entry carrying the opposite gold node.

    Redirects produced by the ablation are deliberately excluded. One pair in
    a chain cannot be credited for retrieval of some other pair in that chain.
    """
    candidate_nodes: dict[str, set[str]] = {}
    for key, node in gold_nodes.items():
        if key in premerge:
            candidate_nodes.setdefault(premerge[key], set()).add(node)
    hits = set()
    mention_hits = 0
    components = node_components or {}
    for key, node in gold_nodes.items():
        targets = {
            other
            for cid in candidates_by_mention.get(key, ())[:k]
            for other in candidate_nodes.get(cid, ())
        }
        mention_hits += any(
            other != node and components.get(other, other) == components.get(node, node)
            for other in targets
        )
        hits.update(tuple(sorted((node, other))) for other in targets)
    missed_pairs = [pair for pair in gold_equivalent_pairs if tuple(sorted(pair)) not in hits]
    pair_hits = len(gold_equivalent_pairs) - len(missed_pairs)
    return {
        "k": k,
        "mention_hit": mention_hits,
        "mention_total": len(gold_nodes),
        "mention_recall": mention_hits / len(gold_nodes) if gold_nodes else 0.0,
        "pair_hit": pair_hits,
        "missed_pairs": missed_pairs,
        "pair_total": len(gold_equivalent_pairs),
        "pair_recall": pair_hits / len(gold_equivalent_pairs) if gold_equivalent_pairs else 0.0,
        "by_k": candidate_recall_by_k(
            gold_nodes,
            premerge,
            candidates_by_mention,
            list(gold_equivalent_pairs),
            ks=ks,
            node_components=node_components,
        ),
    }


def candidate_recall_by_k(
    gold_nodes: Mapping[str, str],
    premerge: Mapping[str, str],
    candidates_by_mention: Mapping[str, Sequence[str]],
    gold_equivalent_pairs: Sequence[tuple[str, str]],
    *,
    ks: Sequence[int] = (1, 5, 10, 20),
    node_components: Optional[Mapping[str, str]] = None,
) -> dict:
    """逐 mention 的 candidate recall@1/5/10/20 分档 (Issue #2 / R1-02)。

    合同要求逐档报告 recall@K; 每一档都给出分子/分母, 拒绝项与未命中
    保留在分母内, 不做剔除。
    """
    out: dict = {}
    for k in ks:
        single = _candidate_recall_at_k(
            gold_nodes,
            premerge,
            candidates_by_mention,
            gold_equivalent_pairs,
            k=k,
            node_components=node_components,
        )
        out[str(k)] = {
            "mention_hit": single["mention_hit"],
            "mention_total": single["mention_total"],
            "mention_recall": single["mention_recall"],
            "pair_hit": single["pair_hit"],
            "pair_total": single["pair_total"],
            "pair_recall": single["pair_recall"],
        }
    return out


def _candidate_recall_at_k(
    gold_nodes: Mapping[str, str],
    premerge: Mapping[str, str],
    candidates_by_mention: Mapping[str, Sequence[str]],
    gold_equivalent_pairs: Sequence[tuple[str, str]],
    *,
    k: int,
    node_components: Optional[Mapping[str, str]] = None,
) -> dict:
    """单档 recall@K 的内部实现 (不递归调用对外函数)。"""
    candidate_nodes: dict[str, set[str]] = {}
    for key, node in gold_nodes.items():
        if key in premerge:
            candidate_nodes.setdefault(premerge[key], set()).add(node)
    hits = set()
    mention_hits = 0
    components = node_components or {}
    for key, node in gold_nodes.items():
        targets = {
            other
            for cid in candidates_by_mention.get(key, ())[:k]
            for other in candidate_nodes.get(cid, ())
        }
        mention_hits += any(
            other != node and components.get(other, other) == components.get(node, node)
            for other in targets
        )
        hits.update(tuple(sorted((node, other))) for other in targets)
    pair_hits = sum(1 for pair in gold_equivalent_pairs if tuple(sorted(pair)) in hits)
    return {
        "k": k,
        "mention_hit": mention_hits,
        "mention_total": len(gold_nodes),
        "mention_recall": mention_hits / len(gold_nodes) if gold_nodes else 0.0,
        "pair_hit": pair_hits,
        "pair_total": len(gold_equivalent_pairs),
        "pair_recall": pair_hits / len(gold_equivalent_pairs) if gold_equivalent_pairs else 0.0,
    }


def equivalent_precision_metrics(
    decisions: Sequence,
    gold: Mapping[str, str],
    premerge: Mapping[str, str],
    mention_keys: Mapping[str, str],
) -> dict:
    """Check decided equivalences against source and candidate gold identities."""
    candidate_classes: dict[str, set[str]] = {}
    for key, cid in premerge.items():
        if key in gold:
            candidate_classes.setdefault(cid, set()).add(gold[key])
    decided = [decision for decision in decisions if decision.relation == "equivalent"]
    correct = 0
    unknown = 0
    errors = []
    for decision in decided:
        source = gold.get(mention_keys.get(decision.mention_id, ""))
        targets = candidate_classes.get(decision.candidate_id, set())
        if source is None or not targets:
            unknown += 1
        elif targets == {source}:
            correct += 1
        else:
            errors.append({
                "mention_id": decision.mention_id,
                "candidate_id": decision.candidate_id,
                "source_gold": source,
                "candidate_classes": sorted(targets),
            })
    total = len(decisions)
    return {
        "decided_equivalent": len(decided),
        "correct": correct,
        "wrong": len(decided) - correct - unknown,
        "unannotated": unknown,
        "errors": errors,
        "precision_decided": correct / len(decided) if decided else None,
        "candidate_pairs": total,
        "precision_all_candidate_pairs": correct / total if total else None,
    }


def merge_metrics(
    merges: Sequence,
    gold: Mapping[str, str],
    premerge: Mapping[str, str],
) -> dict:
    """Count the merge records that join two distinct gold classes."""
    classes: dict[str, set[str]] = {}
    for key, cid in premerge.items():
        if key in gold:
            classes.setdefault(cid, set()).add(gold[key])
    wrong = 0
    unannotated = 0
    for merge in merges:
        members = [classes.get(cid, set()) for cid in merge.members]
        wrong += len(set().union(*members)) > 1
        unannotated += any(not member for member in members)
    total = len(merges)
    return {
        "merges": total,
        "wrong_merges": wrong,
        "partially_unannotated": unannotated,
        "wrong_merge_rate": wrong / total if total else None,
    }


def unknown_rate(decisions: Sequence) -> dict:
    """Share of the candidate decisions that stayed undecided."""
    total = len(decisions)
    unknown = sum(1 for d in decisions if d.relation == "unknown")
    related = sum(1 for d in decisions if d.relation == "related")
    validated = sum(1 for d in decisions if d.status == "validated")
    return {
        "decisions": total,
        "unknown": unknown,
        "unknown_rate": round(unknown / total, 6) if total else 0.0,
        "related": related,
        "validated": validated,
    }
