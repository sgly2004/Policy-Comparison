"""The A/B/C/D ablation of the M1 acceptance list (Issue #2).

Four arms are run on exactly the same items and against exactly the same
hand written gold; only the recall channels and the merge mode differ:

    A   exact / alias recall only                (no global repair)
    B   embedding recall only                    (no global repair)
    C   hybrid recall (the six channels merged)  (no global repair)
    D   C + the global repair (union-find, cycle check, de-duplication)

Every metric carries its numerator and its denominator.  Rejected and
undecided candidate pairs stay in the denominator of the conservative
variant, and the decided precision is reported next to it.  The unknown
rate is always reported together with the full recall.

The module takes the gold as *data* so that it does not depend on the test
package; ``tests/fixtures/m1_gold.py`` exports the gold in exactly the
format that :func:`load_gold` reads.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

from ..schemas import (
    InterpretationStatus,
    Item,
    RegistrySnapshot,
    RelationType,
    SourceSpan,
)
from ..hashing import hash_file, text_hash
from .classify import DeterministicJudge, LLMJudge, signature_conflict
from .llm import GatewayUnavailable
from .metrics import (
    b_cubed,
    candidate_recall_metrics,
    equivalent_precision_metrics,
    extraction_metrics,
    binding_metrics,
    merge_metrics,
    map_clusters_to_gold,
    pairwise_prf,
    unknown_rate,
)
from .pipeline import BuildResult, Decision, OntologyBuilder
from .types import Candidate, RecallChannel


@dataclass(frozen=True)
class ArmSpec:
    """The configuration of one arm."""

    arm: str
    description: str
    channels: tuple[RecallChannel, ...]
    merge_mode: str
    judge: str = "deterministic"
    provider: str = "glm"

    def to_dict(self) -> dict:
        return {
            "arm": self.arm,
            "description": self.description,
            "channels": [c.value for c in self.channels],
            "merge_mode": self.merge_mode,
            "judge": self.judge,
            "provider": self.provider,
        }


HYBRID: tuple[RecallChannel, ...] = RecallChannel.hybrid()

ARM_SPECS: dict[str, ArmSpec] = {
    "A": ArmSpec(
        arm="A",
        description="精确名与别名召回，无全局修复",
        channels=RecallChannel.exact_alias(),
        merge_mode="pairwise",
    ),
    "B": ArmSpec(
        arm="B",
        description="Embedding 召回，无全局修复",
        channels=RecallChannel.embedding_only(),
        merge_mode="pairwise",
    ),
    "C": ArmSpec(
        arm="C",
        description="六通道混合召回 + 关系判定，无全局修复",
        channels=HYBRID,
        merge_mode="pairwise",
    ),
    "S": ArmSpec(
        arm="S",
        description="真实语义 Embedding 召回 (Qwen3-Embedding-4B + 交叉编码重排), 无全局修复",
        channels=RecallChannel.semantic_only(),
        merge_mode="pairwise",
    ),
    "H": ArmSpec(
        arm="H",
        description="六通道混合召回 + 真实语义通道 + 关系判定 + 全局修复",
        channels=RecallChannel.hybrid_semantic(),
        merge_mode="checked",
    ),
    "D": ArmSpec(
        arm="D",
        description="C + 全局修复（union-find、环检查、去重）",
        channels=HYBRID,
        merge_mode="checked",
    ),
}


@dataclass(frozen=True)
class GoldData:
    """The gold of the evaluation, as data."""

    #: mention key -> gold equivalence class (the node and every node that is
    #: equivalent to it share one class)
    clusters: Mapping[str, str]
    #: mention key -> gold concept node id
    nodes: Mapping[str, str]
    #: gold node id -> its equivalence class
    node_components: Mapping[str, str]
    #: the gold pairs of concept nodes that carry the same meaning
    equivalent_pairs: Sequence[tuple[str, str]] = ()
    #: the number of gold mentions (the denominator of the binding metrics)
    mention_count: int = 0
    #: the gold mention records (id, item_id, surface, concept id)
    mentions: Sequence[dict] = ()


def mention_key(item_id: str, start: int, end: int) -> str:
    """The key of one mention occurrence (same convention as metrics)."""
    return item_id + "@" + str(start) + ":" + str(end)


def equivalence_components(
    nodes: Sequence[str], equivalent_pairs: Sequence[tuple[str, str]]
) -> dict:
    """The equivalence classes of the gold ontology.

    Two concept nodes that the gold marks as equivalent belong to the same
    class; the class is named after the smallest node id, so the result does
    not depend on the order of the pairs.
    """
    parent = {node: node for node in nodes}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for left, right in sorted(equivalent_pairs):
        for node in (left, right):
            parent.setdefault(node, node)
        a, b = find(left), find(right)
        if a != b:
            keep, drop = (a, b) if a <= b else (b, a)
            parent[drop] = keep
    return {node: find(node) for node in parent}


def load_gold(path: Path, split: str = "") -> tuple[list[Item], GoldData]:
    """Read the gold JSON and build the items and the gold data."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    items: list[Item] = []
    for raw in payload.get("items", []):
        if split and raw["split"] != split:
            continue
        text = raw["text"]
        items.append(
            Item(
                id=raw["id"],
                side="external",
                doc_id=raw.get("doc_id", raw["id"]),
                doc_version=raw.get("doc_version", "synthetic-1"),
                article_path=tuple(raw.get("article_path", ())),
                text=text,
                source_span=SourceSpan(start=0, end=len(text)),
                context=text,
                content_hash=text_hash(text),
            )
        )
    nodes: dict[str, str] = {}
    mentions = []
    for raw in payload.get("mentions", []):
        if split and raw["split"] != split:
            continue
        key = mention_key(raw["item_id"], int(raw["start"]), int(raw["end"]))
        nodes[key] = raw["concept_id"]
        raw = dict(raw)
        raw["key"] = key
        mentions.append(raw)
    equivalent_pairs = [
        (r["lhs"], r["rhs"])
        for r in payload.get("relations", [])
        if r.get("type") == "equivalent" and (not split or r["split"] == split)
    ]
    node_components = equivalence_components(
        sorted(set(nodes.values())), equivalent_pairs
    )
    clusters = {
        key: node_components.get(node, node) for key, node in nodes.items()
    }
    gold = GoldData(
        clusters=clusters,
        nodes=nodes,
        node_components=node_components,
        equivalent_pairs=equivalent_pairs,
        mention_count=len(mentions),
        mentions=mentions,
    )
    return items, gold


def _make_judge(spec: ArmSpec, *, cache_dir: str = ""):
    """The judge of an arm; the LLM judge needs the sanctioned gateway.

    Returns (judge, client); the client is None for the deterministic judge
    and carries the token accounting of the run.

    ``cache_dir`` 让 LLM 判定臂的响应落盘可回放: 判定臂的网关调用量在千级,
    中途被回收就会丢掉整轮结果, 因此必须可续跑。
    """
    if spec.judge == "llm":
        from .llm import GatewayClient

        client = GatewayClient(provider=spec.provider, cache_dir=cache_dir)
        if not client.available:
            raise RuntimeError(
                "the LLM judge was requested but no gateway key is present in the "
                "environment for provider " + spec.provider
            )
        return LLMJudge(client), client
    return DeterministicJudge(), None


def structural_gate(snapshot: RegistrySnapshot) -> dict:
    """The structural hard gates of the acceptance list.

    * every accepted mention must reference a valid concept id;
    * no illegal equivalence, no signature conflict and no logical edge
      without a source may enter the background theory B.
    """
    concepts = snapshot.concept_map()
    valid = set(concepts)
    redirects = {c.id: c.replaced_by for c in snapshot.concepts if c.replaced_by}
    invalid_references: list[dict] = []
    accepted = 0
    for mention in snapshot.mentions:
        cid = mention.concept_id
        if cid is None:
            continue
        accepted += 1
        if cid not in valid and cid not in redirects:
            invalid_references.append(
                {
                    "item_id": mention.item_id,
                    "surface": mention.surface,
                    "concept_id": cid,
                }
            )
    illegal: list[dict] = []
    sourceless: list[str] = []
    for relation in snapshot.validated_relations():
        lhs = concepts.get(relation.lhs)
        rhs = concepts.get(relation.rhs)
        if lhs is None or rhs is None:
            illegal.append(
                {"relation_id": relation.id, "reason": "端点不在注册表中"}
            )
            continue
        if relation.lhs == relation.rhs:
            illegal.append({"relation_id": relation.id, "reason": "自反逻辑边"})
        if not relation.evidence:
            sourceless.append(relation.id)
        if relation.type is RelationType.EQUIVALENT:
            reason = signature_conflict(lhs, rhs)
            if reason:
                illegal.append(
                    {"relation_id": relation.id, "reason": "签名冲突：" + reason}
                )
    return {
        "accepted_mentions": accepted,
        "invalid_references": len(invalid_references),
        "invalid_reference_samples": invalid_references[:10],
        "validated_logical_edges": len(snapshot.validated_relations()),
        "illegal_edges": len(illegal),
        "illegal_edge_samples": illegal[:10],
        "sourceless_edges": len(sourceless),
        "sourceless_edge_samples": sourceless[:10],
        "pass": (
            not invalid_references and not illegal and not sourceless
        ),
    }


@dataclass
class ArmResult:
    """Everything one arm produced."""

    spec: ArmSpec
    result: BuildResult
    metrics: dict = field(default_factory=dict)
    predictions: dict = field(default_factory=dict)
    candidates: dict = field(default_factory=dict)
    failures: list = field(default_factory=list)

    def to_dict(self, *, raw: bool = False) -> dict:
        summary = {
            "arm": self.spec.arm,
            "spec": self.spec.to_dict(),
            "metrics": self.metrics,
            "failures": self.failures,
        }
        if raw:
            summary.update(
                predictions=self.predictions,
                candidates=self.candidates,
                decisions=[decision.to_dict() for decision in self.result.decisions],
                review=list(self.result.delta.review_log),
                issues=[issue.model_dump(mode="json") for issue in self.result.delta.issues],
            )
        return summary


def cluster_fingerprint(predictions: Mapping[str, str]) -> str:
    """A stable fingerprint of a clustering (the order independent shape)."""
    groups: dict[str, list[str]] = {}
    for key, cluster in predictions.items():
        groups.setdefault(cluster, []).append(key)
    shape = sorted(tuple(sorted(members)) for members in groups.values())
    return json.dumps(shape, ensure_ascii=False, sort_keys=True)


def run_arm(
    spec: ArmSpec,
    items: Sequence[Item],
    gold: GoldData,
    *,
    k: int = 20,
    judge_k: Optional[int] = None,
    preserve_order: bool = False,
    semantic_encoder: Optional[object] = None,
    cache_dir: str = "",
    judge_workers: int = 1,
) -> ArmResult:
    """Run one arm and compute every metric of the acceptance list."""
    judge, client = _make_judge(spec, cache_dir=cache_dir)
    builder = OntologyBuilder(
        judge=judge,
        channels=list(spec.channels),
        k=k,
        judge_k=judge_k,
        merge_mode=spec.merge_mode,
        judge_workers=judge_workers,
        semantic_encoder=semantic_encoder,
    )
    started = time.perf_counter()
    result = builder.build(items, preserve_order=preserve_order)
    seconds = time.perf_counter() - started

    snapshot = result.snapshot

    system_keys = {
        mention_key(m.item_id, m.span.start, m.span.end): m.concept_id
        for m in snapshot.mentions
    }
    extracted = set(system_keys)
    pred = {
        key: system_keys[key]
        for key in gold.clusters
        if key in system_keys and system_keys[key]
    }

    candidates_by_mention: dict[str, list[str]] = {}
    for proposal in result.mentions:
        key = mention_key(proposal.item_id, proposal.span.start, proposal.span.end)
        candidates_by_mention[key] = [
            c.concept_id for c in result.candidates.get(proposal.id, [])
        ]

    mention_keys = {
        proposal.id: mention_key(proposal.item_id, proposal.span.start, proposal.span.end)
        for proposal in result.mentions
    }
    premerge = {
        mention_keys[proposal_id]: concept_id
        for proposal_id, concept_id in result.premerge_bindings.items()
    }
    gold_map = dict(gold.clusters)
    cluster_to_gold = map_clusters_to_gold(gold_map, pred)
    metrics = {
        "extraction": extraction_metrics(list(gold.mentions), extracted),
        "binding": binding_metrics(gold_map, pred, gold.mention_count),
        "candidate_recall": candidate_recall_metrics(
            gold.nodes,
            premerge,
            candidates_by_mention,
            list(gold.equivalent_pairs),
            k=k,
            node_components=gold.node_components,
        ),
        "equivalent_precision": equivalent_precision_metrics(
            result.decisions,
            gold_map,
            premerge,
            mention_keys,
        ),
        "pairwise": pairwise_prf(gold_map, pred),
        "b_cubed": b_cubed(gold_map, pred),
        "merge": merge_metrics(
            result.delta.merged, gold_map, premerge
        ),
        "unknown": unknown_rate(result.decisions),
        "structural": structural_gate(snapshot),
        "registry": {
            "concepts": len(snapshot.concepts),
            "mentions": len(snapshot.mentions),
            "relations": len(snapshot.relations),
            "validated_relations": len(snapshot.validated_relations()),
            "merged_clusters": len(result.delta.merged),
            "deprecated": len(result.delta.deprecated),
            "redirects": len(result.delta.redirects),
            "pending": len(result.delta.pending),
            "issues": len(result.delta.issues),
            "promoted_relations": len(result.delta.promoted_relations),
            "refused_relations": len(result.delta.refused_relations),
            "snapshot_hash": snapshot.snapshot_hash,
        },
        "cost": {
            "seconds": round(seconds, 3),
            "items": len(items),
            "mentions": len(result.mentions),
            "decisions": len(result.decisions),
            "llm": (
                client.usage.to_dict()
                if client is not None
                else {
                    "calls": 0,
                    "failures": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "seconds": 0.0,
                }
            ),
        },
    }

    failures: list[dict] = []
    for mention in gold.mentions:
        key = mention.get("key") or mention_key(
            mention["item_id"], int(mention["start"]), int(mention["end"])
        )
        gold_cluster = gold_map.get(key)
        if key not in extracted:
            failures.append(
                {
                    "kind": "missed_extraction",
                    "mention_id": mention.get("id", key),
                    "item_id": mention["item_id"],
                    "surface": mention.get("surface", ""),
                    "gold_concept": gold_cluster,
                }
            )
            continue
        bound = pred.get(key)
        if bound is None:
            failures.append(
                {
                    "kind": "missed_binding",
                    "mention_id": mention.get("id", key),
                    "item_id": mention["item_id"],
                    "surface": mention.get("surface", ""),
                    "gold_concept": gold_cluster,
                }
            )
            continue
        predicted_cluster = cluster_to_gold.get(bound)
        if predicted_cluster != gold_cluster:
            failures.append(
                {
                    "kind": "wrong_binding",
                    "mention_id": mention.get("id", key),
                    "item_id": mention["item_id"],
                    "surface": mention.get("surface", ""),
                    "gold_concept": gold_cluster,
                    "predicted_cluster": predicted_cluster,
                }
            )

    return ArmResult(
        spec=spec,
        result=result,
        metrics=metrics,
        predictions=pred,
        candidates=candidates_by_mention,
        failures=failures,
    )


def run_all_arms(
    items: Sequence[Item],
    gold: GoldData,
    *,
    arms: Sequence[str] = ("A", "B", "C", "D"),
    k: int = 20,
    judge_k: Optional[int] = None,
    semantic_encoder: Optional[object] = None,
    cache_dir: str = "",
    judge_workers: int = 1,
) -> dict:
    """Run every arm and return the machine readable report."""
    out: dict = {"arms": {}}
    for name in arms:
        spec = ARM_SPECS[name]
        arm = run_arm(
            spec, items, gold, k=k, judge_k=judge_k, semantic_encoder=semantic_encoder,
            cache_dir=cache_dir, judge_workers=judge_workers,
        )
        out["arms"][name] = arm.to_dict()
    return out


def compare_incremental_vs_batch(
    spec: ArmSpec,
    items: Sequence[Item],
    gold: GoldData,
    *,
    k: int = 20,
    judge_k: Optional[int] = None,
    seeds: Sequence[int] = (11, 23, 37),
    baseline: Optional[ArmResult] = None,
    semantic_encoder: Optional[object] = None,
    cache_dir: str = "",
    judge_workers: int = 1,
) -> dict:
    """Compare three actual incrementally applied batches in each input order."""
    batch = baseline or run_arm(
        spec, items, gold, k=k, judge_k=judge_k, semantic_encoder=semantic_encoder,
        cache_dir=cache_dir, judge_workers=judge_workers,
    )

    def bindings(snapshot: RegistrySnapshot) -> dict[str, str]:
        return {
            mention_key(m.item_id, m.span.start, m.span.end): m.concept_id
            for m in snapshot.mentions if m.concept_id is not None
        }

    batch_keys = bindings(batch.result.snapshot)
    baseline_cluster = cluster_fingerprint(batch_keys)
    runs = []
    for seed in seeds:
        order = list(items)
        random.Random(seed).shuffle(order)
        judge, client = _make_judge(spec, cache_dir=cache_dir)
        builder = OntologyBuilder(
            judge=judge, channels=list(spec.channels), k=k, judge_k=judge_k,
            merge_mode=spec.merge_mode, judge_workers=judge_workers,
        )
        batches = [order[len(order) * j // 3:len(order) * (j + 1) // 3] for j in range(3)]
        stages = []
        snapshot = RegistrySnapshot()
        started = time.perf_counter()
        for changed in batches:
            result = builder.update(snapshot, changed)
            snapshot = result.snapshot
            stages.append({
                "item_ids": [item.id for item in changed],
                "snapshot_hash": snapshot.snapshot_hash,
                "summary": result.delta.summary(),
                "timing": result.timing,
            })
        keys = bindings(snapshot)
        binding_differences = sorted(
            key for key in batch_keys.keys() | keys.keys()
            if batch_keys.get(key) != keys.get(key)
        )
        fingerprint = cluster_fingerprint(keys)
        baseline_concepts = set(batch.result.snapshot.concept_map())
        incremental_concepts = set(snapshot.concept_map())
        runs.append({
            "seed": seed,
            "seconds": time.perf_counter() - started,
            "batches": stages,
            "bindings_compared": len(batch_keys.keys() | keys.keys()),
            "binding_differences": binding_differences,
            "concepts_only_in_batch": sorted(baseline_concepts - incremental_concepts),
            "concepts_only_in_incremental": sorted(incremental_concepts - baseline_concepts),
            "fingerprint": fingerprint,
            "same_partition_as_batch": fingerprint == baseline_cluster,
            "pairwise": pairwise_prf(gold.clusters, keys),
            "b_cubed": b_cubed(gold.clusters, keys),
            "binding": binding_metrics(gold.clusters, keys, gold.mention_count),
            "structural": structural_gate(snapshot),
            "llm": client.usage.to_dict() if client else {"total_tokens": 0},
        })
    return {
        "arm": spec.arm,
        "batch_seconds": batch.result.timing["seconds"],
        "batch_fingerprint": baseline_cluster,
        "batch_snapshot_hash": batch.result.snapshot.snapshot_hash,
        "batches_per_seed": 3,
        "seeds": list(seeds),
        "runs": runs,
    }


def order_sensitivity(
    spec: ArmSpec,
    items: Sequence[Item],
    gold: GoldData,
    *,
    seeds: Sequence[int] = (11, 23, 37),
    k: int = 20,
    judge_k: Optional[int] = None,
    semantic_encoder: Optional[object] = None,
    cache_dir: str = "",
    judge_workers: int = 1,
) -> dict:
    """Run the same batch in three seeded orders and compare the outcome.

    Doc/01: the same batch is run in three seeded orders; the clustering and
    the conclusions are compared.  The order only matters for the pairwise
    arm C; the checked arm D must be order independent.
    """
    runs: list[dict] = []
    for seed in seeds:
        order = list(items)
        random.Random(seed).shuffle(order)
        arm = run_arm(
            spec, order, gold, k=k, judge_k=judge_k, preserve_order=True,
            semantic_encoder=semantic_encoder, cache_dir=cache_dir,
            judge_workers=judge_workers,
        )
        runs.append(
            {
                "seed": seed,
                "fingerprint": cluster_fingerprint(arm.predictions),
                "snapshot_hash": arm.result.snapshot.snapshot_hash,
                "concepts": len(arm.result.snapshot.concepts),
                "merged_clusters": len(arm.result.delta.merged),
                "pairwise_f1": arm.metrics["pairwise"]["f1"],
                "b_cubed_f1": arm.metrics["b_cubed"]["f1"],
                "equivalent_precision": arm.metrics["equivalent_precision"][
                    "precision_decided"
                ],
                "candidate_recall": arm.metrics["candidate_recall"]["pair_recall"],
            }
        )
    fingerprints = {run["fingerprint"] for run in runs}
    hashes = {run["snapshot_hash"] for run in runs}
    return {
        "arm": spec.arm,
        "merge_mode": spec.merge_mode,
        "seeds": list(seeds),
        "runs": runs,
        "distinct_clusterings": len(fingerprints),
        "distinct_snapshot_hashes": len(hashes),
        "order_independent": len(fingerprints) == 1 and len(hashes) == 1,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the ablation and write the machine readable report."""
    parser = argparse.ArgumentParser(prog="policy-comparison-m1-experiment")
    parser.add_argument("--gold", required=True, help="gold JSON of the evaluation")
    parser.add_argument("--out", help="write the metrics report as JSON")
    parser.add_argument("--raw-out", help="write full predictions and candidate decisions")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--arms", nargs="+", choices=tuple(ARM_SPECS), default=list(ARM_SPECS))
    parser.add_argument(
        "--semantic-endpoint",
        default=None,
        help=(
            "真实语义 Embedding 服务端点 (默认取 RETRIEVER_ENDPOINT)。"
            "提供后, S/H 臂会真正走服务器上的 Qwen3-Embedding-4B; "
            "不可达时这两臂标记 BLOCKED, 不退化为哈希基线。"
        ),
    )
    parser.add_argument("--k", type=int, default=20, help="candidates per mention")
    parser.add_argument("--judge", choices=["deterministic", "llm"], default="deterministic")
    parser.add_argument("--provider", choices=["glm", "deepseek"], default="glm")
    parser.add_argument("--seeds", nargs=3, type=int, default=[11, 23, 37])
    parser.add_argument("--incremental", action="store_true")
    parser.add_argument(
        "--judge-workers",
        type=int,
        default=1,
        help=(
            "关系判定的并发度。真实 LLM 判定单次约 20s, 串行跑完一臂的"
            "上千次判定需要数十小时; 并行只改吞吐不改结果 (判定输入与"
            "返回顺序均不变)。"
        ),
    )
    parser.add_argument(
        "--cache-dir",
        default="",
        help=(
            "LLM 判定臂的响应缓存目录; 为空表示不缓存。"
            "判定臂的网关调用量在千级, 必须可续跑。"
        ),
    )
    args = parser.parse_args(argv)

    items, gold = load_gold(Path(args.gold), "" if args.split == "all" else args.split)

    # 真实语义编码器: 只有 S/H 臂需要; 不可达时这两臂记 BLOCKED。
    semantic_encoder = None
    semantic_status: dict = {"enabled": False}
    needs_semantic = any(
        RecallChannel.SEMANTIC in ARM_SPECS[name].channels for name in args.arms
    )
    if needs_semantic:
        from .semantic_service import (
            RemoteSemanticEncoder,
            SemanticServiceConfig,
            ensure_endpoint,
        )

        config = SemanticServiceConfig(
            endpoint=args.semantic_endpoint
            or SemanticServiceConfig.from_env().endpoint
        )
        config, status = ensure_endpoint(config)
        semantic_status = {
            "enabled": bool(status.get("available")),
            "endpoint": config.endpoint,
            "model": status.get("model"),
            "source": status.get("source"),
            "tunnel": status.get("tunnel"),
        }
        if status.get("available"):
            semantic_encoder = RemoteSemanticEncoder(config)
        else:
            semantic_status["blocked"] = True
            semantic_status["reason"] = "真实语义服务不可达; 不得退化为哈希基线"
    report: dict = {
        "arms": {},
        "settings": {
            "k": args.k,
            "python": platform.python_version(),
            "judge": args.judge,
            "split": args.split,
            "gold_sha256": hash_file(args.gold),
            "item_ids": [item.id for item in items],
            "diagnostic_only": args.judge != "llm" or args.split != "test",
            "provider": args.provider,
            "items": len(items),
            "gold_mentions": gold.mention_count,
            "gold_equivalent_pairs": len(gold.equivalent_pairs),
            "semantic_service": semantic_status,
        },
    }
    raw_report: dict = {"arms": {}, "settings": report["settings"]}
    if args.k < 1:
        parser.error("--k must be positive")
    failed = False
    for name in args.arms:
        spec = ARM_SPECS[name]
        if args.judge == "llm" and name in {"C", "D", "H"}:
            spec = ArmSpec(
                arm=spec.arm,
                description=spec.description,
                channels=spec.channels,
                merge_mode=spec.merge_mode,
                judge=args.judge,
                provider=args.provider,
            )
        if RecallChannel.SEMANTIC in spec.channels and semantic_encoder is None:
            report["arms"][name] = {
                "status": "BLOCKED",
                "reason": semantic_status.get("reason", "真实语义服务不可达"),
                "channels": [c.value for c in spec.channels],
            }
            raw_report["arms"][name] = report["arms"][name]
            failed = True
            continue
        try:
            arm = run_arm(
                spec, items, gold, k=args.k, semantic_encoder=semantic_encoder,
                cache_dir=args.cache_dir, judge_workers=args.judge_workers,
            )
            report["arms"][name] = arm.to_dict()
            if args.raw_out:
                raw_report["arms"][name] = arm.to_dict(raw=True)
            report["arms"][name]["order_sensitivity"] = order_sensitivity(
                spec, items, gold, seeds=args.seeds, k=args.k,
                semantic_encoder=semantic_encoder, cache_dir=args.cache_dir,
                judge_workers=args.judge_workers,
            )
            if args.incremental:
                report["arms"][name]["incremental_vs_batch"] = compare_incremental_vs_batch(
                    spec, items, gold, k=args.k, seeds=args.seeds, baseline=arm,
                    semantic_encoder=semantic_encoder, cache_dir=args.cache_dir,
                    judge_workers=args.judge_workers,
                )
        except GatewayUnavailable as exc:
            report["interrupted"] = {"arm": name, "error": str(exc), "planned_arms": args.arms}
            raw_report["interrupted"] = report["interrupted"]
            failed = True
            break
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n", encoding="utf-8")
    if args.raw_out:
        target = Path(args.raw_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(raw_report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(text)
    return 3 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
