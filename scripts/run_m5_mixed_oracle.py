#!/usr/bin/env python3
"""R5-02: 混合 oracle 四配置实跑 (Issue #6 / R5-02).

Issue #6 的 R5-02 要求在同一冻结文本/事实/标注集上跑四种上游配置, 并报告
输入与上游失败:

| 配置                | 概念库 (ontology) | 规范 IR         | 角色           |
|---------------------|-------------------|-----------------|----------------|
| d_oracle            | gold              | gold            | 上界           |
| gold_ontology_auto_ir| gold             | 模型从原文编译  | 隔离 IR 环节    |
| auto_ontology_gold_ir| M1 自动构建      | gold            | 隔离本体环节    |
| d_auto              | M1 自动构建        | 模型从原文编译  | 完全自动        |

四组共用 tests/fixtures/m5_text_corpus.py 的冻结语料 (70 条查询 / 147 条条款),
其中: 条款原文由 gold IR 确定性渲染 (evaluation/textual.py), 背景事实与人工冻结
的期望结论直接取自冻结矩阵。因此四个配置的输入完全一致, 对照才成立。

**判定口径**: 每个配置都按 Doc/02 的五步协议求解, 再按 evaluation.classify
归类, 与冻结期望逐条比对。被拒收 / unknown / unsupported 全部留在分母里。

**full/slice 对拍**: 同一份实际输入下, 用依赖闭包切片与用全量规则各判一次,
结论必须一致; 不一致必须如实报告, 不得只报一致的那一侧。

**上游失败必须与"模型质量差"分开**: 自动本体与自动 IR 的失败 (抽取不到概念、
对齐失败、编译报错) 记在 upstream_failures 里, 相应配置的结论标 BLOCKED 或
按失败计入分母, 不得当成"缺口"当成业务结论。

纪律: 脚本拒绝 real=False 的确定性桩; 真实后端不可达时该配置标 BLOCKED。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy_comparison.evaluation.classify import classify  # noqa: E402
from policy_comparison.evaluation.mixed_oracle import (  # noqa: E402
    align_symbols,
    align_symbols_semantic,
    remap_facts,
    remap_norm,
)
from policy_comparison.evaluation.protocol import CompareProtocol  # noqa: E402
from policy_comparison.indexing.consistency import check_domain_consistency  # noqa: E402
from policy_comparison.indexing.index import DependencyIndex  # noqa: E402
from policy_comparison.indexing.slice import get_slice  # noqa: E402
from policy_comparison.schemas import (  # noqa: E402
    Disposition,
    Fact,
    Item,
    Norm,
    RegistrySnapshot,
    Side,
    SolverStatus,
    SourceSpan,
)
from tests.fixtures.m5_matrix import CONCEPTS  # noqa: E402
from tests.fixtures.m5_text_corpus import CORPUS, FINGERPRINT  # noqa: E402


#: gold 概念库 (冻结矩阵的概念表)。
GOLD_REGISTRY = RegistrySnapshot(revision=1, concepts=CONCEPTS)

#: 四种上游配置。
CONFIGS = ("d_oracle", "gold_ontology_auto_ir", "auto_ontology_gold_ir", "d_auto")


def _item(case_id: str, rule_id: str, text: str, side: Side) -> Item:
    return Item(
        id=case_id + "::" + rule_id,
        side=side,
        doc_id="m5-frozen",
        doc_version="v1",
        text=text,
        source_span=SourceSpan(start=0, end=len(text)),
        content_hash="m5-frozen",
    )


def _corpus_items(cases=None) -> list[Item]:
    """把冻结语料变成 Item 列表。

    *cases* 限定要编译的查询; 为 None 时用全部冻结语料。限制查询时必须同时
    限制条款, 否则 --limit 只会少判几条, 却仍要编译全部 147 条, 浪费一次
    真实模型全量编译。
    """
    items: list[Item] = []
    for case in (CORPUS if cases is None else cases):
        items.append(_item(case.id, case.target.rule_id, case.target.text, Side.EXTERNAL))
        for rule in case.internals:
            items.append(_item(case.id, rule.rule_id, rule.text, Side.INTERNAL))
    return items


def _build_auto_registry(items: list[Item]) -> dict:
    """用 M1 的自动流程从冻结原文构建概念库 (确定性规则抽取器)。

    这里用规则抽取器而不是 LLM 抽取器: 抽取器本身的召回能力属于 M1 的问题,
    在 R5-02 里换一个抽取器就会把两个变量混在一起。自动本体这一支测的是
    "概念库自动长出来以后, 上游 IR 还能不能被求解", 不是抽取器的上限。
    """
    from policy_comparison.ontology.pipeline import OntologyBuilder

    builder = OntologyBuilder()
    started = time.perf_counter()
    result = builder.build(items)
    snapshot = result.snapshot
    return {
        "snapshot": snapshot,
        "concepts": len(snapshot.concepts),
        "mentions": len(snapshot.mentions),
        "relations": len(snapshot.relations),
        "validated_relations": len(snapshot.validated_relations()),
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


def _compile_auto_ir(
    items: list[Item],
    registry: RegistrySnapshot,
    backend,
    semantic_encoder=None,
) -> dict:
    """用真实模型把冻结原文编译成 typed IR (auto IR 环节)。

    *semantic_encoder* 是真实语义服务 (路线 #1/#2): 受约束模式的候选概念
    由逐概念检索给出, 语义通道参与召回。传 None 时退化为纯词法候选, 但
    这一点必须在产物里如实记录, 不能把词法结果说成语义结果。
    """
    from policy_comparison.compiler.pipeline import MODE_REGISTRY, compile_item

    compiled: dict[str, list[Norm]] = {}
    errors: list[dict] = []
    prompt_tokens = 0
    completion_tokens = 0
    started = time.perf_counter()
    for item in items:
        pipeline = compile_item(
            item,
            registry,
            backend=backend,
            mode=MODE_REGISTRY,
            semantic_encoder=semantic_encoder,
        )
        result = pipeline.compile_result
        if result is None:
            errors.append({
                "item_id": item.id,
                "errors": list(pipeline.errors),
            })
            compiled[item.id] = []
            continue
        usage = pipeline.usage
        prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        compiled[item.id] = [r for r in result.rules]
    return {
        "compiled": compiled,
        "errors": errors,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


def _gold_case_inputs(case) -> tuple[Norm, list[Norm], tuple[Fact, ...]]:
    return case.target.gold, [r.gold for r in case.internals], tuple(case.facts)


def _auto_case_inputs(case, compiled: dict, registry: RegistrySnapshot, mapping: dict):
    """从自动编译的 IR 里取出这条查询的目标与内规。

    自动编译的 rule_id 形如 "<case>::<原 rule id>#<draft id>", 这里按前缀
    取回该条款编译出的全部规则; 取不到就算这条上游失败。
    """
    target_prefix = case.id + "::" + case.target.rule_id + "#"
    internal_prefixes = [case.id + "::" + r.rule_id + "#" for r in case.internals]
    targets = [n for rid, norms in compiled.items() if rid.startswith(target_prefix)
               for n in norms]
    internals: list[Norm] = []
    for prefix in internal_prefixes:
        internals.extend(n for rid, norms in compiled.items() if rid.startswith(prefix)
                         for n in norms)
    if not targets:
        return None, internals, ("目标条款没有编译出任何规则",)
    return targets[0], internals, ()


def _remap_case(case, registry: RegistrySnapshot, mapping: dict):
    """把 gold IR 与背景事实的符号换成自动本体的 id; 对不齐就按失败计。"""
    target, unmatched = remap_norm(case.target.gold, mapping)
    internals = []
    for rule in case.internals:
        remapped, sub = remap_norm(rule.gold, mapping)
        unmatched |= sub
        internals.append(remapped)
    facts, sub = remap_facts(case.facts, mapping)
    unmatched |= sub
    reasons = []
    if unmatched:
        reasons.append("符号无法对齐到自动本体: " + ", ".join(sorted(unmatched)))
    return target, internals, facts, reasons


def _run_config(
    name: str,
    cases,
    registry: RegistrySnapshot,
    protocol: CompareProtocol,
    mapping: dict | None = None,
    compiled: dict | None = None,
    facts_mode: str = "gold",
    upstream_notes: list | None = None,
) -> dict:
    """跑一种上游配置, 返回逐条结果与汇总。

    facts_mode 决定背景事实用哪一套符号空间:

    * ``gold``  : 事实原样使用 (事实里的符号就是 gold 概念 id);
    * ``remap`` : 事实符号按 mapping 换成自动本体 id, 对不齐的按失败计。
    """
    slice_rows: list[dict] = []
    full_rows: list[dict] = []
    for case in cases:
        reasons: list[str] = []
        facts = tuple(case.facts)
        if compiled is not None:
            target, internals, err = _auto_case_inputs(case, compiled, registry, mapping or {})
            if target is None:
                reasons.extend(err)
                target = case.target.gold
                internals = []
            if facts_mode == "remap":
                facts, sub = remap_facts(case.facts, mapping or {})
                if sub:
                    reasons.append(
                        "背景事实符号无法对齐到自动本体: " + ", ".join(sorted(sub))
                    )
        elif mapping is not None:
            target, internals, facts, reasons = _remap_case(case, registry, mapping or {})
        else:
            target, internals, facts = _gold_case_inputs(case)
            facts = tuple(case.facts)

        if reasons:
            row = {
                "id": case.id,
                "t_code": case.t_code,
                "expected_disposition": case.expected.get("disposition"),
                "actual_disposition": "upstream_failed",
                "actual_solver_status": "upstream_failed",
                "matches": False,
                "reason": "; ".join(reasons),
                "unresolved": [],
                "slice_completeness": "upstream_failed",
                "slice_rule_ids": [],
                "used_rule_ids": [],
                "consistency_status": "upstream_failed",
                "witness": {},
                "elapsed_ms": 0.0,
            }
            slice_rows.append(row)
            full_rows.append(dict(row))
            continue

        slice_rows.append(_judge_case(case, target, internals, facts, registry,
                                      protocol, use_slice=True))
        full_rows.append(_judge_case(case, target, internals, facts, registry,
                                     protocol, use_slice=False))

    return {
        "config": name,
        "summary": _summarise(slice_rows),
        "full_slice": _full_slice_agreement(slice_rows, full_rows),
        "rows": slice_rows,
        "full_rows": full_rows,
        "upstream_notes": list(upstream_notes or []),
    }

def _judge_case(
    case,
    target: Norm,
    internals: list[Norm],
    facts: tuple[Fact, ...],
    registry: RegistrySnapshot,
    protocol: CompareProtocol,
    use_slice: bool = False,
) -> dict:
    """对一条查询判定一次, 返回逐条结果。"""
    started = time.perf_counter()
    pool = list(internals)
    index = DependencyIndex.build(registry, pool, facts)
    slice_result = get_slice(target, index)
    if use_slice:
        wanted = set(slice_result.rule_ids)
        rules = [r for r in pool if r.rule_id in wanted]
    else:
        rules = list(pool)

    protocol_result = protocol.compare(target, rules, facts, snapshot=registry)
    unresolved = (
        tuple(str(u.reason) for u in target.unresolved)
        + tuple(protocol_result.background_unresolved)
    )
    if slice_result.completeness != "complete":
        unresolved = unresolved + (
            "切片完备性为 " + slice_result.completeness + ": "
            + "; ".join(slice_result.completeness_reasons),
        )
    outcome = classify(protocol_result, unresolved=unresolved)

    consistency = check_domain_consistency(
        pool, index, facts, target_id=target.rule_id, timeout_ms=protocol.timeout_ms
    )
    if not consistency.satisfiable and consistency.status == "unsat":
        outcome.disposition = Disposition.INCONSISTENT
        outcome.solver_status = SolverStatus.UNSAT
        outcome.witness = {}
        outcome.reason = "内规集合自身矛盾: " + consistency.reason

    expected = case.expected.get("disposition")
    return {
        "id": case.id,
        "t_code": case.t_code,
        "expected_disposition": expected,
        "actual_disposition": outcome.disposition.value,
        "actual_solver_status": outcome.solver_status.value,
        "matches": expected == outcome.disposition.value,
        "reason": outcome.reason,
        "unresolved": list(outcome.unresolved),
        "slice_completeness": slice_result.completeness,
        "slice_rule_ids": list(slice_result.rule_ids),
        "used_rule_ids": [r.rule_id for r in rules],
        "consistency_status": consistency.status,
        "witness": outcome.witness,
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


def _summarise(rows: list[dict]) -> dict:
    """汇总逐条结果。分母纪律: 上游失败与 unknown 都留在分母里。"""
    total = len(rows)
    upstream = [r for r in rows if r["actual_disposition"] == "upstream_failed"]
    graded = [r for r in rows if r["actual_disposition"] != "upstream_failed"]
    matched = sum(1 for r in graded if r["matches"])
    confusion: dict[str, dict[str, int]] = {}
    for row in rows:
        want = row["expected_disposition"] or "unset"
        got = row["actual_disposition"]
        confusion.setdefault(want, {})
        confusion[want][got] = confusion[want].get(got, 0) + 1
    unknown = sum(1 for r in graded if r["actual_disposition"] == "unknown")
    unsupported = sum(1 for r in graded if r["actual_disposition"] == "unsupported")
    automatic = len(graded) - unknown - unsupported
    return {
        "total": total,
        "upstream_failed": len(upstream),
        "graded": len(graded),
        "matched": matched,
        "agreement_over_graded": round(matched / len(graded), 4) if graded else None,
        "agreement_over_total": round(matched / total, 4) if total else None,
        "confusion": confusion,
        "unknown": unknown,
        "unsupported": unsupported,
        "automatic_coverage": round(automatic / len(graded), 4) if graded else None,
        "elapsed_ms": round(sum(r["elapsed_ms"] for r in rows), 2),
    }


def _full_slice_agreement(slice_rows: list[dict], full_rows: list[dict]) -> dict:
    """同一实际输入下, 切片与全量结论是否一致。"""
    by_id = {r["id"]: r for r in full_rows}
    diffs = []
    compared = 0
    for row in slice_rows:
        other = by_id.get(row["id"])
        if other is None:
            continue
        compared += 1
        if (
            row["actual_disposition"] != other["actual_disposition"]
            or row["actual_solver_status"] != other["actual_solver_status"]
        ):
            diffs.append({
                "id": row["id"],
                "slice": row["actual_disposition"],
                "full": other["actual_disposition"],
            })
    return {
        "compared": compared,
        "consistent": compared - len(diffs),
        "agreement": round((compared - len(diffs)) / compared, 4) if compared else None,
        "differences": diffs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="R5-02 混合 oracle 四配置实跑")
    parser.add_argument("--backend", default="pipechina-glm")
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout-ms", type=int, default=5000)
    parser.add_argument("--out", default="artifacts/local/m5/mixed_oracle.json")
    parser.add_argument("--cache-dir", default="artifacts/local/m5/llm_cache")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--alignment",
        choices=("exact", "semantic"),
        default="semantic",
        help="自动本体 -> gold 的符号对齐口径",
    )
    parser.add_argument("--semantic-endpoint", default=None)
    parser.add_argument("--align-min-score", type=float, default=-1.0)
    parser.add_argument("--align-min-margin", type=float, default=1.0)
    parser.add_argument(
        "--no-model",
        action="store_true",
        help="只跑不需要模型的配置 (d_oracle / auto_ontology_gold_ir)",
    )
    args = parser.parse_args()

    from policy_comparison.compiler.backends import build_pipechina_backends

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [c for c in configs if c not in CONFIGS]
    if unknown:
        parser.error("unknown configs: " + ", ".join(unknown))

    cases = list(CORPUS[: args.limit] if args.limit else CORPUS)
    protocol = CompareProtocol(timeout_ms=args.timeout_ms)

    backend = None
    if not args.no_model:
        backends = build_pipechina_backends()
        backend = backends.get(args.backend)
        if backend is None or not backend.real:
            print(json.dumps({"error": "backend unavailable or not real",
                              "requested": args.backend}))
            return 3
        if not args.no_cache:
            from policy_comparison.compiler.backends import CachedChatBackend

            backend = CachedChatBackend(backend, args.cache_dir)

    items = _corpus_items(cases)
    payload: dict = {
        "version": "m5-mixed-oracle-1.0.0",
        "corpus": {
            "queries": len(cases),
            "clauses": len(items),
            "fingerprint": FINGERPRINT,
            "source": "tests/fixtures/m5_text_corpus.py",
        },
        "backend": ({"name": backend.name, "model": backend.model} if backend else None),
        "configs": {},
        "blocked": [],
    }

    # 自动本体 (M1 自动构建) —— 两个 auto ontology 配置共用。
    auto = _build_auto_registry(items)
    auto_snapshot = auto["snapshot"]
    exact_alignment = align_symbols(
        list(GOLD_REGISTRY.concepts), list(auto_snapshot.concepts)
    )
    # 语义服务 (路线 #1/#2): 同时用于 (a) 自动本体 -> gold 的符号对齐, 与
    # (b) auto IR 编译时的候选概念召回。不可达时该环节标 BLOCKED, 不用
    # 词法哈希基线冒充语义结果。
    semantic_alignment = None
    semantic_encoder = None
    semantic_status: dict = {"enabled": False}
    if args.alignment == "semantic":
        from policy_comparison.ontology.semantic_service import (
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
        if not status.get("available"):
            semantic_status["blocked"] = True
            semantic_status["reason"] = "真实语义服务不可达; 不得退化为哈希基线"
        else:
            semantic_encoder = RemoteSemanticEncoder(config)
            semantic_alignment = align_symbols_semantic(
                list(GOLD_REGISTRY.concepts),
                list(auto_snapshot.concepts),
                semantic_encoder,
                min_score=args.align_min_score,
                min_margin=args.align_min_margin,
            )

    alignment = semantic_alignment if semantic_alignment is not None else exact_alignment
    payload["auto_ontology"] = {
        "concepts": auto["concepts"],
        "mentions": auto["mentions"],
        "relations": auto["relations"],
        "validated_relations": auto["validated_relations"],
        "elapsed_ms": auto["elapsed_ms"],
        "alignment_mode": args.alignment,
        "semantic_service": semantic_status,
        "alignment_exact": exact_alignment.to_dict(),
        "alignment": alignment.to_dict(),
    }
    if semantic_alignment is not None:
        payload["auto_ontology"]["alignment_semantic"] = semantic_alignment.to_dict()

    # auto IR (模型从冻结原文编译) —— 两个 auto IR 配置共用。
    compiled_gold: dict = {}
    compiled_auto: dict = {}
    if backend is not None:
        compiled_gold = _compile_auto_ir(
            items, GOLD_REGISTRY, backend, semantic_encoder=semantic_encoder
        )
        compiled_auto = _compile_auto_ir(
            items, auto_snapshot, backend, semantic_encoder=semantic_encoder
        )
        payload["auto_ir"] = {
            "gold_registry": {
                "clauses": len(compiled_gold["compiled"]),
                "errors": len(compiled_gold["errors"]),
                "prompt_tokens": compiled_gold["prompt_tokens"],
                "completion_tokens": compiled_gold["completion_tokens"],
                "elapsed_ms": compiled_gold["elapsed_ms"],
            },
            "auto_registry": {
                "clauses": len(compiled_auto["compiled"]),
                "errors": len(compiled_auto["errors"]),
                "prompt_tokens": compiled_auto["prompt_tokens"],
                "completion_tokens": compiled_auto["completion_tokens"],
                "elapsed_ms": compiled_auto["elapsed_ms"],
            },
        }

    for name in configs:
        if name == "d_oracle":
            payload["configs"][name] = _run_config(name, cases, GOLD_REGISTRY, protocol)
        elif name == "gold_ontology_auto_ir":
            if backend is None:
                payload["blocked"].append({"config": name,
                                           "reason": "auto IR 需要真实模型后端"})
                continue
            payload["configs"][name] = _run_config(
                name, cases, GOLD_REGISTRY, protocol,
                mapping={},
                compiled=compiled_gold["compiled"],
                facts_mode="gold",
                upstream_notes=compiled_gold["errors"],
            )
        elif name == "auto_ontology_gold_ir":
            payload["configs"][name] = _run_config(
                name, cases, auto_snapshot, protocol,
                mapping=alignment.mapping,
            )
        elif name == "d_auto":
            if backend is None:
                payload["blocked"].append({"config": name,
                                           "reason": "d_auto 需要真实模型后端"})
                continue
            payload["configs"][name] = _run_config(
                name, cases, auto_snapshot, protocol,
                mapping=alignment.mapping,
                compiled=compiled_auto["compiled"],
                facts_mode="remap",
                upstream_notes=compiled_auto["errors"],
            )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8"
    )
    summary = {
        name: {"summary": data["summary"], "full_slice": data["full_slice"]}
        for name, data in payload["configs"].items()
    }
    print(json.dumps({"corpus": payload["corpus"], "configs": summary,
                      "blocked": payload["blocked"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


