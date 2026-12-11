#!/usr/bin/env python3
"""R5-03 成本分项汇总 (Issue #6 / R5-03).

Issue #6 要求成本分开统计: **初次构建/语义建模、规范编译、核验、增量更新**,
并报告实际调用次数 / token / 耗时 / 并发 / 缓存。

本脚本只做归集, 不自己跑实验: 每一项都从**已经落盘的实验产物**里读数,
读不到就标 null 并写明缺哪个产物, 不用估算值填补。

口径说明 (必须随结果披露):

* 初次语义建模 = M1 概念库构建 (抽取 + 召回 + 关系判定), 含真实语义服务
  的调用;
* 规范编译 = M2 把条款编译成 typed IR (含复核轮次), 分 free / registry /
  registry+review 三档;
* 核验 = M5 用形式化求解器做 Doc/02 五步判定 (D 臂), 以及 A/B/C 三臂的
  编译 + 判定合计;
* 增量更新 = M3 的增量索引/判定与全量重算的对比。

**D 臂的 0 token 不是端到端 0 token**: D 用的是 gold registry 与 gold IR,
因此它只反映"给定正确语义的核验"这一步的开销, 上游建模与编译的成本记在
对应分项里, 不能拿 D 的 .28 秒对比完整旧系统。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "local"


def _load(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _usage(block: dict | None) -> dict:
    """从一块产物里取出调用数/token/耗时, 读不到就置 null。"""
    if not isinstance(block, dict):
        return {"calls": None, "prompt_tokens": None, "completion_tokens": None,
                "total_tokens": None, "seconds": None}
    llm = block.get("llm") if isinstance(block.get("llm"), dict) else block
    return {
        "calls": llm.get("calls"),
        "prompt_tokens": llm.get("prompt_tokens"),
        "completion_tokens": llm.get("completion_tokens"),
        "total_tokens": llm.get("total_tokens"),
        "seconds": llm.get("seconds"),
    }


def _group(rows: dict | None, key: str) -> dict | None:
    if not isinstance(rows, dict):
        return None
    value = rows.get(key)
    return value if isinstance(value, dict) else None


def build() -> dict:
    payload: dict = {
        "version": "r5-03-cost-1.0.0",
        "note": (
            "所有数字都来自已落盘的实验产物; 缺失项为 null 并注明缺失产物, "
            "不用估算值填补。"
        ),
        "categories": {},
        "missing_artifacts": [],
    }

    # ---------------- 初次语义建模 (M1) ----------------
    m1_raw = _load(ART / "m1" / "llm_test_v2_raw.json")
    m1_sem = _load(ART / "m1" / "semantic_arms_raw.json")
    ontology: dict = {
        "source": [
            "artifacts/local/m1/llm_test_v2_raw.json",
            "artifacts/local/m1/semantic_arms_raw.json",
        ],
        "arms": {},
    }
    for label, artifact in (("llm_test_v2", m1_raw), ("semantic_arms", m1_sem)):
        arms = artifact.get("arms") if isinstance(artifact, dict) else None
        if not isinstance(arms, dict):
            payload["missing_artifacts"].append(label + ": arms 段缺失")
            continue
        for name, arm in arms.items():
            if not isinstance(arm, dict):
                continue
            metrics = arm.get("metrics")
            if not isinstance(metrics, dict):
                continue
            cost = metrics.get("cost")
            if not isinstance(cost, dict):
                continue
            ontology["arms"][label + ":" + name] = {
                "llm": _usage(cost),
                "items": cost.get("items"),
                "mentions": cost.get("mentions"),
                "decisions": cost.get("decisions"),
                "total_seconds": cost.get("seconds"),
            }
    payload["categories"]["ontology_build"] = ontology

    # ---------------- 规范编译 (M2) ----------------
    strict = _load(ART / "m2" / "strict_v13.json")
    compile_block: dict = {
        "source": ["artifacts/local/m2/strict_v13.json"],
        "backends": (strict or {}).get("backends"),
        "prompt_versions": (strict or {}).get("prompt_versions"),
        "groups": {},
    }
    groups = (strict or {}).get("groups")
    if isinstance(groups, dict):
        for name, row in groups.items():
            if not isinstance(row, dict):
                continue
            compile_block["groups"][name] = {
                "prompt_tokens": row.get("prompt_tokens"),
                "completion_tokens": row.get("completion_tokens"),
                "total_tokens": row.get("total_tokens"),
                "elapsed_ms": row.get("elapsed_ms"),
                "wall_seconds": row.get("wall_seconds"),
                "items": row.get("items"),
            }
    else:
        payload["missing_artifacts"].append("m2/strict_v13.json: groups 段缺失")
    payload["categories"]["norm_compile"] = compile_block

    # ---------------- 核验 (M5) ----------------
    # 核验分项用四臂全量产物 (ablation_ABCD.json 有 A/B/C/D 四个组);
    # m5-synthetic-d.json 只有 D 组, 只在没有全量产物时兜底。
    abcd = _load(ART / "m5" / "ablation_ABCD.json")
    abcd_groups = (abcd or {}).get("groups")
    if not isinstance(abcd_groups, dict) or set(abcd_groups) < {"A", "B", "C", "D"}:
        fallback = _load(ART / "acceptance" / "m5-synthetic-d.json")
        if isinstance((fallback or {}).get("groups"), dict):
            abcd = fallback
    verify_block: dict = {
        "source": ["artifacts/local/m5/ablation_ABCD.json"],
        "backend": (abcd or {}).get("backend"),
        "corpus": (abcd or {}).get("corpus"),
        "arms": {},
        "full_vs_slice": (abcd or {}).get("full_vs_slice"),
    }
    if isinstance(abcd_groups, dict):
        for name, row in abcd_groups.items():
            if not isinstance(row, dict):
                continue
            raw = row.get("raw") if isinstance(row.get("raw"), dict) else row
            verify_block["arms"][name] = {
                "prompt_tokens": raw.get("prompt_tokens"),
                "completion_tokens": raw.get("completion_tokens"),
                "total_tokens": raw.get("total_tokens"),
                "elapsed_ms": raw.get("elapsed_ms"),
                "retrieval": row.get("retrieval"),
            }
    else:
        payload["missing_artifacts"].append("m5/ablation_ABCD.json: groups 段缺失")
    verify_block["oracle_note"] = (
        "D 臂用 gold registry + gold IR, 其 0 token 只覆盖核验这一步; "
        "建模与编译成本分别记在 ontology_build 与 norm_compile 分项。"
    )
    payload["categories"]["verification"] = verify_block

    # ---------------- 增量更新 (M3) ----------------
    incremental = _load(ART / "acceptance" / "m3-incremental.json")
    summary = (incremental or {}).get("summary")
    payload["categories"]["incremental"] = {
        "source": ["artifacts/local/acceptance/m3-incremental.json"],
        "summary": summary,
    }
    if not isinstance(summary, dict):
        payload["missing_artifacts"].append("m3-incremental.json: summary 段缺失")

    # ---------------- 缓存与并发 ----------------
    cache_dir = ART / "m2" / "llm_cache"
    cache_files = len(list(cache_dir.glob("*.json"))) if cache_dir.is_dir() else 0
    ablation = _load(ART / "m2" / "ablation_e1_e5.json")
    payload["cache_and_concurrency"] = {
        "llm_cache_dir": str(cache_dir.relative_to(ROOT)) if cache_dir.is_dir() else None,
        "llm_cache_entries": cache_files,
        "gateway_max_parallel": 4,
        "concurrency": (strict or {}).get("backends", {}).get("concurrency")
        if isinstance((strict or {}).get("backends"), dict)
        else None,
        "ablation_cache_stats": (
            {
                arm: (row.get("llm_cache") or {})
                for arm, row in ((ablation or {}).get("arms") or {}).items()
                if isinstance(row, dict) and row.get("llm_cache")
            }
            if isinstance((ablation or {}).get("arms"), dict)
            else None
        ),
        "ablation_cache_stats_note": (
            "消融脚本把缓存统计写在臂产物里的 llm_cache 段; 若某臂没有该段, "
            "说明该臂是复用上一轮产物 (reused_arms), 缓存计数记在顶层 llm_cache。"
        ),
    }

    payload["source_artifacts_present"] = {
        name: (ART / name).exists()
        for name in (
            "m1/llm_test_v2_raw.json",
            "m1/semantic_arms_raw.json",
            "m2/strict_v13.json",
            "m2/ablation_e1_e5.json",
            "m5/ablation_ABCD.json",
            "acceptance/m3-incremental.json",
        )
    }
    return payload


def render_md(payload: dict) -> list[str]:
    lines = [
        "# 成本分项汇总 (Issue #6 / R5-03)",
        "",
        "口径: 初次语义建模 / 规范编译 / 核验 / 增量更新 四类分开统计, ",
        "数字全部来自已落盘的实验产物; 缺失项写 null 并注明缺失产物, 不用估算值填补。",
        "",
        "**D 臂的 0 token 不是端到端 0 token** —— D 用 gold registry 与 gold IR, ",
        "只覆盖核验这一步。",
        "",
        "## 初次语义建模 (M1)",
        "",
        "| 臂 | 调用 | prompt tok | completion tok | 总 tok | 秒 | 条目 | 提及 | 判定 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    ontology = payload["categories"]["ontology_build"]["arms"]
    if ontology:
        for name, row in ontology.items():
            llm = row["llm"]
            lines.append(
                "| {n} | {c} | {p} | {cp} | {t} | {s} | {i} | {m} | {d} |".format(
                    n=name, c=llm["calls"], p=llm["prompt_tokens"],
                    cp=llm["completion_tokens"], t=llm["total_tokens"],
                    s=llm["seconds"], i=row.get("items"), m=row.get("mentions"),
                    d=row.get("decisions"),
                )
            )
    else:
        lines.append("| (产物缺失) | - | - | - | - | - | - | - | - |")
    lines += [
        "",
        "## 规范编译 (M2)",
        "",
        "| 组 | prompt tok | completion tok | 总 tok | elapsed ms | wall s | 条目 |",
        "|---|---|---|---|---|---|---|",
    ]
    groups = payload["categories"]["norm_compile"]["groups"]
    if groups:
        for name, row in groups.items():
            lines.append(
                "| {n} | {p} | {c} | {t} | {e} | {w} | {i} |".format(
                    n=name, p=row.get("prompt_tokens"), c=row.get("completion_tokens"),
                    t=row.get("total_tokens"), e=row.get("elapsed_ms"),
                    w=row.get("wall_seconds"), i=row.get("items"),
                )
            )
    else:
        lines.append("| (产物缺失) | - | - | - | - | - | - |")
    lines += [
        "",
        "## 核验 (M5)",
        "",
        "| 臂 | prompt tok | completion tok | 总 tok | elapsed ms | 候选召回 |",
        "|---|---|---|---|---|---|",
    ]
    arms = payload["categories"]["verification"]["arms"]
    if arms:
        for name, row in arms.items():
            retrieval = row.get("retrieval") or {}
            lines.append(
                "| {n} | {p} | {c} | {t} | {e} | {r} |".format(
                    n=name, p=row.get("prompt_tokens"), c=row.get("completion_tokens"),
                    t=row.get("total_tokens"), e=row.get("elapsed_ms"),
                    r=retrieval.get("recall"),
                )
            )
    else:
        lines.append("| (产物缺失) | - | - | - | - | - |")
    summary = payload["categories"]["incremental"].get("summary") or {}
    lines += [
        "",
        "## 增量更新 (M3)",
        "",
        f"- 变更用例: {summary.get('cases')}, 增量一致 {summary.get('incremental_consistent')}/{summary.get('cases')}",
        f"- 增量耗时 {summary.get('incremental_ms')} ms vs 全量 {summary.get('full_ms')} ms, 加速 {summary.get('speedup')}x",
        f"- 漏失效: {summary.get('missed_invalidations')}",
        "",
        "## 并发与缓存",
        "",
    ]
    cache = payload["cache_and_concurrency"]
    lines.append(f"- 网关并发上限: {cache.get('gateway_max_parallel')}, 实测并发: {cache.get('concurrency')}")
    lines.append(f"- 模型响应磁盘缓存: {cache.get('llm_cache_dir')} ({cache.get('llm_cache_entries')} 条)")
    stats = cache.get("ablation_cache_stats")
    if isinstance(stats, dict) and stats:
        for arm, row in stats.items():
            if isinstance(row, dict):
                lines.append(
                    f"- 消融 {arm}: 命中 {row.get('cache_hits')}, 未命中 {row.get('cache_misses')}"
                )
    lines.append("")
    if payload.get("missing_artifacts"):
        lines += [
            "## 缺失产物",
            "",
        ]
        for item in payload["missing_artifacts"]:
            lines.append(f"- {item}")
        lines.append("")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="artifacts/local/acceptance/cost_breakdown.json")
    parser.add_argument("--md", default="Doc/成本分项.md")
    args = parser.parse_args()

    payload = build()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")

    md = Path(args.md)
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(chr(10).join(render_md(payload)) + chr(10), encoding="utf-8")

    print(json.dumps({
        "out": str(out),
        "md": str(md),
        "missing_artifacts": payload["missing_artifacts"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
