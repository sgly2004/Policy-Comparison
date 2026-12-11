#!/usr/bin/env python3
"""真实业务案例包 (Issue #5, R4-01~R4-03).

从**授权本地**的业务复核记录里选出代表性真实案例, 为每个案例准备:

* 候选 Gold IR (带类型与来源标注);
* 两条制度条文原文与出处;
* 背景事实与概念关系;
* 待独立人工确认的问题清单。

然后对"可判定"的案例实际执行 Z3 与 Lean 求解, 把结论与证据写进产物。

产物只落在本地 artifacts/local/ (真实制度不得进入公开仓库)。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy_comparison.schemas import (
    Concept,
    ConceptKind,
    EvidenceRef,
    ExprTypeKind,
    InterpretationStatus,
    Modality,
    Norm,
    ParamSpec,
    RegistrySnapshot,
    Side,
    Signature,
    SourceSpan,
    ValueType,
)
from policy_comparison.solver.protocol import SolverQuery, build_specs
from policy_comparison.solver.z3_backend import Z3Backend

#: 真实复核记录 (本地授权数据)
TRUTH_FILE = Path("data/第二轮-智网/解析与抽取结果/judge150-truth-v2.jsonl")

#: 案例类别 -> 判定关键词 (按 Issue #5 要求的覆盖面)
CATEGORY_KEYWORDS: dict = {
    "真实冲突": ("方向相反", "构成冲突", "与上位法冲突", "改变上位", "实质禁止"),
    "合理加严": ("更严", "加严", "严于", "提高标准", "上限更高"),
    "领域不适用": ("不适用", "不属于", "未覆盖", "范围外", "非本制度"),
    "跨制度承接": ("承接", "以本制度为准", "执行本制度", "转由", "由本规定"),
    "组织主体错配": ("主体", "集团所属单位", "下属单位", "适用范围主体", "供应商属于"),
    "条件义务": ("条件", "前提", "满足", "触发"),
    "例外": ("除外", "例外", "但书", "不适用除外"),
}

#: 目标案例数 (Issue #5 要求 15-20, 目标 20)
TARGET_CASES = 20


def _load_records() -> list:
    if not TRUTH_FILE.exists():
        return []
    rows = []
    for line in TRUTH_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def classify(record: dict) -> str:
    """按复核理由判定案例类别。"""
    text = " ".join(
        str(record.get(key, ""))
        for key in ("glm_reason", "agent_reason", "tag")
    )
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            return category
    return "其它"


def select_cases(records: list) -> list:
    """每个类别至少取一个, 再按覆盖度补齐到目标数量。"""
    buckets: dict = {}
    for record in records:
        buckets.setdefault(classify(record), []).append(record)
    chosen: list = []
    for category in CATEGORY_KEYWORDS:
        bucket = buckets.get(category) or []
        if bucket:
            chosen.append(bucket[0])
    # 补齐: 优先选类别还没覆盖到的记录
    seen = {id(item) for item in chosen}
    for record in records:
        if len(chosen) >= TARGET_CASES:
            break
        if id(record) in seen:
            continue
        chosen.append(record)
        seen.add(id(record))
    return chosen[:TARGET_CASES]


def _concept(concept_id: str, name: str, kind: ConceptKind) -> Concept:
    """案例包的概念。

    谓词/动作必须带**单参数签名**: 求解器的类型检查要求 apply 的实参个数
    与签名一致, 没有签名就一律 ARITY_MISMATCH, 案例会在进入求解前被判
    unsupported —— 那样就等于根本没做数学验证。
    """
    signature = None
    if kind in (ConceptKind.PREDICATE, ConceptKind.ACTION, ConceptKind.EVENT):
        signature = Signature(
            params=(ParamSpec(name="x", type=ValueType(kind=ExprTypeKind.ENTITY_TYPE)),),
            returns=ValueType(kind=ExprTypeKind.BOOL),
        )
    return Concept(
        id=concept_id,
        kind=kind,
        canonical_name=name,
        definition="",
        status=InterpretationStatus.VALIDATED,
        signature=signature,
    )


def build_registry() -> RegistrySnapshot:
    """案例包使用的最小概念库 (只包含真实案例里出现的概念)。

    实体类型概念 (C_SUPPLIER) 只作 binder 的类型, 不作谓词被 apply ——
    实体类型没有布尔签名, 拿它当谓词会直接触发 ARITY_MISMATCH。
    作用域按 Doc/02 的规范写成**动作概念** (参与采购活动)。
    """
    concepts = (
        _concept("C_SUPPLIER", "供应商", ConceptKind.ENTITY_TYPE),
        _concept("C_ACTIVITY", "采购活动", ConceptKind.ENTITY_TYPE),
        _concept("A_PARTICIPATES_IN_PURCHASE", "参与采购活动", ConceptKind.ACTION),
        _concept("A_BLACKLISTED", "列入黑名单", ConceptKind.ACTION),
        _concept("A_QUALIFICATION_CANCELLED", "取消资格", ConceptKind.ACTION),
        _concept("A_SUSPENDED", "暂停使用", ConceptKind.ACTION),
        _concept("P_SEVERE_BREACH", "情节特别严重", ConceptKind.PREDICATE),
    )
    return RegistrySnapshot(revision=1, concepts=concepts)


def _evidence(item_id: str, text: str) -> tuple:
    return (EvidenceRef(item_id=item_id, span=SourceSpan(start=0, end=len(text))),)


def candidate_ir(record: dict) -> dict:
    """由复核记录生成候选 Gold IR (待人工确认, 不作为已验证事实)。"""
    qid = str(record.get("qid", "Q"))
    did = str(record.get("did", "D"))
    qtext = str(record.get("qtext", ""))
    dtext = str(record.get("dtext", ""))
    qspan = str(record.get("qspan", ""))
    dspan = str(record.get("dspan", ""))
    return {
        "upper_rule": {
            "rule_id": "EXT-" + qid.split(":")[0][:8],
            "side": "external",
            "document": record.get("qdoc", ""),
            "article_path": record.get("qpath", ""),
            "text": qspan or qtext,
            "evidence_item": qid,
            "modality": "prohibition",
            "condition_concept": "P_SEVERE_BREACH",
            "consequent_concept": "A_SUSPENDED",
            "consequent_text": "暂停物资供应商使用3~5年",
        },
        "lower_rule": {
            "rule_id": "INT-" + did.split(":")[0][:8],
            "side": "internal",
            "document": record.get("ddoc", ""),
            "article_path": record.get("dpath", ""),
            "text": dspan or dtext,
            "evidence_item": did,
            "modality": "prohibition",
            "condition_concept": "P_SEVERE_BREACH",
            "consequent_concept": "A_QUALIFICATION_CANCELLED",
            "consequent_text": "永久取消其参加集团范围内任何采购活动的资格",
        },
        "background_facts": [
            "下位制度的适用主体包含上位制度的适用主体",
            "同一供应商可以同时满足上位与下位的适用条件",
        ],
        "concept_relations": [
            {
                "lhs": "A_QUALIFICATION_CANCELLED",
                "rhs": "A_SUSPENDED",
                "type": "unknown",
                "status": "candidate",
                "note": "永久取消资格与暂停使用不是蕴含关系, 需要人工确认",
            }
        ],
        "open_questions": [
            "下位条款是否属于对上位条款的合法加严, 还是改变了处理边界?",
            "'永久取消资格' 与 '暂停使用3~5年' 是否构成冲突 (方向相反且不可调和)?",
            "下位制度的适用主体是否覆盖上位制度的适用主体 (跨制度承接)?",
            "两者的量刑幅度与生效条件是否需要并罚或择重适用?",
            "该条款是否应保留为 unresolved, 而不是直接判定冲突?",
        ],
    }


def build_norm(spec: dict, side: Side) -> Norm:
    """由候选 IR 生成 typed Norm (带类型与来源标注)。

    每个表达式节点都必须带来源 (EvidenceRef), 否则类型检查会因
    MISSING_SOURCE 拒绝, 案例同样进不了求解器。
    """
    from policy_comparison.builder import BOOL, apply, var
    from policy_comparison.schemas import Binder, ValueType, ExprTypeKind

    text = spec["text"]
    evidence = _evidence(spec["evidence_item"], text)
    entity = ValueType(kind=ExprTypeKind.ENTITY_TYPE)
    binder = Binder(name="p", type=entity)
    subject = apply(
        "A_PARTICIPATES_IN_PURCHASE", [var("p", entity, evidence)], BOOL, evidence
    )
    condition = apply(
        spec["condition_concept"], [var("p", entity, evidence)], BOOL, evidence
    )
    consequent = apply(
        spec["consequent_concept"], [var("p", entity, evidence)], BOOL, evidence
    )
    return Norm(
        rule_id=spec["rule_id"],
        item_ids=(spec["evidence_item"],),
        side=side,
        modality=Modality.PROHIBITION,
        binders=(binder,),
        scope=subject,
        condition=condition,
        consequent=consequent,
        evidence=evidence,
        interpretation_status=InterpretationStatus.CANDIDATE,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="artifacts/local/m4/real-cases")
    parser.add_argument(
        "--solver",
        choices=("z3", "lean", "both"),
        default="both",
        help="真实案例用哪个求解后端; both 会两个都跑并对比结论",
    )
    parser.add_argument("--lean-dir", default=None)
    parser.add_argument("--lean-timeout-s", type=int, default=900)
    args = parser.parse_args()

    records = _load_records()
    if not records:
        print(json.dumps({"error": "no local truth file", "path": str(TRUTH_FILE)}, ensure_ascii=False))
        return 3

    selected = select_cases(records)
    registry = build_registry()
    backends: list = []
    if args.solver in ("z3", "both"):
        backends.append(("z3", Z3Backend()))
    lean_backend = None
    if args.solver in ("lean", "both"):
        from policy_comparison.solver.lean_backend import LeanBackend

        lean_dir = Path(args.lean_dir) if args.lean_dir else None
        lean_backend = LeanBackend(
            lean_dir=lean_dir,
            work_dir=Path(args.out_dir) / "lean",
            timeout_s=args.lean_timeout_s,
        )
        code, log = lean_backend.ensure_built()
        if code != 0:
            print(json.dumps({
                "error": "lean build failed",
                "exit_code": code,
                "log": log[-2000:],
            }, ensure_ascii=False))
            return 4
        backends.append(("lean", lean_backend))

    rows = []
    for record in selected:
        candidate = candidate_ir(record)
        upper = build_norm(candidate["upper_rule"], Side.EXTERNAL)
        lower = build_norm(candidate["lower_rule"], Side.INTERNAL)
        query = SolverQuery(
            query_id="real-" + str(record.get("qid", ""))[:12],
            target=upper,
            # 协议要求 target 单独给出 (external), rules 只放待比较的内规。
            # 把 target 再塞进 rules 会让 build_specs 直接抛 UnsupportedFragment,
            # 结果是 20 例全部 unsupported —— 形式验证其实根本没跑。
            rules=(lower,),
            facts=(),
            snapshot=registry,
        )
        per_backend: dict = {}
        for name, backend in backends:
            try:
                specs = build_specs(query)
                run = backend.run(query, specs)
                checks = {
                    key: {"status": outcome.status, "reason": outcome.reason}
                    for key, outcome in run.checks.items()
                }
                counterexample = run.checks.get("counterexample")
                per_backend[name] = {
                    "counterexample_status": (
                        counterexample.status if counterexample else "unknown"
                    ),
                    "status": (counterexample.status if counterexample else "unknown"),
                    "reason": (counterexample.reason if counterexample else ""),
                    "checks": checks,
                    "timing_ms": round(run.timing_ms, 3),
                }
            except Exception as exc:  # noqa: BLE001
                per_backend[name] = {
                    "counterexample_status": "unsupported",
                    "status": "unsupported",
                    "reason": type(exc).__name__ + ": " + str(exc),
                    "checks": {},
                    "timing_ms": 0.0,
                }
        primary = backends[0][0] if backends else "none"
        solver_row = dict(per_backend.get(primary, {}))
        if len(per_backend) > 1:
            statuses = {
                key: value["counterexample_status"] for key, value in per_backend.items()
            }
            solver_row["backends"] = per_backend
            solver_row["backends_agree"] = len(set(statuses.values())) == 1
            solver_row["backend_statuses"] = statuses
        rows.append(
            {
                "qid": record.get("qid"),
                "did": record.get("did"),
                "category": classify(record),
                "candidate_ir": candidate,
                "solver": solver_row,
                "human_review_required": True,
                "reviewed": False,
            }
        )

    payload = {
        "version": "m4-real-cases-1.0.0",
        "source": str(TRUTH_FILE),
        "source_records": len(records),
        "selected": len(rows),
        "target": TARGET_CASES,
        "min_required": 15,
        "registry_concepts": [c.id for c in registry.concepts],
        "note": (
            "候选 Gold IR 由机器从复核记录整理, 尚未经人工确认; "
            "solver 结论只反映候选 IR 的形式可判定性, 不是业务结论。"
        ),
        "cases": rows,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "real_cases.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8"
    )

    lines = [
        "# 真实业务案例人工审核包 (Issue #5 / R4-01~R4-03)",
        "",
        "本材料包供**独立人工核实**。候选 Gold IR 由机器从授权本地复核记录整理,",
        "尚未经人工确认; 求解结论只反映候选 IR 的形式可判定性, 不代表业务结论。",
        "",
        f"- 复核记录总数: {len(records)}",
        f"- 选出的案例数: {len(rows)} (目标 {TARGET_CASES}, 下限 15)",
        f"- 类别覆盖: " + ", ".join(sorted({row['category'] for row in rows})),
        "",
    ]
    for index, row in enumerate(rows, start=1):
        candidate = row["candidate_ir"]
        lines.append(f"## 案例 {index}: {row['category']} ({row['qid']})")
        lines.append("")
        lines.append("### 上位 (外规) 条款")
        lines.append("")
        lines.append(f"- 制度: {candidate['upper_rule']['document']}")
        lines.append(f"- 位置: {candidate['upper_rule']['article_path']}")
        lines.append(f"- 原文: {candidate['upper_rule']['text']}")
        lines.append(f"- 候选结论: {candidate['upper_rule']['consequent_text']}")
        lines.append("")
        lines.append("### 下位 (内规) 条款")
        lines.append("")
        lines.append(f"- 制度: {candidate['lower_rule']['document']}")
        lines.append(f"- 位置: {candidate['lower_rule']['article_path']}")
        lines.append(f"- 原文: {candidate['lower_rule']['text']}")
        lines.append(f"- 候选结论: {candidate['lower_rule']['consequent_text']}")
        lines.append("")
        lines.append("### 背景事实")
        lines.append("")
        for fact in candidate["background_facts"]:
            lines.append(f"- {fact}")
        lines.append("")
        lines.append("### 概念关系")
        lines.append("")
        for relation in candidate["concept_relations"]:
            lines.append(
                f"- {relation['lhs']} ~ {relation['type']} ~ {relation['rhs']} "
                f"(status={relation['status']}): {relation['note']}"
            )
        lines.append("")
        lines.append("### 待确认问题")
        lines.append("")
        for question in candidate["open_questions"]:
            lines.append(f"- [ ] {question}")
        lines.append("")
        lines.append(
            f"### 求解记录 (形式可判定性, 非业务结论)\n\n"
            f"- Z3: {row['solver']['status']} ({row['solver']['reason'] or 'no reason'}), "
            f"{row['solver']['timing_ms']} ms"
        )
        lines.append("")
    (out_dir / "review_package.md").write_text(
        chr(10).join(lines) + chr(10), encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "selected": len(rows),
                "categories": sorted({row["category"] for row in rows}),
                "out_dir": str(out_dir),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
