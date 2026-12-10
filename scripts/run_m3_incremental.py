#!/usr/bin/env python3
"""M3-04 增量核验: 全部变更类型与全量对拍 (Issue #4).

对每一种变更类型 (规则新增/修改/删除、概念合并/拆分、关系新增/删除、背景事实
新增/修改/删除、例外新增/删除、条目变化、无变化), 在同一 snapshot 上分别执行:

* 增量: compute_update_impact 给出失效集合, 只重算被判失效的目标;
* 全量: 对所有目标用变更后的完整规则集重算。

验收口径:
  * 增量与全量的分类一致率必须为 100%;
  * 全量结论变了但增量没判失效的目标数必须为 0 (失效漏报);
  * 报告受影响目标数、索引规模、耗时与加速比, 不预设提速。

求解器是真实 Z3 (indexing/oracle.py 独立编码), 不是 mock; 目标状态 sat 表示
存在满足内部规则却违反外规要求的模型 (模型缺口), unsat 表示被覆盖。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy_comparison.builder import BOOL, apply, gt, lit, not_, var
from policy_comparison.hashing import snapshot_hash
from policy_comparison.indexing import (
    DependencyIndex,
    check_query,
    compute_update_impact,
    diff_snapshots,
    get_slice,
)
from policy_comparison.schemas import (
    Binder,
    Concept,
    ConceptKind,
    EvidenceRef,
    ExceptionSpec,
    ExprTypeKind,
    Fact,
    InterpretationStatus,
    Modality,
    Norm,
    RegistrySnapshot,
    Relation,
    RelationType,
    Side,
    SourceSpan,
    ValueType,
)
from tests.fixtures.m3_queries import CONCEPTS

ENTITY = ValueType(kind=ExprTypeKind.ENTITY_TYPE)
FEN = ValueType(kind=ExprTypeKind.RATIONAL, unit="fen")


def _ev(item_id: str, start: int = 0, end: int = 10) -> EvidenceRef:
    return EvidenceRef(item_id=item_id, span=SourceSpan(start=start, end=end))


def _scope_expr(item_id: str):
    return apply("C_PURCHASE", [var("p", ENTITY, [_ev(item_id)])], BOOL, [_ev(item_id)])


def _amount_expr(item_id: str):
    return apply("C_AMOUNT", [var("p", ENTITY, [_ev(item_id)])], FEN, [_ev(item_id)])


def _action_expr(symbol_id: str, item_id: str):
    return apply(symbol_id, [var("p", ENTITY, [_ev(item_id)])], BOOL, [_ev(item_id)])


def _pred_expr(symbol_id: str, item_id: str):
    return apply(symbol_id, [], BOOL, [_ev(item_id)])


def _money_expr(value: int, item_id: str):
    return lit(value, FEN, [_ev(item_id)])


def _rule(
    rule_id: str,
    side: Side,
    modality: Modality,
    item_id: str,
    *,
    condition=None,
    consequent,
    scope=None,
    exceptions=(),
) -> Norm:
    return Norm(
        rule_id=rule_id,
        item_ids=(item_id,),
        side=side,
        modality=modality,
        binders=(Binder(name="p", type=ENTITY),),
        scope=scope if scope is not None else _scope_expr(item_id),
        condition=condition,
        consequent=consequent,
        exceptions=tuple(exceptions),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(_ev(item_id, 0, 60),),
    )


def _gm_rule(threshold: int, rule_id: str = "I_GM", item_id: str = "INT-G1", symbol: str = "C_APPROVED_BY_GM") -> Norm:
    return _rule(
        rule_id, Side.INTERNAL, Modality.OBLIGATION, item_id,
        condition=gt(_amount_expr(item_id), _money_expr(threshold, item_id)),
        consequent=_action_expr(symbol, item_id),
    )


def _board_rule(threshold: int, rule_id: str = "I_BOARD", item_id: str = "INT-B1") -> Norm:
    return _rule(
        rule_id, Side.INTERNAL, Modality.OBLIGATION, item_id,
        condition=gt(_amount_expr(item_id), _money_expr(threshold, item_id)),
        consequent=_action_expr("C_APPROVED_BY_BOARD", item_id),
    )


def _gm_target(threshold: int, rule_id: str = "E_GM", item_id: str = "EXT-GM") -> Norm:
    return _rule(
        rule_id, Side.EXTERNAL, Modality.OBLIGATION, item_id,
        condition=gt(_amount_expr(item_id), _money_expr(threshold, item_id)),
        consequent=_action_expr("C_APPROVED_BY_GM", item_id),
    )


def _budget_target(rule_id: str = "E_BUDGET", item_id: str = "EXT-U1") -> Norm:
    return _rule(
        rule_id, Side.EXTERNAL, Modality.OBLIGATION, item_id,
        condition=_pred_expr("C_WITHIN_BUDGET", item_id),
        consequent=_pred_expr("C_BUDGET_ALLOCATED", item_id),
    )


def _budget_rule(rule_id: str = "I_BUDGET", item_id: str = "INT-U1") -> Norm:
    return _rule(
        rule_id, Side.INTERNAL, Modality.OBLIGATION, item_id,
        condition=_pred_expr("C_WITHIN_BUDGET", item_id),
        consequent=_pred_expr("C_BUDGET_ALLOCATED", item_id),
    )


def _fact(fact_id: str, symbol_id: str) -> Fact:
    return Fact(
        id=fact_id,
        expr=_pred_expr(symbol_id, "FACT-1"),
        evidence=(_ev("FACT-1", 0, 10),),
    )


def _snapshot(concepts=CONCEPTS, relations=(), facts=(), revision: int = 1) -> RegistrySnapshot:
    snap = RegistrySnapshot(
        revision=revision,
        concepts=tuple(concepts),
        relations=tuple(relations),
        facts=tuple(facts),
    )
    return snap.model_copy(update={"snapshot_hash": snapshot_hash(snap)})


def _with_replaced(concept_id: str, replaced_by: str) -> tuple[Concept, ...]:
    out = []
    for concept in CONCEPTS:
        if concept.id == concept_id:
            out.append(concept.model_copy(update={"replaced_by": replaced_by}))
        else:
            out.append(concept)
    return tuple(out)


@dataclass(frozen=True)
class ChangeCase:
    case_id: str
    title: str
    before_rules: tuple
    after_rules: tuple
    before_snapshot: RegistrySnapshot
    after_snapshot: RegistrySnapshot
    before_facts: tuple = ()
    after_facts: tuple = ()
    targets: tuple = ()
def _cases() -> tuple[ChangeCase, ...]:
    target_gm = _gm_target(100000000)
    target_budget = _budget_target()
    gm_2 = _gm_rule(200000000)
    gm_1 = _gm_rule(100000000, rule_id="I_GM_STRICT")
    gm_3 = _gm_rule(300000000, rule_id="I_GM_STRICT")
    board_2 = _board_rule(200000000)
    board_2_split = _rule(
        "I_BOARD", Side.INTERNAL, Modality.OBLIGATION, "INT-B1",
        condition=gt(_amount_expr("INT-B1"), _money_expr(200000000, "INT-B1")),
        consequent=_action_expr("C_APPROVED_BY_BOARD", "INT-B1"),
        scope=apply("C_PURCHASE_A", [var("p", ENTITY, [_ev("INT-B1")])], BOOL, [_ev("INT-B1")]),
    )
    gm_1_with_exception = _rule(
        "I_GM_STRICT", Side.INTERNAL, Modality.OBLIGATION, "INT-G1",
        condition=gt(_amount_expr("INT-G1"), _money_expr(100000000, "INT-G1")),
        consequent=_action_expr("C_APPROVED_BY_GM", "INT-G1"),
        exceptions=(
            ExceptionSpec(
                id="EXC-G1",
                condition=_pred_expr("C_WITHIN_BUDGET", "INT-G1"),
                covers_rule_ids=("I_GM_STRICT",),
                evidence=(_ev("INT-G1", 0, 10),),
            ),
        ),
    )
    gm_1_revised_item = _gm_rule(100000000, rule_id="I_GM", item_id="INT-G1-R2")
    disjoint = Relation(
        id="REL-GM-BOARD",
        type=RelationType.DISJOINT,
        lhs="C_APPROVED_BY_GM",
        rhs="C_APPROVED_BY_BOARD",
        evidence=(_ev("INT-B1", 0, 10),),
        status=InterpretationStatus.VALIDATED,
    )
    split_concepts = _with_replaced("C_PURCHASE", "C_PURCHASE_A") + (
        Concept(id="C_PURCHASE_A", kind=ConceptKind.ENTITY_TYPE, canonical_name="采购项目(拆分后)"),
    )
    cases = [
        ChangeCase(
            "rule_added", "新增内部规则, 外规由缺口变为被覆盖",
            (gm_2, board_2), (gm_2, board_2, gm_1),
            _snapshot(), _snapshot(), targets=(target_gm,),
        ),
        ChangeCase(
            "rule_changed", "内部规则阈值被修改",
            (gm_2, gm_1), (gm_2, gm_3),
            _snapshot(), _snapshot(), targets=(target_gm,),
        ),
        ChangeCase(
            "rule_removed", "内部规则被删除",
            (gm_2, gm_1), (gm_2,),
            _snapshot(), _snapshot(), targets=(target_gm,),
        ),
        ChangeCase(
            "concept_merged", "概念合并后规则改绑到新符号",
            (gm_1,),
            (_gm_rule(100000000, rule_id="I_GM_STRICT", symbol="C_APPROVED_BY_BOARD"),),
            _snapshot(),
            _snapshot(concepts=_with_replaced("C_APPROVED_BY_GM", "C_APPROVED_BY_BOARD")),
            targets=(target_gm,),
        ),
        ChangeCase(
            "concept_split", "概念拆分后作用域改用新符号",
            (board_2,), (board_2_split,),
            _snapshot(), _snapshot(concepts=split_concepts),
            targets=(_gm_target(100000000, rule_id="E_BOARD", item_id="EXT-B1"),),
        ),
        ChangeCase(
            "relation_added", "新增互斥关系",
            (gm_2, board_2), (gm_2, board_2),
            _snapshot(), _snapshot(relations=(disjoint,)),
            targets=(target_gm,),
        ),
        ChangeCase(
            "relation_removed", "删除互斥关系",
            (gm_2, board_2), (gm_2, board_2),
            _snapshot(relations=(disjoint,)), _snapshot(),
            targets=(target_gm,),
        ),
        ChangeCase(
            "fact_added", "新增背景事实",
            (board_2,), (board_2,),
            _snapshot(), _snapshot(),
            after_facts=(_fact("F_ALLOCATED", "C_BUDGET_ALLOCATED"),),
            targets=(target_budget,),
        ),
        ChangeCase(
            "fact_changed", "背景事实内容变化",
            (board_2,), (board_2,),
            _snapshot(facts=(_fact("F_ALLOCATED", "C_BUDGET_ALLOCATED"),)),
            _snapshot(facts=(_fact("F_WITHIN", "C_WITHIN_BUDGET"),)),
            targets=(target_budget,),
        ),
        ChangeCase(
            "fact_removed", "删除背景事实",
            (board_2,), (board_2,),
            _snapshot(facts=(_fact("F_ALLOCATED", "C_BUDGET_ALLOCATED"),)),
            _snapshot(),
            targets=(target_budget,),
        ),
        ChangeCase(
            "exception_added", "内部规则新增例外",
            (gm_2, gm_1), (gm_2, gm_1_with_exception),
            _snapshot(), _snapshot(), targets=(target_gm,),
        ),
        ChangeCase(
            "exception_removed", "内部规则删除例外",
            (gm_2, gm_1_with_exception), (gm_2, gm_1),
            _snapshot(), _snapshot(), targets=(target_gm,),
        ),
        ChangeCase(
            "item_changed", "条款改版 (条目变化 + 规则内容变化)",
            (gm_2,), (gm_1_revised_item,),
            _snapshot(), _snapshot(), targets=(target_gm,),
        ),
        ChangeCase(
            "noop", "无变化",
            (gm_2, gm_1), (gm_2, gm_1),
            _snapshot(), _snapshot(), targets=(target_gm,),
        ),
    ]
    return tuple(cases)


def _run_case(case: ChangeCase) -> dict:
    before_index = DependencyIndex.build(
        case.before_snapshot, list(case.before_rules), list(case.before_facts)
    )
    after_index = DependencyIndex.build(
        case.after_snapshot, list(case.after_rules), list(case.after_facts)
    )
    changes = diff_snapshots(
        case.before_snapshot, case.after_snapshot,
        list(case.before_rules), list(case.after_rules),
    )
    impact = compute_update_impact(
        before_index, after_index, changes, list(case.targets),
        previous_targets=list(case.targets),
    )
    impacted = set(impact.impacted_targets)
    rows = []
    incremental_ms = impact.timing_ms
    full_ms = 0.0
    slice_ms = 0.0
    for target in case.targets:
        before_result = check_query(target, list(case.before_rules), list(case.before_facts))
        full_result = check_query(target, list(case.after_rules), list(case.after_facts))
        full_ms += full_result.timing_ms
        was_impacted = target.rule_id in impacted
        if was_impacted:
            incremental = check_query(target, list(case.after_rules), list(case.after_facts))
            incremental_status = incremental.status
            incremental_ms += incremental.timing_ms
        else:
            incremental_status = before_result.status
        slice = get_slice(target, after_index)
        slice_rules = [r for r in case.after_rules if r.rule_id in set(slice.rule_ids)]
        slice_result = check_query(target, slice_rules, list(case.after_facts))
        slice_ms += slice_result.timing_ms
        rows.append({
            "target_id": target.rule_id,
            "before_status": before_result.status,
            "full_status": full_result.status,
            "incremental_status": incremental_status,
            "slice_status": slice_result.status,
            "impacted": was_impacted,
            "answer_changed": before_result.status != full_result.status,
            "consistent": incremental_status == full_result.status,
            "slice_consistent": slice_result.status == full_result.status,
            "slice_rule_ids": list(slice.rule_ids),
            "slice_completeness": slice.completeness,
        })
    missed = [
        row["target_id"] for row in rows
        if row["answer_changed"] and not row["impacted"]
    ]
    return {
        "case_id": case.case_id,
        "title": case.title,
        "change_set": changes.to_dict(),
        "impacted_rules": list(impact.impacted_rules),
        "impacted_targets": list(impact.impacted_targets),
        "index_size_before": len(before_index.rules),
        "index_size_after": len(after_index.rules),
        "incremental_ms": round(incremental_ms, 3),
        "full_ms": round(full_ms, 3),
        "slice_ms": round(slice_ms, 3),
        "speedup": round(full_ms / incremental_ms, 3) if incremental_ms else None,
        "rows": rows,
        "missed_invalidations": missed,
    }

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [_run_case(case) for case in _cases()]
    total = sum(len(row["rows"]) for row in rows)
    consistent = sum(1 for row in rows for r in row["rows"] if r["consistent"])
    slice_consistent = sum(1 for row in rows for r in row["rows"] if r["slice_consistent"])
    changed = sum(1 for row in rows for r in row["rows"] if r["answer_changed"])
    missed = [
        {"case_id": row["case_id"], "target_id": r["target_id"]}
        for row in rows for r in row["rows"]
        if r["answer_changed"] and not r["impacted"]
    ]
    incremental_ms = sum(row["incremental_ms"] for row in rows)
    full_ms = sum(row["full_ms"] for row in rows)
    summary = {
        "cases": len(rows),
        "change_types": [row["case_id"] for row in rows],
        "targets": total,
        "answers_changed": changed,
        "incremental_consistent": consistent,
        "incremental_consistency_rate": round(consistent / total, 4) if total else 0.0,
        "slice_consistent": slice_consistent,
        "slice_consistency_rate": round(slice_consistent / total, 4) if total else 0.0,
        "missed_invalidations": len(missed),
        "missed_detail": missed,
        "incremental_ms": round(incremental_ms, 3),
        "full_ms": round(full_ms, 3),
        "speedup": round(full_ms / incremental_ms, 3) if incremental_ms else None,
    }
    payload = {"summary": summary, "cases": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    ok = (
        summary["missed_invalidations"] == 0
        and consistent == total
        and slice_consistent == total
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
