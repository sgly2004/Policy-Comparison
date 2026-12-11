"""M5 合成矩阵测试 (Issue #6 / M5-02).

冻结的 T01-T35 矩阵必须 100% 命中人工期望; slice 与 full 结论必须一致;
增量更新与全量重算结论必须一致。
"""
from __future__ import annotations

import collections

from policy_comparison.evaluation.metrics import score_reports
from policy_comparison.evaluation.protocol import CompareProtocol
from policy_comparison.evaluation.runner import evaluate_queries
from policy_comparison.schemas import RegistrySnapshot
from tests.fixtures.m5_matrix import CONCEPTS, MATRIX

REGISTRY = RegistrySnapshot(revision=1, concepts=CONCEPTS)


def test_matrix_shape():
    assert len(MATRIX) >= 40
    codes = collections.Counter(q.t_code for q in MATRIX)
    assert len(codes) == 35, sorted(codes)
    for code, count in codes.items():
        assert count >= 2, (code, count)
    assert len({q.id for q in MATRIX}) == len(MATRIX)


def test_matrix_expectations_match():
    protocol = CompareProtocol()
    results = evaluate_queries(MATRIX, protocol)
    mismatches = []
    for r in results:
        want = r.expected.get("disposition")
        got = r.outcome.disposition.value
        want_status = r.expected.get("solver_status")
        got_status = r.outcome.solver_status.value
        if want != got or want_status != got_status:
            mismatches.append(
                {
                    "id": r.spec_id,
                    "t_code": r.t_code,
                    "want": want,
                    "got": got,
                    "want_status": want_status,
                    "got_status": got_status,
                    "reason": r.outcome.reason,
                }
            )
    assert not mismatches, mismatches


def test_domain_consistency_distinguishes_vacuous_scope_from_contradiction():
    """T24-2 (作用域永不成立) 与 T24-1 (真矛盾) 必须被区分。

    Doc/02 要求"只有经验证的例外/优先级可计算", 且 Doc/03 要求全域一致性
    独立检查; 把"空真"误报成"矛盾"会把 model_gap 变成 inconsistent。
    """
    from policy_comparison.indexing.consistency import check_domain_consistency
    from policy_comparison.indexing.index import DependencyIndex

    vacuous = next(s for s in MATRIX if s.id == "T24-2")
    contradict = next(s for s in MATRIX if s.id == "T24-1")

    vac_report = check_domain_consistency(
        list(vacuous.rules),
        DependencyIndex.build(REGISTRY, list(vacuous.rules), vacuous.facts),
        vacuous.facts,
        target_id=vacuous.target.rule_id,
    )
    assert vac_report.satisfiable
    assert vac_report.status == "vacuous"

    con_report = check_domain_consistency(
        list(contradict.rules),
        DependencyIndex.build(REGISTRY, list(contradict.rules), contradict.facts),
        contradict.facts,
        target_id=contradict.target.rule_id,
    )
    assert not con_report.satisfiable
    assert con_report.status == "unsat"
    assert con_report.conflicting_rules


def test_slice_expands_through_background_facts():
    """依赖闭包必须经背景事实扩展 (Doc/03)。

    T01-1 的内规约束 C_GM_SIGNOFF, 外规约束 C_APPROVED_BY_GM, 两者只由
    背景事实 eq(C_APPROVED_BY_GM, C_GM_SIGNOFF) 相连。闭包若不经事实扩展
    就会漏掉内规规则, 从而把 covered 误判成 model_gap。
    """
    from policy_comparison.indexing.index import DependencyIndex
    from policy_comparison.indexing.slice import get_slice

    scenario = next(s for s in MATRIX if s.id == "T01-1")
    index = DependencyIndex.build(REGISTRY, list(scenario.rules), scenario.facts)
    result = get_slice(scenario.target, index)
    assert "T01-1-I" in result.rule_ids


def test_priority_ref_to_a_concept_is_not_treated_as_a_rule_id():
    """priority_refs 指向概念时不得被当成规则 id (否则闭包会 KeyError)。

    T30-1 的 priority_refs 指向概念 C_APPROVED_BY_BOARD, 而 M3Q24 的
    priority_refs 指向另一条规则 I_OTHER_PRIORITY: 两种语义都必须支持,
    且判定不得依赖规则注册顺序。
    """
    from policy_comparison.indexing.index import DependencyIndex
    from policy_comparison.indexing.slice import get_slice

    scenario = next(s for s in MATRIX if s.id == "T30-1")
    # 外规目标不在内规索引里, 单独建一个含目标的索引来检查引用分类
    index = DependencyIndex.build(
        REGISTRY, list(scenario.rules) + [scenario.target], scenario.facts
    )
    assert "C_APPROVED_BY_BOARD" in index.priority_concept_refs[scenario.target.rule_id]
    assert "C_APPROVED_BY_BOARD" not in index.priority_links
    # 概念级引用必须被解析, 不能抛 KeyError
    result = get_slice(scenario.target, index)
    assert result.rule_ids


def test_matrix_report_shape():
    protocol = CompareProtocol()
    results = evaluate_queries(MATRIX, protocol)
    report = score_reports(results, group="synthetic-matrix")
    payload = report.to_dict()
    assert payload["total"] == len(MATRIX)
    assert payload["matched"] == len(MATRIX)
    assert payload["agreement"] == 1.0
    # 混淆矩阵必须覆盖全部期望类别
    assert payload["confusion"]
