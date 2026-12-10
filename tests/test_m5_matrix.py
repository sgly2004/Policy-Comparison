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
