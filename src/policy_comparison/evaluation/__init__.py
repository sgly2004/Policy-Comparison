"""M5 端到端评估 (Issue #6).

本包实现 Doc/03 的实验协议:

* protocol  -- Doc/02 的 compare 协议 (五步 SAT 判定) 的独立实现;
* classify  -- 把判定结果映射成多维 disposition;
* runner    -- 跑一组查询 (合成矩阵或真实语料) 并产出原始预测;
* metrics   -- 分类 P/R/F1、混淆矩阵、误报减少、真实问题保留率、
                unknown/自动覆盖率、证据回链率、成本与耗时。

求解后端通过端口注入: 默认用 M3 的独立 oracle 编码器, M4 完成后可切换。
"""
from __future__ import annotations

from .classify import CompareOutcome, classify
from .metrics import EvaluationReport, score_reports
from .protocol import CompareProtocol
from .runner import QuerySpec, evaluate_queries

__all__ = [
    "CompareOutcome",
    "CompareProtocol",
    "EvaluationReport",
    "QuerySpec",
    "classify",
    "evaluate_queries",
    "score_reports",
]
