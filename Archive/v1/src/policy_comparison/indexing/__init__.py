"""Dependency indexing and closure (Issue #4 / M3)."""

from .consistency import (
    ConsistencyReport,
    check_domain_consistency,
    check_partition_consistency,
)
from .index import DependencyIndex, RuleRecord, expr_symbols, expr_variables, walk_expr
from .invalidation import (
    ChangeSet,
    InvalidationResult,
    compute_impact,
    compute_update_impact,
    diff_snapshots,
)
from .oracle import QueryResult, check_query, replay_witness
from .slice import SliceResult, get_slice

__all__ = [
    "ChangeSet",
    "ConsistencyReport",
    "DependencyIndex",
    "InvalidationResult",
    "QueryResult",
    "RuleRecord",
    "SliceResult",
    "check_domain_consistency",
    "check_partition_consistency",
    "check_query",
    "compute_impact",
    "compute_update_impact",
    "diff_snapshots",
    "expr_symbols",
    "expr_variables",
    "get_slice",
    "replay_witness",
    "walk_expr",
]
