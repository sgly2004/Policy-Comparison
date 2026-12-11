"""The unit tests of the resume semantics of the pipeline.

A resumed run continues at the first stage that is not reusable.  The
question these tests answer is what "reusable" means: a stage whose
clauses failed because the service was interrupted is not reusable, and
the clauses that failed are the only ones that are asked a second time.
"""

from __future__ import annotations

from policy_comparison.core.records import LocalBundle
from policy_comparison.core.source import AtomicClause
from policy_comparison.core.types import Side
from policy_comparison.pipeline import Pipeline


def _clause(item_id: str) -> AtomicClause:
    return AtomicClause(
        item_id=item_id,
        side=Side.EXTERNAL,
        doc_id="d1",
        doc_version="v1",
        article_path=("第二章", "第十条"),
        text="原文",
        content_hash="h" * 64,
        doc_title="测试管理办法",
    )


def _bundle(item_id: str, status: str) -> LocalBundle:
    return LocalBundle(
        item_id=item_id,
        side=Side.EXTERNAL,
        role="A",
        status=status,
        concepts=(),
        rules=(),
        unresolved=("the service was interrupted",) if status == "failed" else (),
        error="the service was interrupted" if status == "failed" else "",
    )


def test_a_clause_that_failed_is_attempted_again():
    clauses = [_clause("i1"), _clause("i2"), _clause("i3")]
    existing = [_bundle("i1", "complete"), _bundle("i2", "failed")]
    todo = Pipeline._clauses_to_attempt(clauses, existing)
    assert [clause.item_id for clause in todo] == ["i2", "i3"]


def test_a_clause_that_succeeded_is_not_asked_again():
    clauses = [_clause("i1"), _clause("i2")]
    existing = [_bundle("i1", "complete"), _bundle("i2", "complete")]
    assert Pipeline._clauses_to_attempt(clauses, existing) == []


def test_a_stage_with_a_failed_bundle_is_not_reusable():
    assert Pipeline._bundles_usable([_bundle("i1", "complete")]) is True
    assert (
        Pipeline._bundles_usable([_bundle("i1", "complete"), _bundle("i2", "failed")])
        is False
    )
    assert Pipeline._bundles_usable([]) is False
