"""M3 context tests: cross-document references, subclass propagation, scopes.

Every case here has a negative control: the same scenario without the
registry edge, without the explicit reference or with a different chapter
must NOT pull the rule into the closure.  A feature that cannot be shown to
fire *and* to stay silent is not verified.
"""
from __future__ import annotations

from policy_comparison.indexing import DependencyIndex, check_query, get_slice
from policy_comparison.schemas import InterpretationStatus, RegistrySnapshot
from tests.fixtures.m3_queries import SCENARIOS, scenario_snapshot


def _scenario(query_id: str):
    return next(s for s in SCENARIOS if s.query_id == query_id)


def _index(scenario, *, snapshot=None, items=None):
    return DependencyIndex.build(
        snapshot if snapshot is not None else scenario_snapshot(scenario),
        list(scenario.universe),
        list(scenario.facts),
        items=(items if items is not None else (list(scenario.items) or None)),
    )


def test_cross_document_reference_pulls_the_referenced_rule_in():
    scenario = _scenario("M3Q45")
    result = get_slice(scenario.target, _index(scenario))
    assert "I_XREF" in result.rule_ids
    # the path must show the reference, not a shared proposition
    assert any(
        "INT-XREF-1" in step or step.startswith("fact:")
        for step in result.paths["I_XREF"]
    ) or len(result.paths["I_XREF"]) >= 2


def test_without_the_reference_the_rule_stays_out_of_the_closure():
    """Negative control: the same rules without the explicit reference."""
    scenario = _scenario("M3Q45")
    stripped_items = [
        item.model_copy(update={"references": ()}) for item in scenario.items
    ]
    result = get_slice(scenario.target, _index(scenario, items=stripped_items))
    assert "I_XREF" not in result.rule_ids


def test_subclass_relation_pulls_the_subclass_rule_in():
    scenario = _scenario("M3Q46")
    result = get_slice(scenario.target, _index(scenario))
    assert "I_BID_SUBCLASS" in result.rule_ids


def test_without_the_validated_edge_the_subclass_rule_stays_out():
    """Negative control: a candidate edge must not act as an axiom."""
    scenario = _scenario("M3Q46")
    snapshot = scenario_snapshot(scenario)
    demoted = snapshot.model_copy(
        update={
            "relations": tuple(
                rel.model_copy(update={"status": InterpretationStatus.CANDIDATE})
                for rel in snapshot.relations
            )
        }
    )
    result = get_slice(scenario.target, _index(scenario, snapshot=demoted))
    assert "I_BID_SUBCLASS" not in result.rule_ids


def test_the_validated_subclass_edge_reaches_the_background_theory():
    """The same edge must change the solver verdict, not only the closure."""
    scenario = _scenario("M3Q46")
    snapshot = scenario_snapshot(scenario)
    with_edge = check_query(
        scenario.target, list(scenario.universe), scenario.facts, snapshot=snapshot
    )
    without_edge = check_query(scenario.target, list(scenario.universe), scenario.facts)
    assert with_edge.status == scenario.expected_status
    assert without_edge.status != with_edge.status, (
        "without the validated edge the target is a model gap, not a conflict"
    )


def test_scope_hierarchy_pulls_the_rule_of_the_same_chapter_in():
    scenario = _scenario("M3Q47")
    result = get_slice(scenario.target, _index(scenario))
    assert "I_SCOPE_CHILD" in result.rule_ids


def test_a_rule_of_another_chapter_stays_out_of_the_closure():
    """Negative control: another chapter of the same part is not the same scope."""
    scenario = _scenario("M3Q47")
    moved = [
        item.model_copy(
            update={"article_path": ("第二编", "结算管理", "第一节")}
        )
        if item.id == "INT-SCOPECHILD"
        else item
        for item in scenario.items
    ]
    result = get_slice(scenario.target, _index(scenario, items=moved))
    assert "I_SCOPE_CHILD" not in result.rule_ids


def test_the_article_path_of_a_rule_comes_from_its_items():
    """A rule inherits the chapter path of the clause it was compiled from."""
    scenario = _scenario("M3Q47")
    index = _index(scenario)
    assert index.article_path_of("I_SCOPE_CHILD") == ("第二编", "采购管理", "第二节")
    assert index.article_path_of("E_SCOPE_PARENT", ("EXT-SCOPEPARENT",)) == (
        "第二编",
        "采购管理",
        "第三章",
    )


def test_a_snapshot_without_relations_keeps_the_closure_but_not_the_verdict():
    """The closure and the solver must agree on the same background semantics."""
    scenario = _scenario("M3Q46")
    snapshot = scenario_snapshot(scenario)
    empty = RegistrySnapshot(revision=1, concepts=snapshot.concepts)
    result = get_slice(scenario.target, _index(scenario, snapshot=empty))
    assert "I_BID_SUBCLASS" not in result.rule_ids
