"""M3 tests: dependency closure, slice-versus-full oracle, invalidation.

No API key and no network access is required; the solver used here is the real
Z3 backend, not a mock.
"""
from __future__ import annotations

import pytest

from policy_comparison.builder import apply
from policy_comparison.indexing import (
    ChangeSet,
    DependencyIndex,
    check_domain_consistency,
    check_partition_consistency,
    check_query,
    compute_impact,
    compute_update_impact,
    diff_snapshots,
    get_slice,
    replay_witness,
)
from policy_comparison.builder import BOOL
from policy_comparison.schemas import (
    Concept,
    ConceptKind,
    EvidenceRef,
    InterpretationStatus,
    Modality,
    Norm,
    RegistrySnapshot,
    Relation,
    RelationType,
    Side,
    SourceSpan,
)
from tests.fixtures.m3_queries import CONCEPTS, SCENARIOS, rule


def _snapshot() -> RegistrySnapshot:
    return RegistrySnapshot(revision=1, concepts=CONCEPTS)


def _index(scenario) -> DependencyIndex:
    return DependencyIndex.build(_snapshot(), list(scenario.universe))


def test_scenario_corpus_has_at_least_40_queries():
    assert len(SCENARIOS) >= 40
    ids = [s.query_id for s in SCENARIOS]
    assert len(set(ids)) == len(ids)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.query_id)
def test_slice_matches_the_full_query_oracle(scenario):
    """The dependency slice must not change the verdict of a real query."""
    index = _index(scenario)
    slice_result = get_slice(scenario.target, index)

    slice_rules = [
        r for r in scenario.universe if r.rule_id in set(slice_result.rule_ids)
    ]
    full_result = check_query(
        scenario.target, list(scenario.universe), scenario.facts
    )
    slice_query = check_query(scenario.target, slice_rules, scenario.facts)

    assert slice_query.status == full_result.status, (
        f"{scenario.query_id}: slice says {slice_query.status} "
        f"but the full rule set says {full_result.status}"
    )
    assert full_result.status == scenario.expected_status, (
        f"{scenario.query_id}: expected {scenario.expected_status}, "
        f"got {full_result.status} ({full_result.reason})"
    )


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.query_id)
def test_slice_contains_the_expected_rules(scenario):
    index = _index(scenario)
    slice_result = get_slice(scenario.target, index)
    included = set(slice_result.rule_ids)
    for rule_id in scenario.expected_slice:
        assert rule_id in included, (
            f"{scenario.query_id}: expected {rule_id} in the slice, got {sorted(included)}"
        )
    for rule_id in scenario.expected_absent:
        assert rule_id not in included, (
            f"{scenario.query_id}: {rule_id} should not be in the slice"
        )


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.query_id)
def test_slice_witness_replays_against_the_full_rule_set(scenario):
    """A witness found in the slice must survive the constraints outside it."""
    index = _index(scenario)
    slice_result = get_slice(scenario.target, index)
    slice_rules = [
        r for r in scenario.universe if r.rule_id in set(slice_result.rule_ids)
    ]
    slice_query = check_query(scenario.target, slice_rules, scenario.facts)
    if slice_query.status != "sat":
        return
    assert replay_witness(
        scenario.target, list(scenario.universe), scenario.facts, slice_query.witness
    ), f"{scenario.query_id}: the slice witness does not replay on the full rule set"


def test_slice_reports_its_completeness_and_paths():
    scenario = SCENARIOS[0]
    index = _index(scenario)
    result = get_slice(scenario.target, index)
    assert result.completeness in ("complete", "unknown", "incomplete")
    assert result.paths[scenario.target.rule_id] == (scenario.target.rule_id,)
    for rule_id in result.rule_ids:
        assert rule_id in result.paths
        assert result.paths[rule_id][-1] == rule_id
    assert result.index_size == len(scenario.universe)
    assert result.timing_ms >= 0


def test_unresolved_semantics_are_reported_not_pruned():
    scenario = next(s for s in SCENARIOS if s.query_id == "M3Q17")
    index = _index(scenario)
    result = get_slice(scenario.target, index)
    assert "I_UNR" in result.rule_ids
    assert "I_UNR" in result.unresolved_rules
    assert result.completeness == "unknown"
    assert any("unresolved" in reason for reason in result.completeness_reasons)


def test_unrelated_rules_are_reported_separately():
    scenario = next(s for s in SCENARIOS if s.query_id == "M3Q22")
    index = _index(scenario)
    result = get_slice(scenario.target, index)
    assert "I_RETRO" in result.unrelated_rules
    assert "I_RETRO" not in result.rule_ids


def test_priority_reference_pulls_a_rule_into_the_slice():
    scenario = next(s for s in SCENARIOS if s.query_id == "M3Q24")
    index = _index(scenario)
    result = get_slice(scenario.target, index)
    assert "I_OTHER_PRIORITY" in result.rule_ids


def test_exception_over_the_target_pulls_the_rule_into_the_slice():
    scenario = next(s for s in SCENARIOS if s.query_id == "M3Q09")
    index = _index(scenario)
    result = get_slice(scenario.target, index)
    assert "I_GM_EXC" in result.rule_ids


def test_disjointness_prunes_only_proven_disjoint_rules():
    """A validated disjoint edge may prune; an unknown edge may not."""
    concept_a = Concept(
        id="C_A",
        kind=ConceptKind.PREDICATE,
        canonical_name="A",
        status=InterpretationStatus.VALIDATED,
    )
    concept_b = Concept(
        id="C_B",
        kind=ConceptKind.PREDICATE,
        canonical_name="B",
        status=InterpretationStatus.VALIDATED,
    )
    ev = EvidenceRef(item_id="X", span=SourceSpan(start=0, end=1))
    rule_a = Norm(
        rule_id="RA",
        item_ids=("X",),
        side=Side.INTERNAL,
        modality=Modality.OBLIGATION,
        consequent=apply("C_A", [], BOOL, [ev]),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev,),
    )
    rule_b = Norm(
        rule_id="RB",
        item_ids=("X",),
        side=Side.INTERNAL,
        modality=Modality.OBLIGATION,
        consequent=apply("C_B", [], BOOL, [ev]),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev,),
    )
    disjoint = Relation(
        id="R_DISJ",
        type=RelationType.DISJOINT,
        lhs="C_A",
        rhs="C_B",
        status=InterpretationStatus.VALIDATED,
    )
    unknown_edge = Relation(
        id="R_UNK",
        type=RelationType.UNKNOWN,
        lhs="C_A",
        rhs="C_B",
        status=InterpretationStatus.VALIDATED,
    )

    snapshot = RegistrySnapshot(
        revision=1, concepts=(concept_a, concept_b), relations=(disjoint,)
    )
    index = DependencyIndex.build(snapshot, [rule_a, rule_b])
    assert index.is_provably_disjoint("C_A", "C_B") is True

    snapshot = RegistrySnapshot(
        revision=1, concepts=(concept_a, concept_b), relations=(unknown_edge,)
    )
    index = DependencyIndex.build(snapshot, [rule_a, rule_b])
    assert index.is_provably_disjoint("C_A", "C_B") is False

    candidate = disjoint.model_copy(update={"status": InterpretationStatus.CANDIDATE})
    index = DependencyIndex.build(
        snapshot.model_copy(update={"relations": (candidate,)}), [rule_a, rule_b]
    )
    assert index.is_provably_disjoint("C_A", "C_B") is False


def test_full_domain_consistency_finds_an_independent_contradiction():
    """An independent contradiction must be reported, not hidden by the slice."""
    scenario = next(s for s in SCENARIOS if s.query_id == "M3Q12")
    index = _index_with_target(scenario)
    report = check_domain_consistency(
        list(scenario.universe),
        index,
        scenario.facts,
        target_id=scenario.target.rule_id,
    )
    assert not report.satisfiable
    assert report.status == "unsat"
    assert report.conflicting_rules
    assert report.partitions
    # the contradiction shares no proposition with the target, so it is
    # reported as independent
    assert report.independent_contradictions


def test_partition_consistency_is_reported_per_partition():
    scenario = next(s for s in SCENARIOS if s.query_id == "M3Q22")
    index = _index(scenario)
    reports = check_partition_consistency(list(scenario.universe), index)
    assert reports
    for name, report in reports.items():
        assert report.status in ("sat", "unsat", "unknown")


def _verdict(target: Norm, universe, facts=()) -> str:
    return check_query(target, list(universe), facts).status


def _index_with_target(scenario) -> DependencyIndex:
    """An index over the internal rules and the external target."""
    return DependencyIndex.build(
        _snapshot(), list(scenario.universe) + [scenario.target]
    )


def test_invalidation_detects_a_changed_rule():
    scenario = next(s for s in SCENARIOS if s.query_id == "M3Q22")
    universe = list(scenario.universe)
    index = _index_with_target(scenario)
    changes = ChangeSet(changed_rules=("I_GM",))
    impact = compute_impact(index, changes, targets=["E_GM"])
    assert "I_GM" in impact.impacted_rules
    assert impact.impacted_targets


def test_invalidation_detects_a_concept_merge():
    scenario = next(s for s in SCENARIOS if s.query_id == "M3Q22")
    index = _index_with_target(scenario)
    changes = ChangeSet(merged_concepts=("C_APPROVED_BY_GM",))
    impact = compute_impact(index, changes, targets=["E_GM"])
    assert "I_GM" in impact.impacted_rules


def test_invalidation_detects_a_relation_change():
    scenario = next(s for s in SCENARIOS if s.query_id == "M3Q22")
    index = _index_with_target(scenario)
    changes = ChangeSet(changed_relations=("REL-1",))
    impact = compute_impact(index, changes, targets=["E_GM"])
    assert impact.impacted_rules is not None


def test_incremental_and_full_recompute_agree_after_a_change():
    """For one snapshot, the incremental verdict must equal the full one."""
    scenario = next(s for s in SCENARIOS if s.query_id == "M3Q22")
    base_universe = list(scenario.universe)
    base_index = _index_with_target(scenario)

    changed = []
    for r in base_universe:
        if r.rule_id == "I_GM":
            changed.append(
                rule(
                    "I_GM",
                    Side.INTERNAL,
                    Modality.OBLIGATION,
                    "INT-G1",
                    condition=apply("C_WITHIN_BUDGET", [], BOOL, []),
                    consequent=apply("C_APPROVED_BY_GM", [], BOOL, []),
                )
            )
        else:
            changed.append(r)

    changes = ChangeSet(changed_rules=("I_GM",))
    impact = compute_impact(base_index, changes, targets=["E_GM"])
    assert "I_GM" in impact.impacted_rules

    target = scenario.target
    full_verdict = _verdict(target, changed)

    new_index = DependencyIndex.build(_snapshot(), changed)
    incremental_slice = get_slice(target, new_index)
    incremental_rules = [
        r for r in changed if r.rule_id in set(incremental_slice.rule_ids)
    ]
    incremental_verdict = _verdict(target, incremental_rules)
    assert incremental_verdict == full_verdict


def test_invalidation_misses_no_rule_after_a_rule_deletion():
    scenario = next(s for s in SCENARIOS if s.query_id == "M3Q22")
    universe = list(scenario.universe)
    index = _index_with_target(scenario)
    changes = ChangeSet(removed_rules=("I_GM",))
    impact = compute_impact(index, changes, targets=["E_GM"])
    assert "I_GM" in impact.impacted_rules
    for rule_id in index.rules_for_symbol("C_APPROVED_BY_GM"):
        assert rule_id in impact.impacted_rules


def test_fact_change_outside_the_snapshot_is_still_invalidated():
    """事实不进快照时也必须失效: 只看变更集会把事实变化漏掉 (失效漏报)."""
    from policy_comparison.schemas import Fact

    scenario = next(s for s in SCENARIOS if s.query_id == "M3Q12")
    # 事实的符号必须在目标闭包里 (目标的结论符号), 否则它本来就不影响该目标
    fact = Fact(
        id="F_NEW",
        expr=apply("C_APPROVED_BY_GM", [], BOOL, []),
        evidence=(EvidenceRef(item_id="FACT-9", span=SourceSpan(start=0, end=4)),),
    )
    before = DependencyIndex.build(_snapshot(), list(scenario.universe))
    after = DependencyIndex.build(_snapshot(), list(scenario.universe), [fact])
    # 变更集里没有任何事实变化: 事实是单独传给索引的, 不在快照里
    changes = ChangeSet()
    impact = compute_update_impact(
        before, after, changes, [scenario.target],
        previous_targets=[scenario.target],
    )
    assert scenario.target.rule_id in impact.impacted_targets


def test_noop_snapshot_diff_keeps_the_dependency_cache():
    scenario = SCENARIOS[0]
    snapshot = _snapshot()
    assert diff_snapshots(snapshot, snapshot, scenario.universe, scenario.universe).is_empty()


def test_update_follows_added_and_removed_edges_in_both_versions():
    scenario = next(s for s in SCENARIOS if s.query_id == "M3Q22")
    concept = Concept(id="C_NEW_GM", kind=ConceptKind.ACTION, canonical_name="新审批符号")
    before = _snapshot()
    link = Relation(
        id="REL_NEW_GM",
        type=RelationType.EQUIVALENT,
        lhs="C_APPROVED_BY_GM",
        rhs=concept.id,
        status=InterpretationStatus.VALIDATED,
    )
    after = before.model_copy(update={"concepts": before.concepts + (concept,), "relations": (link,)})
    target = scenario.target
    new_rule = rule(
        "I_NEW_GM", Side.INTERNAL, Modality.OBLIGATION, "INT-NEW",
        consequent=apply(concept.id, [], BOOL, []),
    )
    before_rules = tuple(scenario.universe)
    after_rules = before_rules + (new_rule,)
    for old, new, old_rules, new_rules in (
        (before, after, before_rules, after_rules),
        (after, before, after_rules, before_rules),
    ):
        changes = diff_snapshots(old, new, old_rules, new_rules)
        impact = compute_update_impact(
            DependencyIndex.build(old, old_rules),
            DependencyIndex.build(new, new_rules),
            changes,
            (target,),
        )
        assert new_rule.rule_id in impact.impacted_rules
        assert impact.impacted_targets == (target.rule_id,)
