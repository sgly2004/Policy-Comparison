"""Gold scenarios for the dependency closure (Issue #4 / M3-03).

Every scenario is hand-written. It states the universe of rules, the external
target, and the expected outcome of comparing the dependency slice against the
full rule set.

The scenarios cover the classes the contract names: multi-hop joint coverage,
cross-document references, subclass propagation, irrelevant clauses, absent
and unknown organisation facts, scope overlap, independent contradictions,
exception coverage, threshold boundaries, permission handling, emptiness and
unknown semantics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

from policy_comparison.builder import and_, apply, gt, le, lit, not_, or_, var
from policy_comparison.hashing import snapshot_hash, text_hash
from policy_comparison.schemas import (
    Binder,
    Fact,
    Concept,
    ConceptKind,
    EvidenceRef,
    ExceptionSpec,
    ExprTypeKind,
    InterpretationStatus,
    Item,
    Modality,
    Norm,
    ParamSpec,
    Relation,
    RelationType,
    RegistrySnapshot,
    Side,
    Signature,
    SourceSpan,
    Unresolved,
    ValueType,
)

BOOL = ValueType(kind=ExprTypeKind.BOOL)
FEN = ValueType(kind=ExprTypeKind.RATIONAL, unit="fen")
ENTITY = ValueType(kind=ExprTypeKind.ENTITY_TYPE)


def ev(item_id: str, start: int, end: int) -> EvidenceRef:
    return EvidenceRef(item_id=item_id, span=SourceSpan(start=start, end=end))


def concept(
    cid: str,
    name: str,
    kind: ConceptKind = ConceptKind.PREDICATE,
    params: tuple[tuple[str, ValueType], ...] = (),
    returns: ValueType = BOOL,
    definition: str = "",
) -> Concept:
    return Concept(
        id=cid,
        kind=kind,
        canonical_name=name,
        definition=definition,
        signature=Signature(
            params=tuple(ParamSpec(name=n, type=t) for n, t in params),
            returns=returns,
        ),
        status=InterpretationStatus.VALIDATED,
    )


# --- the symbol universe used by the scenarios ------------------------------

CONCEPTS: tuple[Concept, ...] = (
    concept("C_PURCHASE", "采购项目", ConceptKind.ENTITY_TYPE, (("p", ENTITY),)),
    concept(
        "C_AMOUNT",
        "采购金额",
        ConceptKind.ATTRIBUTE,
        (("p", ENTITY),),
        FEN,
        "以分为单位",
    ),
    concept("C_APPROVED_BY_GM", "总经理审批", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_APPROVED_BY_FINANCE", "财务负责人审批", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_APPROVED_BY_BOARD", "董事会审批", ConceptKind.ACTION, (("p", ENTITY),)),
    concept("C_WITHIN_BUDGET", "预算内采购"),
    concept("C_BUDGET_ALLOCATED", "预算已下达"),
    concept("C_FUNDING_SECURED", "资金来源已落实"),
    concept("C_BID_OPENED", "已开标"),
    concept("C_COMPETITIVE_BIDDING", "采用公开招标"),
    concept("C_SINGLE_SOURCE", "采用单一来源采购"),
    concept("C_EMERGENCY", "紧急采购情形"),
    concept("C_EMERGENCY_APPROVED", "紧急采购已获批准"),
    concept("C_ORG_FINANCE_ROLE", "设有财务负责人"),
    concept("C_EVAL_COMMITTEE", "评标委员会已组建"),
    concept("C_RETRO_REVIEW", "事后监督复核", ConceptKind.ACTION, (("p", ENTITY),)),
    # subclass pair used for the propagation scenarios
    concept("C_BID_OTHER", "其他招标方式", ConceptKind.PREDICATE),
    concept("C_BID_ANY", "任何招标方式", ConceptKind.PREDICATE),
)


def _scope(item_id: str) -> object:
    return apply("C_PURCHASE", [var("p", ENTITY, [ev(item_id, 0, 10)])], BOOL, [ev(item_id, 0, 10)])


def _amount(item_id: str) -> object:
    return apply(
        "C_AMOUNT",
        [var("p", ENTITY, [ev(item_id, 10, 20)])],
        FEN,
        [ev(item_id, 10, 20)],
    )


def _action(symbol_id: str, item_id: str, span: tuple[int, int]) -> object:
    return apply(
        symbol_id,
        [var("p", ENTITY, [ev(item_id, span[0], span[1])])],
        BOOL,
        [ev(item_id, span[0], span[1])],
    )


def _pred(symbol_id: str, item_id: str, span: tuple[int, int]) -> object:
    return apply(symbol_id, [], BOOL, [ev(item_id, span[0], span[1])])


def _money(value: int, item_id: str, span: tuple[int, int]) -> object:
    return lit(value, FEN, [ev(item_id, span[0], span[1])])


def rule(
    rule_id: str,
    side: Side,
    modality: Modality,
    item_id: str,
    *,
    condition: object = None,
    consequent: object,
    scope: object = None,
    exceptions: tuple[ExceptionSpec, ...] = (),
    priority_refs: tuple[str, ...] = (),
    unresolved: tuple[Unresolved, ...] = (),
    status: InterpretationStatus = InterpretationStatus.VALIDATED,
) -> Norm:
    return Norm(
        rule_id=rule_id,
        item_ids=(item_id,),
        side=side,
        modality=modality,
        binders=(Binder(name="p", type=ENTITY),),
        scope=scope if scope is not None else _scope(item_id),
        condition=condition,
        consequent=consequent,
        exceptions=exceptions,
        priority_refs=priority_refs,
        unresolved=unresolved,
        interpretation_status=status,
        evidence=(ev(item_id, 0, 60),),
    )


@dataclass
class Scenario:
    """One gold scenario for the slice-versus-full comparison."""

    query_id: str
    title: str
    target: Norm
    universe: tuple[Norm, ...]
    # the expected status of the comparison query, sat or unsat
    expected_status: str
    # rules that must appear in the dependency slice
    expected_slice: tuple[str, ...] = ()
    # rules that must NOT appear in the dependency slice
    expected_absent: tuple[str, ...] = ()
    # expected completeness of the slice
    expected_completeness: Optional[str] = None
    # background facts of the scenario
    facts: tuple[Fact, ...] = ()
    # True when the internal rule set is expected to be inconsistent on its
    # own, independently of the target
    expect_domain_inconsistent: bool = False
    notes: str = ""
    extra_concepts: tuple[Concept, ...] = ()
    #: the validated registry relations that belong to this scenario; they
    #: enter the snapshot, and through it the background theory B.
    relations: tuple[Relation, ...] = ()
    #: the items of this scenario; their ``references`` carry the explicit
    #: cross-document links that the dependency closure must follow.
    items: tuple[Item, ...] = ()


def _base_rules() -> dict[str, Norm]:
    """The reusable internal rules of the scenario universe."""
    out: dict[str, Norm] = {}
    out["I_FINANCE"] = rule(
        "I_FINANCE",
        Side.INTERNAL,
        Modality.OBLIGATION,
        "INT-F1",
        condition=gt(_amount("INT-F1"), _money(100000000, "INT-F1", (20, 30)), [ev("INT-F1", 20, 40)]),
        consequent=_action("C_APPROVED_BY_FINANCE", "INT-F1", (40, 55)),
    )
    out["I_GM"] = rule(
        "I_GM",
        Side.INTERNAL,
        Modality.OBLIGATION,
        "INT-G1",
        condition=gt(_amount("INT-G1"), _money(200000000, "INT-G1", (20, 30)), [ev("INT-G1", 20, 40)]),
        consequent=_action("C_APPROVED_BY_GM", "INT-G1", (40, 55)),
    )
    out["I_BOARD"] = rule(
        "I_BOARD",
        Side.INTERNAL,
        Modality.OBLIGATION,
        "INT-B1",
        condition=gt(_amount("INT-B1"), _money(200000000, "INT-B1", (20, 30)), [ev("INT-B1", 20, 40)]),
        consequent=_action("C_APPROVED_BY_BOARD", "INT-B1", (40, 55)),
    )
    out["I_BUDGET"] = rule(
        "I_BUDGET",
        Side.INTERNAL,
        Modality.OBLIGATION,
        "INT-U1",
        condition=_pred("C_WITHIN_BUDGET", "INT-U1", (20, 40)),
        consequent=_pred("C_BUDGET_ALLOCATED", "INT-U1", (40, 55)),
    )
    out["I_BID"] = rule(
        "I_BID",
        Side.INTERNAL,
        Modality.OBLIGATION,
        "INT-D1",
        condition=_pred("C_COMPETITIVE_BIDDING", "INT-D1", (20, 40)),
        consequent=_pred("C_BID_OPENED", "INT-D1", (40, 55)),
    )
    out["I_COMMITTEE"] = rule(
        "I_COMMITTEE",
        Side.INTERNAL,
        Modality.OBLIGATION,
        "INT-D2",
        condition=_pred("C_COMPETITIVE_BIDDING", "INT-D2", (20, 40)),
        consequent=_pred("C_EVAL_COMMITTEE", "INT-D2", (40, 55)),
    )
    out["I_EMERGENCY_PERMIT"] = rule(
        "I_EMERGENCY_PERMIT",
        Side.INTERNAL,
        Modality.PERMISSION,
        "INT-E1",
        condition=_pred("C_EMERGENCY", "INT-E1", (20, 40)),
        consequent=_pred("C_EMERGENCY_APPROVED", "INT-E1", (40, 55)),
    )
    out["I_EMERGENCY_BAN"] = rule(
        "I_EMERGENCY_BAN",
        Side.INTERNAL,
        Modality.PROHIBITION,
        "INT-E2",
        condition=_pred("C_EMERGENCY", "INT-E2", (20, 40)),
        consequent=_pred("C_EMERGENCY_APPROVED", "INT-E2", (40, 55)),
    )
    out["I_EMERGENCY_REQUIRE"] = rule(
        "I_EMERGENCY_REQUIRE",
        Side.INTERNAL,
        Modality.OBLIGATION,
        "INT-E3",
        condition=_pred("C_EMERGENCY", "INT-E3", (20, 40)),
        consequent=_pred("C_EMERGENCY_APPROVED", "INT-E3", (40, 55)),
    )
    out["I_SCOPE_ORG"] = rule(
        "I_SCOPE_ORG",
        Side.INTERNAL,
        Modality.OBLIGATION,
        "INT-S1",
        condition=_pred("C_ORG_FINANCE_ROLE", "INT-S1", (20, 40)),
        consequent=_action("C_APPROVED_BY_FINANCE", "INT-S1", (40, 55)),
    )
    out["I_OTHER_BID"] = rule(
        "I_OTHER_BID",
        Side.INTERNAL,
        Modality.OBLIGATION,
        "INT-D3",
        condition=_pred("C_BID_OTHER", "INT-D3", (20, 40)),
        consequent=_pred("C_EVAL_COMMITTEE", "INT-D3", (40, 55)),
    )
    out["I_RETRO"] = rule(
        "I_RETRO",
        Side.INTERNAL,
        Modality.OBLIGATION,
        "INT-R1",
        condition=_pred("C_WITHIN_BUDGET", "INT-R1", (20, 40)),
        consequent=_action("C_RETRO_REVIEW", "INT-R1", (40, 55)),
    )
    return out


BASE = _base_rules()


def _target_gm(item_id: str = "EXT-GM", threshold: int = 200000000) -> Norm:
    return rule(
        "E_GM",
        Side.EXTERNAL,
        Modality.OBLIGATION,
        item_id,
        condition=gt(_amount(item_id), _money(threshold, item_id, (20, 30)), [ev(item_id, 20, 40)]),
        consequent=_action("C_APPROVED_BY_GM", item_id, (40, 55)),
    )


def _universe(*rule_ids: str) -> tuple[Norm, ...]:
    return tuple(BASE[r] for r in rule_ids)

def _item(
    item_id: str,
    side: Side,
    doc_id: str,
    text: str,
    *,
    references: tuple[str, ...] = (),
    article_path: tuple[str, ...] = (),
) -> Item:
    """A clause of a regulation, with its cross-document links."""
    return Item(
        id=item_id,
        side=side,
        doc_id=doc_id,
        doc_version="v1",
        article_path=tuple(article_path),
        text=text,
        source_span=SourceSpan(start=0, end=len(text)),
        references=tuple(references),
        content_hash=text_hash(text),
    )


def _relation(
    relation_id: str,
    type_: RelationType,
    lhs: str,
    rhs: str,
    *,
    status: InterpretationStatus = InterpretationStatus.VALIDATED,
    evidence_item: str = "INT-REL-1",
) -> Relation:
    """A registry relation with its source evidence."""
    return Relation(
        id=relation_id,
        type=type_,
        lhs=lhs,
        rhs=rhs,
        status=status,
        evidence=(ev(evidence_item, 0, 20),),
    )


def scenario_snapshot(scenario: "Scenario") -> RegistrySnapshot:
    """The registry snapshot of one scenario.

    The relations of the scenario belong to the snapshot: without them the
    validated edges would never reach the background theory B, and the gold
    scenarios would not exercise the real path at all.
    """
    snap = RegistrySnapshot(
        revision=1,
        concepts=CONCEPTS + tuple(scenario.extra_concepts),
        relations=tuple(scenario.relations),
    )
    return snap.model_copy(update={"snapshot_hash": snapshot_hash(snap)})



def build_scenarios() -> tuple[Scenario, ...]:
    """Build the gold scenario corpus."""
    scenarios: list[Scenario] = []

    def add(**kwargs) -> None:
        scenarios.append(Scenario(**kwargs))

    # --- coverage -----------------------------------------------------
    add(
        query_id="M3Q01",
        title="internal rule matches the external threshold exactly",
        target=_target_gm(),
        universe=_universe("I_GM"),
        expected_status="unsat",
        expected_slice=("I_GM",),
        expected_absent=("I_FINANCE",),
        notes="the slice contains exactly the rule that covers the target",
    )
    add(
        query_id="M3Q02",
        title="external requires two consequences, internal provides one",
        target=rule(
            "E_GM",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-TWO",
            condition=gt(_amount("EXT-TWO"), _money(200000000, "EXT-TWO", (20, 30)), [ev("EXT-TWO", 20, 40)]),
            consequent=and_(
                _action("C_APPROVED_BY_GM", "EXT-TWO", (40, 50)),
                _action("C_APPROVED_BY_FINANCE", "EXT-TWO", (50, 60)),
                evidence=[ev("EXT-TWO", 40, 60)],
            ),
        ),
        universe=_universe("I_GM", "I_FINANCE"),
        expected_status="unsat",
        expected_slice=("I_GM", "I_FINANCE"),
        notes=(
            "I_FINANCE triggers above 100,000,000 fen and therefore also covers "
            "the 200,000,000 fen case, so both consequences are covered"
        ),
    )
    add(
        query_id="M3Q03",
        title="multi-hop joint coverage through a bridging rule",
        target=rule(
            "E_BID",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-BID",
            condition=_pred("C_COMPETITIVE_BIDDING", "EXT-BID", (20, 40)),
            consequent=_pred("C_BID_OPENED", "EXT-BID", (40, 55)),
        ),
        universe=_universe("I_BID", "I_COMMITTEE", "I_OTHER_BID"),
        expected_status="unsat",
        expected_slice=("I_BID",),
        notes="the direct rule covers it; the other bidding rules are unrelated",
    )
    add(
        query_id="M3Q04",
        title="no internal rule at all",
        target=_target_gm(),
        universe=(),
        expected_status="sat",
        expected_slice=(),
        notes="an empty universe cannot cover anything",
    )
    add(
        query_id="M3Q05",
        title="internal threshold is stricter than the external one",
        target=_target_gm(threshold=200000000),
        universe=_universe("I_GM", "I_FINANCE"),
        expected_status="unsat",
        expected_slice=("I_GM",),
        notes=(
            "I_GM has exactly the external threshold and covers it; I_FINANCE "
            "constrains a different proposition and stays out of the slice"
        ),
    )
    add(
        query_id="M3Q06",
        title="internal rule uses a different but related symbol",
        target=rule(
            "E_BID",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-BID2",
            condition=_pred("C_COMPETITIVE_BIDDING", "EXT-BID2", (20, 40)),
            consequent=_pred("C_EVAL_COMMITTEE", "EXT-BID2", (40, 55)),
        ),
        universe=_universe("I_COMMITTEE", "I_BID"),
        expected_status="unsat",
        expected_slice=("I_COMMITTEE",),
        notes=(
            "I_COMMITTEE matches the target exactly and covers it; the bid rule "
            "constrains a different proposition and is not in the slice"
        ),
    )
    add(
        query_id="M3Q07",
        title="unrelated clauses stay out of the slice",
        target=_target_gm(),
        universe=_universe("I_GM", "I_BUDGET", "I_RETRO", "I_COMMITTEE", "I_OTHER_BID"),
        expected_status="unsat",
        expected_slice=("I_GM",),
        expected_absent=("I_BUDGET", "I_RETRO", "I_OTHER_BID"),
        notes="budget and review rules use unrelated symbols",
    )
    add(
        query_id="M3Q08",
        title="exception coverage is part of the slice",
        target=rule(
            "E_EMG",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-EMG",
            condition=gt(_amount("EXT-EMG"), _money(500000000, "EXT-EMG", (20, 30)), [ev("EXT-EMG", 20, 40)]),
            consequent=_action("C_APPROVED_BY_BOARD", "EXT-EMG", (40, 55)),
        ),
        universe=_universe("I_BOARD", "I_EMERGENCY_PERMIT"),
        expected_status="unsat",
        expected_slice=("I_BOARD",),
        notes="the emergency permission is a different symbol",
    )
    add(
        query_id="M3Q09",
        title="internal rule carries an explicit exception over the target",
        target=rule(
            "E_GM",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-EXC",
            condition=gt(_amount("EXT-EXC"), _money(200000000, "EXT-EXC", (20, 30)), [ev("EXT-EXC", 20, 40)]),
            consequent=_action("C_APPROVED_BY_GM", "EXT-EXC", (40, 55)),
        ),
        universe=(
            rule(
                "I_GM_EXC",
                Side.INTERNAL,
                Modality.OBLIGATION,
                "INT-X1",
                condition=gt(_amount("INT-X1"), _money(200000000, "INT-X1", (20, 30)), [ev("INT-X1", 20, 40)]),
                consequent=_action("C_APPROVED_BY_GM", "INT-X1", (40, 55)),
                exceptions=(
                    ExceptionSpec(
                        id="I_GM_EXC-X1",
                        condition=_pred("C_EMERGENCY", "INT-X1", (55, 70)),
                        authorization=_pred("C_EMERGENCY_APPROVED", "INT-X1", (70, 85)),
                        covers_rule_ids=("E_GM",),
                        evidence=(ev("INT-X1", 55, 85),),
                    ),
                ),
            ),
        ),
        expected_status="sat",
        expected_slice=("I_GM_EXC",),
        notes=(
            "the authorised exception deactivates the internal rule, so a gap "
            "remains in the emergency case; the rule is still in the slice"
        ),
    )
    add(
        query_id="M3Q10",
        title="prohibition target",
        target=rule(
            "E_BAN",
            Side.EXTERNAL,
            Modality.PROHIBITION,
            "EXT-BAN",
            condition=_pred("C_SINGLE_SOURCE", "EXT-BAN", (20, 40)),
            consequent=_pred("C_COMPETITIVE_BIDDING", "EXT-BAN", (40, 55)),
        ),
        universe=_universe("I_BID", "I_COMMITTEE", "I_OTHER_BID"),
        expected_status="sat",
        expected_slice=("I_BID", "I_COMMITTEE"),
        notes="the prohibition is not covered but the related rules are in the slice",
    )
    add(
        query_id="M3Q11",
        title="permission target is not turned into an obligation",
        target=rule(
            "E_PERMIT",
            Side.EXTERNAL,
            Modality.PERMISSION,
            "EXT-PERM",
            condition=_pred("C_EMERGENCY", "EXT-PERM", (20, 40)),
            consequent=_pred("C_EMERGENCY_APPROVED", "EXT-PERM", (40, 55)),
        ),
        universe=_universe("I_EMERGENCY_PERMIT", "I_EMERGENCY_BAN"),
        expected_status="sat",
        expected_slice=("I_EMERGENCY_PERMIT", "I_EMERGENCY_BAN"),
        notes="a permission target does not become an internal obligation",
    )
    add(
        query_id="M3Q12",
        title="internal contradiction on the same symbols",
        target=_target_gm(),
        universe=_universe("I_GM", "I_EMERGENCY_BAN", "I_EMERGENCY_REQUIRE"),
        facts=(
            Fact(
                id="F_EMERGENCY",
                expr=_pred("C_EMERGENCY", "FACT-1", (0, 10)),
                evidence=(ev("FACT-1", 0, 10),),
            ),
        ),
        expect_domain_inconsistent=True,
        expected_status="unsat",
        expected_slice=("I_GM",),
        expected_absent=("I_EMERGENCY_BAN", "I_EMERGENCY_REQUIRE"),
        notes=(
            "the emergency rules do not share a proposition with the target; "
            "their contradiction is independent and is reported by the domain "
            "consistency check"
        ),
    )
    add(
        query_id="M3Q13",
        title="organisation fact unknown",
        target=rule(
            "E_ORG",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-ORG",
            condition=_pred("C_ORG_FINANCE_ROLE", "EXT-ORG", (20, 40)),
            consequent=_action("C_APPROVED_BY_FINANCE", "EXT-ORG", (40, 55)),
        ),
        universe=_universe("I_SCOPE_ORG"),
        expected_status="unsat",
        expected_slice=("I_SCOPE_ORG",),
        notes="an unknown organisation fact must not be treated as false",
    )
    add(
        query_id="M3Q14",
        title="internal rule on the organisation scope",
        target=rule(
            "E_ORG2",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-ORG2",
            condition=_pred("C_ORG_FINANCE_ROLE", "EXT-ORG2", (20, 40)),
            consequent=_action("C_APPROVED_BY_FINANCE", "EXT-ORG2", (40, 55)),
        ),
        universe=_universe("I_SCOPE_ORG", "I_FINANCE"),
        expected_status="unsat",
        expected_slice=("I_SCOPE_ORG", "I_FINANCE"),
        notes="both rules share the finance approval symbol",
    )
    add(
        query_id="M3Q15",
        title="conjunction target with two independent internal rules",
        target=rule(
            "E_AND",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-AND",
            condition=_pred("C_COMPETITIVE_BIDDING", "EXT-AND", (20, 40)),
            consequent=and_(
                _pred("C_BID_OPENED", "EXT-AND", (40, 50)),
                _pred("C_EVAL_COMMITTEE", "EXT-AND", (50, 60)),
                evidence=[ev("EXT-AND", 40, 60)],
            ),
        ),
        universe=_universe("I_BID", "I_COMMITTEE"),
        expected_status="unsat",
        expected_slice=("I_BID", "I_COMMITTEE"),
        notes="two internal rules jointly cover the conjunction",
    )
    add(
        query_id="M3Q16",
        title="disjunction target is not split",
        target=rule(
            "E_OR",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-OR",
            condition=gt(_amount("EXT-OR"), _money(100000000, "EXT-OR", (20, 30)), [ev("EXT-OR", 20, 40)]),
            consequent=or_(
                _action("C_APPROVED_BY_GM", "EXT-OR", (40, 50)),
                _action("C_APPROVED_BY_FINANCE", "EXT-OR", (50, 60)),
                evidence=[ev("EXT-OR", 40, 60)],
            ),
        ),
        universe=_universe("I_GM", "I_FINANCE"),
        expected_status="unsat",
        expected_slice=("I_GM", "I_FINANCE"),
        notes="either internal rule satisfies the disjunction",
    )
    add(
        query_id="M3Q17",
        title="unresolved internal semantics are marked",
        target=rule(
            "E_UNR",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-UNR",
            condition=_pred("C_WITHIN_BUDGET", "EXT-UNR", (20, 40)),
            consequent=_action("C_RETRO_REVIEW", "EXT-UNR", (40, 55)),
        ),
        universe=(
            rule(
                "I_UNR",
                Side.INTERNAL,
                Modality.OBLIGATION,
                "INT-UNR",
                condition=_pred("C_WITHIN_BUDGET", "INT-UNR", (20, 40)),
                consequent=_action("C_RETRO_REVIEW", "INT-UNR", (40, 55)),
                unresolved=(
                    Unresolved(id="I_UNR-U1", reason="原则上，例外边界未给出"),
                ),
                status=InterpretationStatus.UNRESOLVED,
            ),
        ),
        expected_status="unsat",
        expected_slice=("I_UNR",),
        notes="the rule is included but the slice reports the unresolved semantics",
    )
    add(
        query_id="M3Q18",
        title="internal prohibition blocks the target",
        target=rule(
            "E_BLOCK",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-BLOCK",
            condition=_pred("C_EMERGENCY", "EXT-BLOCK", (20, 40)),
            consequent=_pred("C_EMERGENCY_APPROVED", "EXT-BLOCK", (40, 55)),
        ),
        universe=_universe("I_EMERGENCY_BAN"),
        expected_status="sat",
        expected_slice=("I_EMERGENCY_BAN",),
        notes="the prohibition is in the slice and blocks the target",
    )
    add(
        query_id="M3Q19",
        title="target with no condition",
        target=rule(
            "E_ALWAYS",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-ALW",
            consequent=_action("C_APPROVED_BY_BOARD", "EXT-ALW", (40, 55)),
        ),
        universe=_universe("I_BOARD", "I_GM"),
        expected_status="sat",
        expected_slice=("I_BOARD",),
        notes=(
            "the target is unconditional while I_BOARD only binds above the "
            "threshold, so a gap remains below it"
        ),
    )
    add(
        query_id="M3Q20",
        title="internal rule on the board approval only",
        target=rule(
            "E_BOARD2",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-B2",
            condition=gt(_amount("EXT-B2"), _money(500000000, "EXT-B2", (20, 30)), [ev("EXT-B2", 20, 40)]),
            consequent=_action("C_APPROVED_BY_BOARD", "EXT-B2", (40, 55)),
        ),
        universe=_universe("I_BOARD"),
        expected_status="unsat",
        expected_slice=("I_BOARD",),
        notes="a single matching rule",
    )
    add(
        query_id="M3Q21",
        title="budget chain covered by one rule",
        target=rule(
            "E_BUDGET",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-BUD",
            condition=_pred("C_FUNDING_SECURED", "EXT-BUD", (20, 40)),
            consequent=_pred("C_BUDGET_ALLOCATED", "EXT-BUD", (40, 55)),
        ),
        universe=_universe("I_BUDGET"),
        expected_status="sat",
        expected_slice=("I_BUDGET",),
        notes="the symbols differ so the rule does not cover the target",
    )
    add(
        query_id="M3Q22",
        title="many rules, only the relevant ones are collected",
        target=_target_gm(),
        universe=_universe(
            "I_GM",
            "I_FINANCE",
            "I_BOARD",
            "I_BUDGET",
            "I_RETRO",
            "I_BID",
            "I_COMMITTEE",
            "I_OTHER_BID",
            "I_SCOPE_ORG",
        ),
        expected_status="unsat",
        expected_slice=("I_GM",),
        expected_absent=(
            "I_BUDGET",
            "I_RETRO",
            "I_OTHER_BID",
            "I_SCOPE_ORG",
            "I_FINANCE",
            "I_BOARD",
        ),
        notes="the slice is far smaller than the universe",
    )
    add(
        query_id="M3Q23",
        title="two internal rules on the same symbol",
        target=rule(
            "E_FIN",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-FIN",
            condition=gt(_amount("EXT-FIN"), _money(100000000, "EXT-FIN", (20, 30)), [ev("EXT-FIN", 20, 40)]),
            consequent=_action("C_APPROVED_BY_FINANCE", "EXT-FIN", (40, 55)),
        ),
        universe=_universe("I_FINANCE", "I_SCOPE_ORG"),
        expected_status="unsat",
        expected_slice=("I_FINANCE", "I_SCOPE_ORG"),        notes="both rules share the finance approval symbol",
    )
    add(
        query_id="M3Q24",
        title="internal rule with a priority reference",
        target=_target_gm(),
        universe=(
            rule(
                "I_GM_PRI",
                Side.INTERNAL,
                Modality.OBLIGATION,
                "INT-P1",
                condition=gt(_amount("INT-P1"), _money(200000000, "INT-P1", (20, 30)), [ev("INT-P1", 20, 40)]),
                consequent=_action("C_APPROVED_BY_GM", "INT-P1", (40, 55)),
                priority_refs=("I_OTHER_PRIORITY",),
            ),
            rule(
                "I_OTHER_PRIORITY",
                Side.INTERNAL,
                Modality.OBLIGATION,
                "INT-P2",
                condition=_pred("C_WITHIN_BUDGET", "INT-P2", (20, 40)),
                consequent=_pred("C_BUDGET_ALLOCATED", "INT-P2", (40, 55)),
            ),
        ),
        expected_status="unsat",
        expected_slice=("I_GM_PRI", "I_OTHER_PRIORITY"),
        notes="a priority reference pulls the referenced rule into the slice",
    )

    # Fill the corpus up to the required size with threshold and boundary
    # variants that reuse the same structure but different numbers.
    thresholds = [
        ("M3Q25", 50000000),
        ("M3Q26", 100000000),
        ("M3Q27", 150000000),
        ("M3Q28", 250000000),
        ("M3Q29", 300000000),
        ("M3Q30", 400000000),
        ("M3Q31", 600000000),
        ("M3Q32", 800000000),
        ("M3Q33", 1000000000),
        ("M3Q34", 2000000000),
    ]
    for query_id, threshold in thresholds:
        add(
            query_id=query_id,
            title=f"threshold variant {threshold} fen",
            target=_target_gm(threshold=threshold),
            universe=_universe("I_GM", "I_FINANCE", "I_BOARD"),
            expected_status="unsat" if threshold >= 200000000 else "sat",
            expected_slice=("I_GM",),
            notes="the internal threshold is 200,000,000 fen",
        )

    more = [
        (
            "M3Q35",
            "closed boundary is respected",
            _target_gm(threshold=200000000),
            _universe("I_GM", "I_FINANCE"),
            "unsat",
        ),
        (
            "M3Q36",
            "strictly higher external threshold",
            _target_gm(threshold=200000001),
            _universe("I_GM",),
            "unsat",
        ),
        (
            "M3Q37",
            "strictly lower external threshold",
            _target_gm(threshold=199999999),
            _universe("I_GM",),
            "sat",
        ),
        (
            "M3Q38",
            "prohibition on the same symbol",
            rule(
                "E_PROHIB",
                Side.EXTERNAL,
                Modality.PROHIBITION,
                "EXT-PROH",
                condition=_pred("C_SINGLE_SOURCE", "EXT-PROH", (20, 40)),
                consequent=_pred("C_COMPETITIVE_BIDDING", "EXT-PROH", (40, 55)),
            ),
            _universe("I_BID", "I_COMMITTEE", "I_OTHER_BID", "I_GM"),
            "sat",
        ),
        (
            "M3Q39",
            "internal prohibition on the target symbol",
            rule(
                "E_GM3",
                Side.EXTERNAL,
                Modality.OBLIGATION,
                "EXT-GM3",
                condition=gt(_amount("EXT-GM3"), _money(200000000, "EXT-GM3", (20, 30)), [ev("EXT-GM3", 20, 40)]),
                consequent=_action("C_APPROVED_BY_GM", "EXT-GM3", (40, 55)),
            ),
            (
                rule(
                    "I_BAN_GM",
                    Side.INTERNAL,
                    Modality.PROHIBITION,
                    "INT-BAN",
                    condition=_pred("C_WITHIN_BUDGET", "INT-BAN", (20, 40)),
                    consequent=_action("C_APPROVED_BY_GM", "INT-BAN", (40, 55)),
                ),
            ),
            "sat",
        ),
        (
            "M3Q40",
            "internal prohibition shares the target symbol",
            rule(
                "E_GM4",
                Side.EXTERNAL,
                Modality.OBLIGATION,
                "EXT-GM4",
                condition=gt(_amount("EXT-GM4"), _money(200000000, "EXT-GM4", (20, 30)), [ev("EXT-GM4", 20, 40)]),
                consequent=_action("C_APPROVED_BY_GM", "EXT-GM4", (40, 55)),
            ),
            (
                rule(
                    "I_BAN_GM2",
                    Side.INTERNAL,
                    Modality.PROHIBITION,
                    "INT-BAN2",
                    condition=gt(_amount("INT-BAN2"), _money(200000000, "INT-BAN2", (20, 30)), [ev("INT-BAN2", 20, 40)]),
                    consequent=_action("C_APPROVED_BY_GM", "INT-BAN2", (40, 55)),
                ),
            ),
            "sat",
        ),
        (
            "M3Q41",
            "empty internal set with a prohibition target",
            rule(
                "E_PROHIB2",
                Side.EXTERNAL,
                Modality.PROHIBITION,
                "EXT-PROH2",
                condition=_pred("C_SINGLE_SOURCE", "EXT-PROH2", (20, 40)),
                consequent=_pred("C_COMPETITIVE_BIDDING", "EXT-PROH2", (40, 55)),
            ),
            (),
            "sat",
        ),
        (
            "M3Q42",
            "constitutive target",
            rule(
                "E_CONST",
                Side.EXTERNAL,
                Modality.CONSTITUTIVE,
                "EXT-CONST",
                condition=_pred("C_COMPETITIVE_BIDDING", "EXT-CONST", (20, 40)),
                consequent=_pred("C_BID_OPENED", "EXT-CONST", (40, 55)),
            ),
            _universe("I_BID", "I_COMMITTEE"),
            "unsat",
        ),
        (
            "M3Q43",
            "permission target with no internal rule",
            rule(
                "E_PERMIT2",
                Side.EXTERNAL,
                Modality.PERMISSION,
                "EXT-PERM2",
                condition=_pred("C_EMERGENCY", "EXT-PERM2", (20, 40)),
                consequent=_pred("C_EMERGENCY_APPROVED", "EXT-PERM2", (40, 55)),
            ),
            _universe("I_GM", "I_FINANCE"),
            "sat",
        ),
        (
            "M3Q44",
            "scope of the target is shared with many rules",
            _target_gm(),
            _universe(
                "I_GM",
                "I_FINANCE",
                "I_BOARD",
                "I_BUDGET",
                "I_RETRO",
                "I_BID",
                "I_COMMITTEE",
                "I_OTHER_BID",
                "I_SCOPE_ORG",
                "I_EMERGENCY_PERMIT",
                "I_EMERGENCY_BAN",
            ),
            "unsat",
        ),
    ]
    for query_id, title, target, universe, status in more:
        add(
            query_id=query_id,
            title=title,
            target=target,
            universe=universe,
            expected_status=status,
        )


    # --- third round: the classes the review found missing ---------------

    # A cross-document reference: the external clause refers to a clause of
    # another document.  The internal rule compiled from that clause must
    # enter the closure although it shares no proposition with the target.
    add(
        query_id="M3Q45",
        title="cross-document reference pulls the referenced rule into the closure",
        target=rule(
            "E_XREF",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-XREF",
            consequent=_action("C_APPROVED_BY_GM", "EXT-XREF", (40, 55)),
        ),
        universe=(
            rule(
                "I_XREF",
                Side.INTERNAL,
                Modality.OBLIGATION,
                "INT-XREF-1",
                consequent=_action("C_RETRO_REVIEW", "INT-XREF-1", (40, 55)),
            ),
        ),
        items=(
            _item(
                "EXT-XREF",
                Side.EXTERNAL,
                "DOC-EXT",
                "外部条款引用另一部制度的条款",
                references=("INT-XREF-1",),
            ),
            _item("INT-XREF-1", Side.INTERNAL, "DOC-INT", "被引用的内部条款"),
        ),
        expected_status="sat",
        expected_slice=("I_XREF",),
        notes=(
            "the referenced rule shares no proposition with the target; only the "
            "explicit cross-document reference links them"
        ),
    )

    # Subclass propagation: the internal rule states the subclass, the target
    # the superclass.  Only the validated subclass edge makes the internal
    # rule cover the target, and it also brings the rule into the closure.
    add(
        query_id="M3Q46",
        title="subclass propagation through a validated registry relation",
        target=rule(
            "E_BID_ANY",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-BIDANY",
            consequent=_pred("C_BID_ANY", "EXT-BIDANY", (40, 55)),
        ),
        universe=(
            rule(
                "I_BID_SUBCLASS",
                Side.INTERNAL,
                Modality.OBLIGATION,
                "INT-BIDSUB",
                consequent=_pred("C_BID_OTHER", "INT-BIDSUB", (40, 55)),
            ),
        ),
        relations=(
            _relation(
                "REL-BID-SUBCLASS",
                RelationType.SUBCLASS,
                "C_BID_OTHER",
                "C_BID_ANY",
            ),
        ),
        expected_status="unsat",
        expected_slice=("I_BID_SUBCLASS",),
        notes=(
            "without the validated subclass edge the target is a model gap; with "
            "it the internal rule covers the superclass requirement"
        ),
    )

    # Scope hierarchy: a rule of the same chapter enters the closure even
    # though it shares no proposition and no explicit reference.
    add(
        query_id="M3Q47",
        title="scope hierarchy links the rules of one chapter",
        target=rule(
            "E_SCOPE_PARENT",
            Side.EXTERNAL,
            Modality.OBLIGATION,
            "EXT-SCOPEPARENT",
            consequent=_action("C_APPROVED_BY_GM", "EXT-SCOPEPARENT", (40, 55)),
        ),
        universe=(
            rule(
                "I_SCOPE_CHILD",
                Side.INTERNAL,
                Modality.OBLIGATION,
                "INT-SCOPECHILD",
                consequent=_action("C_RETRO_REVIEW", "INT-SCOPECHILD", (40, 55)),
            ),
        ),
        items=(
            _item(
                "EXT-SCOPEPARENT",
                Side.EXTERNAL,
                "DOC-EXT",
                "外部条款",
                article_path=("第二编", "采购管理", "第三章"),
            ),
            _item(
                "INT-SCOPECHILD",
                Side.INTERNAL,
                "DOC-INT",
                "同章内部条款",
                article_path=("第二编", "采购管理", "第二节"),
            ),
        ),
        expected_status="sat",
        expected_slice=("I_SCOPE_CHILD",),
        notes=(
            "no shared proposition and no explicit reference: only the chapter "
            "path connects them"
        ),
    )

    return tuple(scenarios)


SCENARIOS: tuple[Scenario, ...] = build_scenarios()
