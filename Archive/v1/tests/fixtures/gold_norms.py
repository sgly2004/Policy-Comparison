"""Hand-written gold IR fixture (Issue #1 / M0-03).

These norms are authored by hand against the Doc/02 contract. They are *not*
produced by any module under test. The expected outcomes in ``expected.py``
are written independently of the solver implementation, so the fixture can
fail the implementation rather than merely describe it.

Domain: purchase / approval (the first-round business domain). All text is
synthetic; no real regulation content is used.
"""
from __future__ import annotations

from typing import Optional

from policy_comparison.builder import and_, apply, cmp, gt, le, lit, not_, or_, var
from policy_comparison.schemas import (
    Binder,
    Concept,
    ConceptKind,
    EvidenceRef,
    ExceptionSpec,
    ExprTypeKind,
    InterpretationStatus,
    Modality,
    Norm,
    ParamSpec,
    Side,
    Signature,
    SourceSpan,
    Unresolved,
    ValueType,
)

BOOL = ValueType(kind=ExprTypeKind.BOOL)
FEN = ValueType(kind=ExprTypeKind.RATIONAL, unit="fen")
DAY = ValueType(kind=ExprTypeKind.DURATION, unit="day")
ENTITY = ValueType(kind=ExprTypeKind.ENTITY_TYPE)


def ev(item_id: str, start: int, end: int, note: str = "") -> EvidenceRef:
    """Evidence anchored to a codepoint range of the synthetic source text."""
    return EvidenceRef(item_id=item_id, span=SourceSpan(start=start, end=end), note=note or None)


def _concept(
    cid: str,
    name: str,
    kind: ConceptKind,
    params: tuple[tuple[str, ValueType], ...] = (),
    returns: ValueType = BOOL,
    definition: str = "",
    aliases: tuple[str, ...] = (),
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
        aliases=aliases,
        status=InterpretationStatus.VALIDATED,
    )


CONCEPTS: tuple[Concept, ...] = (
    _concept(
        "C_PURCHASE",
        "采购项目",
        ConceptKind.ENTITY_TYPE,
        params=(("p", ENTITY),),
        definition="一笔采购交易",
    ),
    _concept(
        "C_AMOUNT",
        "采购金额",
        ConceptKind.ATTRIBUTE,
        params=(("p", ENTITY),),
        returns=FEN,
        definition="采购项目总金额，单位为分",
        aliases=("金额", "采购价款"),
    ),
    _concept(
        "C_APPROVED_BY_GM",
        "总经理审批",
        ConceptKind.ACTION,
        params=(("p", ENTITY),),
        definition="总经理完成审批",
        aliases=("总经理批准",),
    ),
    _concept(
        "C_APPROVED_BY_FINANCE",
        "财务负责人审批",
        ConceptKind.ACTION,
        params=(("p", ENTITY),),
        definition="财务负责人完成审批",
        aliases=("财务审批",),
    ),
    _concept(
        "C_APPROVED_BY_BOARD",
        "董事会审批",
        ConceptKind.ACTION,
        params=(("p", ENTITY),),
    ),
    _concept("C_WITHIN_BUDGET", "预算内采购", ConceptKind.PREDICATE),
    _concept("C_BUDGET_ALLOCATED", "预算已下达", ConceptKind.PREDICATE),
    _concept("C_FUNDING_SECURED", "资金来源已落实", ConceptKind.PREDICATE),
    _concept("C_CONTRACT_SIGNED", "合同已签订", ConceptKind.PREDICATE),
    _concept("C_BID_OPENED", "已开标", ConceptKind.PREDICATE),
    _concept("C_EVAL_COMMITTEE", "评标委员会已组建", ConceptKind.PREDICATE),
    _concept("C_COMPETITIVE_BIDDING", "采用公开招标", ConceptKind.PREDICATE),
    _concept("C_SINGLE_SOURCE", "采用单一来源采购", ConceptKind.PREDICATE),
    _concept("C_EMERGENCY", "紧急采购情形", ConceptKind.PREDICATE),
    _concept("C_EMERGENCY_APPROVED", "紧急采购已获批准", ConceptKind.PREDICATE),
    _concept(
        "C_TIME_ELAPSED",
        "经过的工期",
        ConceptKind.ATTRIBUTE,
        params=(("p", ENTITY),),
        returns=DAY,
    ),
    _concept("C_ORG_ROLE_EXISTS", "设有财务负责人", ConceptKind.PREDICATE),
    _concept("C_RETRO_REVIEW", "事后监督复核", ConceptKind.ACTION, params=(("p", ENTITY),)),
)


def _binder(name: str, type_: ValueType = ENTITY) -> Binder:
    return Binder(name=name, type=type_)


def _p(name: str, item_id: str, span: tuple[int, int]) -> Expr:
    """The bound purchase project variable."""
    return var(name, ENTITY, [ev(item_id, span[0], span[1])])


def _amt(name: str, item_id: str, span: tuple[int, int]) -> Expr:
    return apply("C_AMOUNT", [_p(name, item_id, span)], FEN, [ev(item_id, span[0], span[1])])


def _act(symbol_id: str, name: str, item_id: str, span: tuple[int, int]) -> Expr:
    return apply(symbol_id, [_p(name, item_id, span)], BOOL, [ev(item_id, span[0], span[1])])


def _pred(symbol_id: str, item_id: str, span: tuple[int, int]) -> Expr:
    return apply(symbol_id, [], BOOL, [ev(item_id, span[0], span[1])])


def _money(value: int, item_id: str, span: tuple[int, int]) -> Expr:
    return lit(value, FEN, [ev(item_id, span[0], span[1])])


def _days(value: int, item_id: str, span: tuple[int, int]) -> Expr:
    return lit(value, DAY, [ev(item_id, span[0], span[1])])


def _scope(item_id: str, span: tuple[int, int]):
    return _act("C_PURCHASE", "p", item_id, span)


# --------------------------------------------------------------------------
# Gold norms: 4 modalities, thresholds, exceptions, AND/OR, only-if,
# cross-rule dependency, permission vs obligation.
# --------------------------------------------------------------------------

GOLD_NORMS: tuple[Norm, ...] = (
    # --- E1 obligation with threshold (T08/T09 style) -------------------
    Norm(
        rule_id="E1",
        item_ids=("EXT-001",),
        side=Side.EXTERNAL,
        modality=Modality.OBLIGATION,
        binders=(_binder("p"),),
        scope=_scope("EXT-001", (0, 20)),
        condition=gt(_amt("p", "EXT-001", (20, 30)), _money(200000000, "EXT-001", (30, 40)), [ev("EXT-001", (20, 40)[0], 40)]),
        consequent=_act("C_APPROVED_BY_GM", "p", "EXT-001", (40, 50)),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("EXT-001", 0, 50, "external: amount over 2,000,000 fen requires GM approval"),),
    ),
    # --- E2 external obligation, conjunction of two consequences --------
    Norm(
        rule_id="E2",
        item_ids=("EXT-002",),
        side=Side.EXTERNAL,
        modality=Modality.OBLIGATION,
        binders=(_binder("p"),),
        scope=_scope("EXT-002", (0, 20)),
        condition=gt(_amt("p", "EXT-002", (20, 30)), _money(200000000, "EXT-002", (30, 40)), [ev("EXT-002", 20, 40)]),
        consequent=and_(
            _act("C_APPROVED_BY_GM", "p", "EXT-002", (40, 50)),
            _act("C_APPROVED_BY_FINANCE", "p", "EXT-002", (50, 60)),
            evidence=[ev("EXT-002", 40, 60)],
        ),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("EXT-002", 0, 60, "external: over threshold requires both GM and finance approval"),),
    ),
    # --- E3 prohibition ------------------------------------------------
    Norm(
        rule_id="E3",
        item_ids=("EXT-003",),
        side=Side.EXTERNAL,
        modality=Modality.PROHIBITION,
        binders=(_binder("p"),),
        scope=_scope("EXT-003", (0, 20)),
        condition=_pred("C_SINGLE_SOURCE", "EXT-003", (20, 40)),
        consequent=not_(_pred("C_COMPETITIVE_BIDDING", "EXT-003", (40, 60)), [ev("EXT-003", 20, 60)]),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("EXT-003", 0, 60, "external: single-source purchases must not use competitive bidding"),),
    ),
    # --- E4 permission -------------------------------------------------
    Norm(
        rule_id="E4",
        item_ids=("EXT-004",),
        side=Side.EXTERNAL,
        modality=Modality.PERMISSION,
        binders=(_binder("p"),),
        scope=_scope("EXT-004", (0, 20)),
        condition=_pred("C_EMERGENCY", "EXT-004", (20, 40)),
        consequent=_pred("C_EMERGENCY_APPROVED", "EXT-004", (40, 60)),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("EXT-004", 0, 60, "external: emergency situation permits emergency approval"),),
    ),
    # --- E5 constitutive ----------------------------------------------
    Norm(
        rule_id="E5",
        item_ids=("EXT-005",),
        side=Side.EXTERNAL,
        modality=Modality.CONSTITUTIVE,
        binders=(_binder("p"),),
        scope=_scope("EXT-005", (0, 20)),
        condition=_pred("C_COMPETITIVE_BIDDING", "EXT-005", (20, 40)),
        consequent=_pred("C_BID_OPENED", "EXT-005", (40, 60)),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("EXT-005", 0, 60, "external: competitive bidding implies a bid opening event"),),
    ),
    # --- E6 only-if (B -> A) -------------------------------------------
    Norm(
        rule_id="E6",
        item_ids=("EXT-006",),
        side=Side.EXTERNAL,
        modality=Modality.OBLIGATION,
        binders=(_binder("p"),),
        scope=_scope("EXT-006", (0, 20)),
        condition=_pred("C_FUNDING_SECURED", "EXT-006", (20, 40)),
        consequent=and_(
            _pred("C_BUDGET_ALLOCATED", "EXT-006", (40, 55)),
            _pred("C_WITHIN_BUDGET", "EXT-006", (55, 70)),
            evidence=[ev("EXT-006", 40, 70)],
        ),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("EXT-006", 0, 70, "external: funding secured requires allocated budget and within-budget status"),),
    ),
    # --- E7 with an exception (T16) -----------------------------------
    Norm(
        rule_id="E7",
        item_ids=("EXT-007",),
        side=Side.EXTERNAL,
        modality=Modality.OBLIGATION,
        binders=(_binder("p"),),
        scope=_scope("EXT-007", (0, 20)),
        condition=gt(_amt("p", "EXT-007", (20, 30)), _money(500000000, "EXT-007", (30, 40)), [ev("EXT-007", 20, 40)]),
        consequent=_act("C_APPROVED_BY_BOARD", "p", "EXT-007", (40, 55)),
        exceptions=(
            ExceptionSpec(
                id="E7-X1",
                condition=_pred("C_EMERGENCY", "EXT-007", (55, 70)),
                authorization=_pred("C_EMERGENCY_APPROVED", "EXT-007", (70, 85)),
                covers_rule_ids=("E7",),
                evidence=(ev("EXT-007", 55, 85, "emergency exception"),),
            ),
        ),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("EXT-007", 0, 85, "external: over 5,000,000 fen requires board approval unless emergency"),),
    ),
    # --- E8 disjunctive consequent (T26: OR must not be split) ---------
    Norm(
        rule_id="E8",
        item_ids=("EXT-008",),
        side=Side.EXTERNAL,
        modality=Modality.OBLIGATION,
        binders=(_binder("p"),),
        scope=_scope("EXT-008", (0, 20)),
        condition=gt(_amt("p", "EXT-008", (20, 30)), _money(100000000, "EXT-008", (30, 40)), [ev("EXT-008", 20, 40)]),
        consequent=or_(
            _act("C_APPROVED_BY_GM", "p", "EXT-008", (40, 50)),
            _act("C_APPROVED_BY_FINANCE", "p", "EXT-008", (50, 60)),
            evidence=[ev("EXT-008", 40, 60)],
        ),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("EXT-008", 0, 60, "external: over threshold requires GM or finance approval"),),
    ),
    # --- E9 time-bound obligation (T28) --------------------------------
    Norm(
        rule_id="E9",
        item_ids=("EXT-009",),
        side=Side.EXTERNAL,
        modality=Modality.OBLIGATION,
        binders=(_binder("p"),),
        scope=_scope("EXT-009", (0, 20)),
        condition=gt(_amt("p", "EXT-009", (20, 30)), _money(100000000, "EXT-009", (30, 40)), [ev("EXT-009", 20, 40)]),
        consequent=le(
            apply("C_TIME_ELAPSED", [_p("p", "EXT-009", (40, 50))], DAY, [ev("EXT-009", 40, 50)]),
            _days(30, "EXT-009", (50, 60)),
            evidence=[ev("EXT-009", 40, 60)],
        ),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("EXT-009", 0, 60, "external: completion within 30 days"),),
    ),
    # --- E10 gap case: requires GM AND finance (E2 shape) --------------
    Norm(
        rule_id="E10",
        item_ids=("EXT-010",),
        side=Side.EXTERNAL,
        modality=Modality.OBLIGATION,
        binders=(_binder("p"),),
        scope=_scope("EXT-010", (0, 20)),
        condition=gt(_amt("p", "EXT-010", (20, 30)), _money(200000000, "EXT-010", (30, 40)), [ev("EXT-010", 20, 40)]),
        consequent=and_(
            _act("C_APPROVED_BY_GM", "p", "EXT-010", (40, 50)),
            _act("C_APPROVED_BY_BOARD", "p", "EXT-010", (50, 60)),
            evidence=[ev("EXT-010", 40, 60)],
        ),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("EXT-010", 0, 60, "external: over threshold requires GM and board approval"),),
    ),
    # --- I1 internal obligation, looser threshold -----------------------
    Norm(
        rule_id="I1",
        item_ids=("INT-001",),
        side=Side.INTERNAL,
        modality=Modality.OBLIGATION,
        binders=(_binder("p"),),
        scope=_scope("INT-001", (0, 20)),
        condition=gt(_amt("p", "INT-001", (20, 30)), _money(100000000, "INT-001", (30, 40)), [ev("INT-001", 20, 40)]),
        consequent=_act("C_APPROVED_BY_FINANCE", "p", "INT-001", (40, 55)),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("INT-001", 0, 55, "internal: over 1,000,000 fen requires finance approval"),),
    ),
    # --- I2 internal obligation matching E1 exactly --------------------
    Norm(
        rule_id="I2",
        item_ids=("INT-002",),
        side=Side.INTERNAL,
        modality=Modality.OBLIGATION,
        binders=(_binder("p"),),
        scope=_scope("INT-002", (0, 20)),
        condition=gt(_amt("p", "INT-002", (20, 30)), _money(200000000, "INT-002", (30, 40)), [ev("INT-002", 20, 40)]),
        consequent=_act("C_APPROVED_BY_GM", "p", "INT-002", (40, 55)),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("INT-002", 0, 55, "internal: over 2,000,000 fen requires GM approval"),),
    ),
    # --- I3 internal prohibition conflicting with an internal permission --
    Norm(
        rule_id="I3",
        item_ids=("INT-003",),
        side=Side.INTERNAL,
        modality=Modality.PROHIBITION,
        binders=(_binder("p"),),
        scope=_scope("INT-003", (0, 20)),
        condition=_pred("C_EMERGENCY", "INT-003", (20, 40)),
        consequent=not_(_pred("C_EMERGENCY_APPROVED", "INT-003", (40, 60)), [ev("INT-003", 20, 60)]),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("INT-003", 0, 60, "internal: emergency procurement may not be approved after the fact"),),
    ),
    # --- I4 internal permission -----------------------------------------
    Norm(
        rule_id="I4",
        item_ids=("INT-004",),
        side=Side.INTERNAL,
        modality=Modality.PERMISSION,
        binders=(_binder("p"),),
        scope=_scope("INT-004", (0, 20)),
        condition=_pred("C_SINGLE_SOURCE", "INT-004", (20, 40)),
        consequent=_pred("C_EMERGENCY_APPROVED", "INT-004", (40, 60)),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("INT-004", 0, 60, "internal: single-source purchase permits emergency approval"),),
    ),
    # --- I5 cross-rule bridge: emergency approval implies GM approval ---
    Norm(
        rule_id="I5",
        item_ids=("INT-005",),
        side=Side.INTERNAL,
        modality=Modality.OBLIGATION,
        binders=(_binder("p"),),
        scope=_scope("INT-005", (0, 20)),
        condition=_pred("C_EMERGENCY_APPROVED", "INT-005", (20, 40)),
        consequent=_act("C_APPROVED_BY_GM", "p", "INT-005", (40, 55)),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("INT-005", 0, 55, "internal: emergency approval also requires GM approval"),),
    ),
    # --- I6 stricter internal threshold (T14) ---------------------------
    Norm(
        rule_id="I6",
        item_ids=("INT-006",),
        side=Side.INTERNAL,
        modality=Modality.OBLIGATION,
        binders=(_binder("p"),),
        scope=_scope("INT-006", (0, 20)),
        condition=gt(_amt("p", "INT-006", (20, 30)), _money(150000000, "INT-006", (30, 40)), [ev("INT-006", 20, 40)]),
        consequent=_act("C_APPROVED_BY_GM", "p", "INT-006", (40, 55)),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("INT-006", 0, 55, "internal: over 1,500,000 fen requires GM approval"),),
    ),
    # --- I7 unresolved semantics kept explicit -------------------------
    Norm(
        rule_id="I7",
        item_ids=("INT-007",),
        side=Side.INTERNAL,
        modality=Modality.OBLIGATION,
        binders=(_binder("p"),),
        scope=_scope("INT-007", (0, 20)),
        condition=_pred("C_WITHIN_BUDGET", "INT-007", (20, 40)),
        consequent=_act("C_RETRO_REVIEW", "p", "INT-007", (40, 55)),
        unresolved=(
            Unresolved(
                id="I7-U1",
                reason="原则上应当复核，但例外边界未在条文中给出",
                span=SourceSpan(start=0, end=55),
            ),
        ),
        interpretation_status=InterpretationStatus.UNRESOLVED,
        evidence=(ev("INT-007", 0, 55, "internal: principle-based review duty with undefined exception boundary"),),
    ),
    # --- I8 carrier evidence for E10 (board approval carrier) ----------
    Norm(
        rule_id="I8",
        item_ids=("INT-008",),
        side=Side.INTERNAL,
        modality=Modality.OBLIGATION,
        binders=(_binder("p"),),
        scope=_scope("INT-008", (0, 20)),
        condition=gt(_amt("p", "INT-008", (20, 30)), _money(200000000, "INT-008", (30, 40)), [ev("INT-008", 20, 40)]),
        consequent=_act("C_APPROVED_BY_BOARD", "p", "INT-008", (40, 55)),
        interpretation_status=InterpretationStatus.VALIDATED,
        evidence=(ev("INT-008", 0, 55, "internal: over 2,000,000 fen requires board approval"),),
    ),
)
