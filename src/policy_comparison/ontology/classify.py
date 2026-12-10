"""classify_relation: six-class relation judgement (Issue #2 / M1).

Doc/01 fixes the relation taxonomy:

    equivalent | subclass | implies | disjoint | related | unknown

Every verdict carries the grounds that distinguish the two concepts and, where
the two are close but not equal, the counter-examples that show the difference.
Only a *validated* logical edge may enter the background theory B; 'related'
only widens recall and never becomes an axiom (it is therefore always stored
as a candidate).

Two judges are implemented:

* DeterministicJudge -- no key, no network, rule based.
* LLMJudge -- the sanctioned gateway (policy_comparison.ontology.llm).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Optional, Protocol

from ..schemas import (
    Concept,
    EvidenceRef,
    InterpretationStatus,
    RelationType,
)
from .text import (
    char_ngrams,
    containment_ratio,
    jaccard,
    normalise,
    specificity,
)
from .types import Candidate, JudgeBackend, MentionProposal, RelationProposal

#: markers that a condition implies another condition
IMPLIES_MARKERS = ("只有", "除非")

#: The two implication patterns of Chinese regulation prose.  Both mean that
#: the consequent can only hold when the antecedent holds, i.e. the
#: consequent *implies* the antecedent.  A one-way implication is never an
#: equivalence (Doc/01).
IMPLIES_PATTERNS = (
    (
        "only_if",
        re.compile(
            r"只有(?P<a>[^，。；、：]{2,20}?)(?:才|方)(?P<b>[^，。；、：]{2,20})"
        ),
    ),
    (
        "unless",
        re.compile(
            r"除非(?P<a>[^，。；、：]{2,20}?)(?:否则|外)?[^，。；、：]{0,12}?(?P<b>[^，。；、：]{2,20})"
        ),
    ),
)

#: markers that two referents are mutually exclusive.  Only the strong,
#: explicit markers count: a loose marker such as "不同的" would fire on
#: ordinary prose and turn unrelated pairs into exclusions.
DISJOINT_MARKERS = (
    "互斥",
    "不得同时",
    "不可同时",
    "分别指",
    "相互独立",
    "相互排斥",
    "互不",
)

#: markers that one concept is a specialisation of another
SUBSUMPTION_MARKERS = ("包括", "包含", "分为", "下设", "属于", "特指")


def _sha(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def relation_id(lhs: str, rhs: str, rtype: str) -> str:
    """Stable id of a relation (order independent)."""
    a, b = (lhs, rhs) if rtype in {"implies", "subclass"} else sorted((lhs, rhs))
    return "R-" + _sha(a, b, rtype)[:12]


def signature_conflict(lhs: Concept, rhs: Concept) -> Optional[str]:
    """Return a reason when two signatures cannot describe the same thing."""
    ls, rs = lhs.signature, rhs.signature
    if ls is None or rs is None:
        return None
    if len(ls.params) != len(rs.params):
        return (
            "arity differs: "
            + str(len(ls.params))
            + " vs "
            + str(len(rs.params))
            + " parameters"
        )
    for lp, rp in zip(ls.params, rs.params):
        if not lp.type.compatible_with(rp.type):
            return (
                "parameter "
                + lp.name
                + " has incompatible types: "
                + lp.type.kind.value
                + " vs "
                + rp.type.kind.value
            )
    if not ls.returns.compatible_with(rs.returns):
        return (
            "return types differ: "
            + ls.returns.kind.value
            + " vs "
            + rs.returns.kind.value
        )
    if ls.unit != rs.unit:
        return "units differ: " + str(ls.unit) + " vs " + str(rs.unit)
    return None


def scope_conflict(lhs: Concept, rhs: Concept) -> Optional[str]:
    """Return a reason when two scopes are explicitly different."""
    if normalise(lhs.scope or "") == normalise(rhs.scope or ""):
        return None
    return f"scopes are unaligned: {lhs.scope!r} vs {rhs.scope!r}"


@dataclass
class JudgementContext:
    """Everything the judge may look at besides the two concepts."""

    mention: Optional[MentionProposal] = None
    candidate: Optional[Candidate] = None
    extra_context: str = ""


class RelationJudge(Protocol):
    """Protocol of a relation judge."""

    backend: JudgeBackend

    def judge(
        self, lhs: Concept, rhs: Concept, context: JudgementContext
    ) -> RelationProposal:  # pragma: no cover - protocol
        ...


def _definition_quote(concept: Concept) -> Optional[EvidenceRef]:
    """An evidence ref that quotes the definition of a concept."""
    if not concept.definition:
        return None
    return EvidenceRef(
        item_id=concept.evidence[0].item_id if concept.evidence else None,
        context=concept.definition[:200],
        note="definition of " + concept.canonical_name,
    )


def _counter_examples(lhs: Concept, rhs: Concept, reason: str) -> tuple[str, ...]:
    """Derived counter-examples: what differs between the two concepts."""
    out: list[str] = []
    if lhs.definition and rhs.definition and lhs.definition != rhs.definition:
        left = set(char_ngrams(lhs.definition, 2))
        right = set(char_ngrams(rhs.definition, 2))
        only_left = sorted(left - right)
        only_right = sorted(right - left)
        if only_left:
            out.append(
                "definition of "
                + lhs.canonical_name
                + " contains "
                + "".join(only_left[:12])
                + " which is absent from the definition of "
                + rhs.canonical_name
            )
        if only_right:
            out.append(
                "definition of "
                + rhs.canonical_name
                + " contains "
                + "".join(only_right[:12])
                + " which is absent from the definition of "
                + lhs.canonical_name
            )
    if lhs.scope and rhs.scope and lhs.scope != rhs.scope:
        out.append("scope differs: " + lhs.scope + " vs " + rhs.scope)
    if lhs.kind is not rhs.kind:
        out.append(
            "concept kind differs: " + lhs.kind.value + " vs " + rhs.kind.value
        )
    if not out:
        out.append(reason)
    return tuple(out)


def _name_in(group: str, concept: Concept) -> bool:
    """True when the concept name (or one of its aliases) occurs in *group*.

    The captured group of an implication pattern may carry a modifier
    ("资金来源已落实到位" for the concept "资金来源已落实"), so the test is
    a containment test on the normalised forms.
    """
    g = normalise(group)
    n = normalise(concept.canonical_name)
    if not g or not n:
        return False
    if n in g:
        return True
    for alias in concept.aliases:
        a = normalise(alias)
        if a and a in g:
            return True
    return False


def detect_implication(
    lhs: Concept, rhs: Concept, text: str
) -> Optional[tuple[str, str, str]]:
    """Detect a one-way implication between the two concepts.

    Returns ``(implier_id, implied_id, pattern)`` when the text contains a
    conditional that links the two concepts, i.e. when the consequent can only
    hold if the antecedent holds.  A one-way implication is never an
    equivalence (Doc/01) and never merges two concepts.
    """
    if not text:
        return None
    for before, after in ((lhs, rhs), (rhs, lhs)):
        if any(
            f"{before.canonical_name}{marker}{after.canonical_name}" in text
            for marker in ("必然", "意味着")
        ):
            return before.id, after.id, "explicit_entailment"
    for label, pattern in IMPLIES_PATTERNS:
        for match in pattern.finditer(text):
            antecedent = match.group("a")
            consequent = match.group("b")
            a_lhs = _name_in(antecedent, lhs)
            a_rhs = _name_in(antecedent, rhs)
            b_lhs = _name_in(consequent, lhs)
            b_rhs = _name_in(consequent, rhs)
            if b_lhs and a_rhs and not (b_rhs and a_lhs):
                return (lhs.id, rhs.id, label)
            if b_rhs and a_lhs and not (b_lhs and a_rhs):
                return (rhs.id, lhs.id, label)
    return None


def judge_deterministic(
    lhs: Concept, rhs: Concept, context: JudgementContext
) -> RelationProposal:
    """The deterministic six-class judgement."""
    lname, rname = normalise(lhs.canonical_name), normalise(rhs.canonical_name)
    evidence: list[EvidenceRef] = []
    for concept in (lhs, rhs):
        quote = _definition_quote(concept)
        if quote is not None:
            evidence.append(quote)
    evidence.extend(lhs.evidence[:2])
    evidence.extend(rhs.evidence[:2])

    grounds = ""
    counter: tuple[str, ...] = ()
    rtype = RelationType.UNKNOWN
    score = 0.0
    rel_lhs, rel_rhs = lhs.id, rhs.id

    sig_conflict = signature_conflict(lhs, rhs)
    scope_diff = scope_conflict(lhs, rhs)
    kind_same = lhs.kind is rhs.kind

    names_equal = bool(lname) and lname == rname
    defs_equal = (
        bool(lhs.definition)
        and bool(rhs.definition)
        and normalise(lhs.definition) == normalise(rhs.definition)
    )
    containment = containment_ratio(lhs.canonical_name, rhs.canonical_name)
    reverse_containment = containment_ratio(rhs.canonical_name, lhs.canonical_name)
    lexical = jaccard(
        char_ngrams(lhs.canonical_name, 2), char_ngrams(rhs.canonical_name, 2)
    )
    def_lexical = 0.0
    if lhs.definition and rhs.definition:
        def_lexical = jaccard(
            char_ngrams(lhs.definition, 2), char_ngrams(rhs.definition, 2)
        )

    # 1. signature or scope conflict -> never equivalent
    if sig_conflict:
        rtype = RelationType.UNKNOWN
        grounds = "签名冲突，不能判定为等价：" + sig_conflict
        counter = _counter_examples(lhs, rhs, grounds)
        score = 0.9
    elif names_equal and kind_same:
        # 同名必须先排除多义。Doc/01: 同名不同义使用不同 ID。
        # 只有两侧定义兼容，或者两侧都没有定义且该词足够具体，才可能是等价。
        if not lhs.definition and not rhs.definition:
            if specificity(lhs.canonical_name) >= 0.5:
                rtype = RelationType.EQUIVALENT
                grounds = (
                    "名称相同（"
                    + lhs.canonical_name
                    + "），类型一致，且该词足够具体，可判定为同一概念"
                )
                score = 0.9
            else:
                rtype = RelationType.UNKNOWN
                grounds = (
                    "同名且两侧都没有定义，但该词过于宽泛，无法排除多义："
                    + lhs.canonical_name
                )
                counter = _counter_examples(lhs, rhs, grounds)
                score = 0.5
        elif bool(lhs.definition) != bool(rhs.definition):
            rtype = RelationType.UNKNOWN
            grounds = "同名但只有一侧给出了定义，不能排除多义，需要另一条款的定义"
            counter = _counter_examples(lhs, rhs, grounds)
            score = 0.6
        elif defs_equal:
            rtype = RelationType.EQUIVALENT
            grounds = (
                "名称相同（"
                + lhs.canonical_name
                + "），类型一致，定义逐字相同"
            )
            score = 1.0
        else:
            rtype = RelationType.UNKNOWN
            grounds = (
                "同名不同义：两个概念的定义不一致（相似度 "
                + format(def_lexical, ".2f")
                + "），不能合并"
            )
            counter = _counter_examples(lhs, rhs, grounds)
            score = 0.8
    elif defs_equal and kind_same:
        rtype = RelationType.EQUIVALENT
        grounds = "名称不同但定义逐字相同"
        score = 0.9
    elif (
        lhs.definition
        and rhs.definition
        and (
            any(m in rhs.definition and lhs.canonical_name in rhs.definition for m in DISJOINT_MARKERS)
            or any(m in lhs.definition and rhs.canonical_name in lhs.definition for m in DISJOINT_MARKERS)
            or any(
                marker + other.canonical_name in current.definition
                for current, other in ((lhs, rhs), (rhs, lhs))
                for marker in ("不包括", "不包含", "排除")
            )
        )
    ):
        # An explicit exclusion outranks every similarity signal.
        rtype = RelationType.DISJOINT
        grounds = "定义中出现互斥表述"
        counter = _counter_examples(lhs, rhs, grounds)
        score = 0.7
    elif (
        lhs.definition
        and rhs.definition
        and any(m in rhs.definition for m in SUBSUMPTION_MARKERS)
        and lhs.canonical_name in rhs.definition
    ):
        # the definition of the right hand side enumerates the left hand side
        rtype = RelationType.SUBCLASS
        rel_lhs, rel_rhs = lhs.id, rhs.id
        grounds = rhs.canonical_name + " 的定义包含 " + lhs.canonical_name
        score = 0.7
    elif (
        lhs.definition
        and rhs.definition
        and any(m in lhs.definition for m in SUBSUMPTION_MARKERS)
        and rhs.canonical_name in lhs.definition
    ):
        rtype = RelationType.SUBCLASS
        rel_lhs, rel_rhs = rhs.id, lhs.id
        grounds = lhs.canonical_name + " 的定义包含 " + rhs.canonical_name
        score = 0.7
    elif containment >= 0.8 or reverse_containment >= 0.8:
        # one surface contains the other: specialisation or alias
        if normalise(rhs.canonical_name) in normalise(lhs.canonical_name):
            sub, sup = lhs, rhs
        else:
            sub, sup = rhs, lhs
        if sub.definition and sup.definition:
            if normalise(sub.definition) in normalise(sup.definition):
                rtype = RelationType.SUBCLASS
                rel_lhs, rel_rhs = sub.id, sup.id
                grounds = (
                    sub.canonical_name
                    + " 的定义包含于 "
                    + sup.canonical_name
                    + " 的定义"
                )
                score = 0.8
            elif normalise(sub.canonical_name) in normalise(sup.definition):
                rtype = RelationType.SUBCLASS
                rel_lhs, rel_rhs = sub.id, sup.id
                grounds = sup.canonical_name + " 的定义包含 " + sub.canonical_name
                score = 0.8
            else:
                rtype = RelationType.RELATED
                grounds = (
                    "名称互为包含但定义不同，判定为相关而非等价："
                    + sub.canonical_name
                    + " / "
                    + sup.canonical_name
                )
                counter = _counter_examples(lhs, rhs, grounds)
                score = 0.6
        else:
            rtype = RelationType.RELATED
            grounds = "名称互为包含，缺少定义，不能判定为等价"
            score = 0.4
    elif lexical >= 0.45 and def_lexical >= 0.35:
        rtype = RelationType.RELATED
        grounds = (
            "名称与定义相近（"
            + format(lexical, ".2f")
            + " / "
            + format(def_lexical, ".2f")
            + "），但不足以判定等价"
        )
        counter = _counter_examples(lhs, rhs, grounds)
        score = 0.5
    if scope_diff and rtype is RelationType.EQUIVALENT:
        rtype = RelationType.UNKNOWN
        grounds = "名称/定义一致但作用域不同：" + scope_diff
        counter = _counter_examples(lhs, rhs, grounds)
        score = 0.8

    # A one-way implication is never an equivalence.  The conditional is read
    # from the mention context, the extra context and the two definitions.
    if rtype is not RelationType.EQUIVALENT:
        context_text = "\n".join(
            part
            for part in (
                context.mention.context if context and context.mention else "",
                context.extra_context if context else "",
                lhs.definition,
                rhs.definition,
            )
            if part
        )
        implication = detect_implication(lhs, rhs, context_text)
        if implication is not None:
            implier, implied, label = implication
            rel_lhs, rel_rhs = implier, implied
            rtype = RelationType.IMPLIES
            grounds = (
                "单向蕴含（"
                + label
                + "）：只有满足前置条件才成立，蕴含不等于等价"
            )
            counter = _counter_examples(lhs, rhs, grounds)
            score = 0.6

    if not grounds:
        grounds = "未发现明确的定义、层级、排斥或蕴含证据"
    return RelationProposal(
        id=relation_id(rel_lhs, rel_rhs, rtype.value),
        type=rtype,
        lhs=rel_lhs,
        rhs=rel_rhs,
        status=InterpretationStatus.CANDIDATE,
        grounds=grounds,
        evidence=tuple(evidence),
        counter_examples=counter,
        decided_by=JudgeBackend.DETERMINISTIC,
        score=score,
    )


class DeterministicJudge:
    """Rule based judge over names, definitions, scopes and signatures.

    The judge is symmetric in outcome: swapping the two concepts yields the
    same relation type with the arguments swapped, so the verdict does not
    depend on the input order.
    """

    backend = JudgeBackend.DETERMINISTIC

    def judge(
        self, lhs: Concept, rhs: Concept, context: JudgementContext
    ) -> RelationProposal:
        return judge_deterministic(lhs, rhs, context)


class LLMJudge:
    """Judge that asks the sanctioned gateway for a six-class verdict."""

    backend = JudgeBackend.LLM

    def __init__(self, client) -> None:
        self.client = client

    def judge(
        self, lhs: Concept, rhs: Concept, context: JudgementContext
    ) -> RelationProposal:
        payload = self.client.judge_relation(
            lhs=lhs,
            rhs=rhs,
            mention=context.mention,
            extra_context=context.extra_context,
        )
        raw_type = str(payload.get("type", "unknown")).strip().lower()
        try:
            rtype = RelationType(raw_type)
        except ValueError:
            rtype = RelationType.UNKNOWN
        evidence: list[EvidenceRef] = []
        quote = payload.get("evidence_quote")
        if isinstance(quote, str) and quote.strip():
            all_anchors = (*lhs.evidence, *rhs.evidence)
            evidence.extend(
                anchor for anchor in all_anchors
                if anchor.item_id and anchor.span and quote in (anchor.context or "")
            )
            if not evidence:
                evidence.append(EvidenceRef(
                    context=quote[:300], note="unverified relation-model quote",
                ))
        counter = tuple(str(c) for c in payload.get("counter_examples", []) or [])
        grounds = str(payload.get("grounds", ""))
        if not grounds:
            grounds = "网关未给出区分依据"
        return RelationProposal(
            id=relation_id(lhs.id, rhs.id, rtype.value),
            type=rtype,
            lhs=lhs.id,
            rhs=rhs.id,
            status=InterpretationStatus.CANDIDATE,
            grounds=grounds,
            evidence=tuple(evidence),
            counter_examples=counter,
            decided_by=JudgeBackend.LLM,
            score=float(payload.get("score", 0.0) or 0.0),
        )


def classify_relation(
    a: Concept,
    b: Concept,
    context: Optional[JudgementContext] = None,
    judge: Optional[RelationJudge] = None,
) -> RelationProposal:
    """Judge the relation between two concepts (Doc/01 interface)."""
    judge = judge or DeterministicJudge()
    ctx = context or JudgementContext()
    return judge.judge(a, b, ctx)
