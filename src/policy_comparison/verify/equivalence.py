"""V2 M3: the equivalence of the two independent formalisations.

The second formalisation never sees the rules of the first one.  The two
rule sets are compared in the shared symbol space, and the comparison is
mathematical: two satisfiability queries decide, in both directions,
whether one of the two rule sets entails the other.

    SAT(B and A and not B_rule)  -- the first version does not entail the second
    SAT(B and B_rule and not A)  -- the second version does not entail the first

Two unsatisfiable answers mean that the two versions are logically
equivalent under the shared background B.  A satisfiable answer produces a
distinguishing counterexample: a concrete fact on which the two versions
disagree.

The reference is the answer verifier of AWS ARc (arXiv 2511.09008,
section 3.2): two independent formalisations are compared by logic and not
by text.  The background here is the shared knowledge base, never the
conclusion of an earlier run.
"""
from __future__ import annotations

from typing import Optional, Sequence

from ..core.logic import Rule
from ..core.records import CheckResult, KnowledgeSnapshot, LocalBundle
from ..core.types import Modality, RuleKind
from ..core.rewrite import rewrite_rules
from .encode import Encoder, UnsupportedFragment
from .solver import STATUS_SAT, STATUS_UNSAT, STATUS_UNSUPPORTED, Z3Solver


def _canonical_rules(
    bundle: LocalBundle,
    mapping: dict,
    argument_maps: Optional[dict] = None,
) -> list:
    """Rewrite the rules of a bundle into the canonical symbol space.

    A symbol that the alignment could not bind keeps its own identity; the
    rule that uses it is therefore not comparable and is reported as such.
    """
    out = []
    for rule in bundle.rules:
        local_map = {}
        for symbol_id in _symbols_of(rule):
            local_map[symbol_id] = mapping.get(symbol_id)
        rewritten = rewrite_rules([rule], local_map, argument_maps)[0]
        out.append(rewritten)
    return out


def _mapping_of(snapshot: KnowledgeSnapshot) -> tuple:
    """The canonical mapping of the snapshot, with the argument maps.

    The mapping of the main rule base is the one of the snapshot: every
    local symbol of role A is bound to the canonical symbol of K0, and a
    symbol that was not merged keeps its own identity.
    """
    mapping: dict = {}
    argument_maps: dict = {}
    for record in snapshot.local_to_canonical:
        mapping[record.local_id] = record.canonical_id
        if record.argument_mapping is not None and record.argument_mapping.lhs_params:
            argument_maps[record.local_id] = dict(
                zip(
                    record.argument_mapping.lhs_params,
                    record.argument_mapping.rhs_params,
                )
            )
    return mapping, argument_maps


def _symbols_of(rule: Rule) -> set:
    from ..core.rewrite import collect_symbols

    out: set = set()
    for expr in rule.all_exprs():
        collect_symbols(expr, out)
    return out


def _unbound(rule: Rule, snapshot: KnowledgeSnapshot) -> bool:
    for symbol_id in _symbols_of(rule):
        if snapshot.concept(symbol_id) is None:
            return True
    return False


def _consequent_symbol(rule: Rule) -> str:
    """The symbol of the consequent of a rule, when it has one."""
    if rule.consequent is None:
        return ""
    if rule.consequent.op == "apply":
        return rule.consequent.symbol_id
    if rule.consequent.op == "not" and rule.consequent.args:
        inner = rule.consequent.args[0]
        if inner.op == "apply":
            return inner.symbol_id
    return ""


def _activation_symbol(rule: Rule) -> str:
    if rule.activation is None:
        return ""
    if rule.activation.op == "apply":
        return rule.activation.symbol_id
    return ""


def check_equivalence(
    snapshot: KnowledgeSnapshot,
    bundles_a: Sequence[LocalBundle],
    bundles_b: Sequence[LocalBundle],
    *,
    mapping: dict,
    solver: Z3Solver,
    artifact_dir=None,
) -> list:
    """Compare the two independent formalisations of every item."""
    results: list = []
    by_item_a = {bundle.item_id: bundle for bundle in bundles_a}
    by_item_b = {bundle.item_id: bundle for bundle in bundles_b}
    shared = _background_constraints(snapshot)
    session = solver.session(shared, name="equivalence")
    a_mapping, a_argument_maps = _mapping_of(snapshot)
    for item_id in sorted(set(by_item_a) & set(by_item_b)):
        bundle_a = by_item_a[item_id]
        bundle_b = by_item_b[item_id]
        # Both versions are compared in the canonical symbol space: the
        # rules of role A are rewritten with the mapping of the snapshot,
        # the rules of role B with the alignment view.
        rules_a = _canonical_rules(bundle_a, a_mapping, a_argument_maps)
        rules_a = [r for r in rules_a if r.kind is RuleKind.NORM]
        rules_b = _canonical_rules(bundle_b, mapping)
        rules_b = [r for r in rules_b if r.kind is RuleKind.NORM]
        if not rules_a and not rules_b:
            results.append(
                CheckResult(
                    query_id="eq:" + item_id,
                    type="equivalence",
                    snapshot_hash=snapshot.hash(),
                    status="unsupported",
                    disposition="not_comparable",
                    note="neither version produced a normative rule",
                    phase="fidelity",
                )
            )
            continue
        results.extend(
            _compare_item(item_id, rules_a, rules_b, snapshot, session, solver)
        )
    return results


def _compare_item(item_id: str, rules_a, rules_b, snapshot, session, solver) -> list:
    out: list = []
    # A rule of role A whose symbol was never normalised is not
    # comparable either: it stays a diagnostic, never a silent pass.
    unbound_a = [r for r in rules_a if _unbound(r, snapshot)]
    rules_a = [r for r in rules_a if not _unbound(r, snapshot)]
    used: set = set()
    for rule_a in rules_a:
        symbol = _consequent_symbol(rule_a)
        candidates = [
            rule_b
            for rule_b in rules_b
            if rule_b.rule_id not in used
            and _consequent_symbol(rule_b) == symbol
        ]
        if candidates:
            rule_b = candidates[0]
        else:
            # The two versions do not use the same consequent symbol.
            # They are still the same obligation of the same clause, so
            # they are paired by their order; the difference of the
            # symbols is then decided by the solver, and an unbound
            # symbol is reported as a missing binding.
            leftovers = [r for r in rules_b if r.rule_id not in used]
            if not leftovers:
                out.append(
                    CheckResult(
                        query_id="eq:" + item_id + ":" + rule_a.rule_id,
                        type="equivalence",
                        snapshot_hash=snapshot.hash(),
                        status="unsupported",
                        disposition="missing_expression",
                        all_input_rule_ids=(rule_a.rule_id,),
                        target_rule_id=rule_a.rule_id,
                        target_item_ids=(item_id,),
                        phase="fidelity",
                        note="the independent formalisation has no rule for this obligation",
                    )
                )
                continue
            rule_b = leftovers[0]
        used.add(rule_b.rule_id)
        if _unbound(rule_b, snapshot):
            # the two versions are there, but they do not share the
            # concept library: the comparison is not possible, and the
            # reason is the missing binding, not a missing rule
            out.append(
                CheckResult(
                    query_id="eq:" + item_id + ":" + rule_a.rule_id,
                    type="equivalence",
                    snapshot_hash=snapshot.hash(),
                    status="unsupported",
                    disposition="not_aligned",
                    all_input_rule_ids=(rule_a.rule_id, rule_b.rule_id),
                    target_rule_id=rule_a.rule_id,
                    target_item_ids=(item_id,),
                    phase="fidelity",
                    note="the independent formalisation uses a symbol that the shared concept library does not contain",
                )
            )
            continue
        if rule_a.modality is not rule_b.modality:
            out.append(
                CheckResult(
                    query_id="eq:" + item_id + ":" + rule_a.rule_id,
                    type="equivalence",
                    snapshot_hash=snapshot.hash(),
                    status="unknown",
                    disposition="modality_disagreement",
                    all_input_rule_ids=(rule_a.rule_id, rule_b.rule_id),
                    target_rule_id=rule_a.rule_id,
                    target_item_ids=(item_id,),
                    phase="fidelity",
                    note=(
                        "the two formalisations disagree on the modality: "
                        + rule_a.modality.value
                        + " against "
                        + rule_b.modality.value
                    ),
                )
            )
            continue
        out.append(_compare_rules(item_id, rule_a, rule_b, snapshot, session, solver))
    for rule_b in rules_b:
        if rule_b.rule_id in used or not _unbound(rule_b, snapshot):
            continue
        out.append(
            CheckResult(
                query_id="eq:" + item_id + ":" + rule_b.rule_id,
                type="equivalence",
                snapshot_hash=snapshot.hash(),
                status="unsupported",
                disposition="not_aligned",
                all_input_rule_ids=(rule_b.rule_id,),
                target_rule_id=rule_b.rule_id,
                target_item_ids=(item_id,),
                phase="fidelity",
                note="the independent formalisation uses a symbol that the shared concept library does not contain",
            )
        )
    for rule_a in unbound_a:
        out.append(
            CheckResult(
                query_id="eq:" + item_id + ":" + rule_a.rule_id,
                type="equivalence",
                snapshot_hash=snapshot.hash(),
                status="unsupported",
                disposition="not_aligned",
                all_input_rule_ids=(rule_a.rule_id,),
                target_rule_id=rule_a.rule_id,
                target_item_ids=(item_id,),
                phase="fidelity",
                note="the main formalisation uses a symbol that the shared concept library does not contain",
            )
        )
    return out


def _compare_rules(item_id, rule_a, rule_b, snapshot, session, solver) -> CheckResult:
    """The two directions of the equivalence check of one pair of rules."""
    query_id = "eq:" + item_id + ":" + rule_a.rule_id + ":" + rule_b.rule_id
    try:
        encoder = Encoder(
            snapshot,
            rules=[rule_a, rule_b],
            name=query_id,
        )
        encoder.build()
        terms = {
            "A:activation": encoder.encode(rule_a.activation),
            "A:consequent": encoder.encode(rule_a.consequent),
            "B:activation": encoder.encode(rule_b.activation),
            "B:consequent": encoder.encode(rule_b.consequent),
        }
        formula_a = encoder.encode(rule_a.formula)
        formula_b = encoder.encode(rule_b.formula)
    except UnsupportedFragment as exc:
        return CheckResult(
            query_id=query_id,
            type="equivalence",
            snapshot_hash=snapshot.hash(),
            status="unsupported",
            disposition="unsupported",
            all_input_rule_ids=(rule_a.rule_id, rule_b.rule_id),
            target_rule_id=rule_a.rule_id,
            target_item_ids=(item_id,),
            phase="fidelity",
            note=exc.reason + " " + exc.detail,
        )
    forward = session.check(
        query_id + ":A-not-B",
        extra=[("rule:" + rule_a.rule_id, formula_a)],
        goal=z3_not(formula_b),
        terms=terms,
    )
    backward = session.check(
        query_id + ":B-not-A",
        extra=[("rule:" + rule_b.rule_id, formula_b)],
        goal=z3_not(formula_a),
        terms=terms,
    )
    if forward.status == STATUS_SAT or backward.status == STATUS_SAT:
        distinguishing = forward if forward.status == STATUS_SAT else backward
        return CheckResult(
            query_id=query_id,
            type="equivalence",
            snapshot_hash=snapshot.hash(),
            status="sat",
            disposition="not_equivalent",
            all_input_rule_ids=(rule_a.rule_id, rule_b.rule_id),
            formula_hash=encoder.query.formula_hash,
            witness=_witness(distinguishing),
            replay_status="replayed" if distinguishing.replayed else "failed",
            target_rule_id=rule_a.rule_id,
            target_item_ids=(item_id,),
            solver_version=solver.version,
            solver_calls=2,
            timing_ms=forward.timing_ms + backward.timing_ms,
            phase="fidelity",
            note="the two formalisations are distinguishable under the shared background",
        )
    if forward.status == STATUS_UNSAT and backward.status == STATUS_UNSAT:
        return CheckResult(
            query_id=query_id,
            type="equivalence",
            snapshot_hash=snapshot.hash(),
            status="unsat",
            disposition="equivalent",
            all_input_rule_ids=(rule_a.rule_id, rule_b.rule_id),
            formula_hash=encoder.query.formula_hash,
            replay_status="replayed" if forward.replayed and backward.replayed else "failed",
            target_rule_id=rule_a.rule_id,
            target_item_ids=(item_id,),
            solver_version=solver.version,
            solver_calls=2,
            timing_ms=forward.timing_ms + backward.timing_ms,
            phase="fidelity",
            note="the two formalisations are logically equivalent under the shared background",
        )
    return CheckResult(
        query_id=query_id,
        type="equivalence",
        snapshot_hash=snapshot.hash(),
        status=forward.status if forward.status != STATUS_UNSUPPORTED else backward.status,
        disposition="unknown",
        all_input_rule_ids=(rule_a.rule_id, rule_b.rule_id),
        formula_hash=encoder.query.formula_hash,
        target_rule_id=rule_a.rule_id,
        target_item_ids=(item_id,),
        solver_version=solver.version,
        solver_calls=2,
        timing_ms=forward.timing_ms + backward.timing_ms,
        phase="fidelity",
        note="the solver could not decide the equivalence: "
        + (forward.reason or backward.reason),
    )


def _witness(outcome) -> dict:
    from ..core.records import Witness

    return Witness(
        assignments=dict(outcome.witness),
        described_facts=tuple(
            label + "=" + str(value) for label, value in sorted(outcome.terms.items())
        ),
    ).model_dump(mode="json")


def z3_not(term):
    import z3

    return z3.Not(term)


def _background_constraints(snapshot: KnowledgeSnapshot) -> list:
    """The constraints of the shared background theory B.

    One encoder carries the whole background.  The entity case
    variables of two facts are then the same variable and the symbols of
    two facts are the same function, so that a contradiction between two
    facts is really a contradiction and not a statement about two
    different objects.
    """
    out: list = []
    encoder = Encoder(snapshot, rules=(), background=(), name="background")
    for fact in snapshot.b_facts:
        try:
            out.append(("fact:" + fact.id, encoder.encode(fact.expr)))
        except UnsupportedFragment:
            continue
    for relation in snapshot.validated_relations():
        try:
            out.append(
                ("relation:" + relation.id, encoder._relation_constraint(relation))
            )
        except UnsupportedFragment:
            continue
    return out
