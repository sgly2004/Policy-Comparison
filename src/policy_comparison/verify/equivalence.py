"""V2 M3: the equivalence of the two independent formalisations.

The second formalisation never sees the rules of the first one.  The two
rule sets are compared in the shared symbol space, and the comparison is
mathematical.

The object of the comparison is the *whole rule set of one clause*: every
rule of the current snapshot that the clause produced and every rule of
the independent formalisation are combined into one joint formula per
side, F_A and F_V, and the two real directions decide the equivalence:

    SAT(B and F_A and not F_V)  -- the first version does not entail the second
    SAT(B and F_V and not F_A)  -- the second version does not entail the first

Two unsatisfiable answers mean that the two versions are logically
equivalent under the shared background B.  A satisfiable answer produces a
distinguishing counterexample: a concrete fact on which the two versions
disagree.

The rules are never paired one by one: a rule that only one side produced
never disappears, and the rules under comparison are never pre-loaded into
the background, so that the comparison cannot justify itself.

The reference is the answer verifier of AWS ARc (arXiv 2511.09008,
section 3.2): two independent formalisations are compared by logic and not
by text.  The background here is the shared knowledge base, never the
conclusion of an earlier run.
"""
from __future__ import annotations
from typing import Optional, Sequence

import z3

from ..core.logic import Rule, norm_projection
from ..core.records import CheckResult, KnowledgeSnapshot, LocalBundle, Witness
from ..core.rewrite import (
    binding_ordinals,
    render_term,
    rewrite_rules,
    rule_symbol_refs,
)
from ..core.types import ExprTypeKind, RuleKind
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
        for symbol_id in rule_symbol_refs(rule):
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
    argument_maps = _argument_permutations(snapshot)
    return mapping, argument_maps


def _argument_permutations(snapshot: KnowledgeSnapshot) -> dict:
    """The argument permutations of the local symbols of the snapshot.

    The judgement names the parameters of the two symbols; the rewrite
    needs the positions.  A permutation that cannot be recovered from the
    canonical signature is not applied: a wrong order would silently
    change the meaning of a rule.
    """
    out: dict = {}
    for record in snapshot.local_to_canonical:
        mapping = record.argument_mapping
        if mapping is None or not mapping.lhs_params:
            continue
        if not record.canonical_id:
            continue
        canonical = snapshot.concept(record.canonical_id)
        if canonical is None or canonical.signature is None:
            continue
        names = [param.name for param in canonical.signature.params]
        permutation: dict = {}
        complete = True
        for index, lhs_name in enumerate(mapping.lhs_params):
            if index >= len(mapping.rhs_params):
                complete = False
                break
            target = mapping.rhs_params[index]
            if target not in names:
                complete = False
                break
            permutation[index] = names.index(target)
        if complete and permutation:
            out[record.local_id] = permutation
    return out


def _symbols_of(rule: Rule) -> set:
    from ..core.rewrite import collect_symbols

    out: set = set()
    for expr in rule.all_exprs():
        collect_symbols(expr, out)
    return out


def _alignment_permutations(
    argument_maps: Optional[dict],
    mapping: dict,
    bundles_b: Sequence[LocalBundle],
    snapshot: KnowledgeSnapshot,
) -> dict:
    """The positional argument permutation of every bound symbol.

    The judgement names the parameters of the two symbols; the rewrite
    needs the positions.  A permutation that cannot be recovered from
    the signature of the symbol is not applied: a wrong order would
    silently change the meaning of a rule.
    """
    if not argument_maps:
        return {}
    concepts: dict = {}
    for bundle in bundles_b:
        for concept in bundle.concepts:
            concepts[concept.local_id] = concept
    out: dict = {}
    for local_id, names in argument_maps.items():
        concept = concepts.get(local_id)
        canonical_id = (mapping or {}).get(local_id)
        if concept is None or not canonical_id or not names:
            continue
        if concept.signature is None:
            continue
        canonical = snapshot.concept(canonical_id)
        if canonical is None or canonical.signature is None:
            continue
        source_params = [param.name for param in concept.signature.params]
        target_params = [param.name for param in canonical.signature.params]
        if not source_params or len(source_params) != len(target_params):
            continue
        permutation: dict = {}
        complete = True
        for left, right in names.items():
            if left in source_params and right in target_params:
                source_name, target_name = left, right
            elif right in source_params and left in target_params:
                source_name, target_name = right, left
            else:
                complete = False
                break
            permutation[source_params.index(source_name)] = target_params.index(target_name)
        if complete and len(permutation) == len(source_params):
            out[local_id] = permutation
    return out


def _unbound(rule: Rule, snapshot: KnowledgeSnapshot) -> bool:
    for symbol_id in _symbols_of(rule):
        if snapshot.concept(symbol_id) is None:
            return True
    return False


def _snapshot_rules_by_item(snapshot: KnowledgeSnapshot) -> dict:
    """The rules of the current snapshot, aggregated by their item.

    The provenance of a rule is the item it was formalised from.  The
    aggregation is what makes the fidelity recheck read the rules of the
    *current* knowledge base and not the rules of the first run.
    """
    out: dict = {}
    for rule in list(snapshot.i_norms) + list(snapshot.e_norms):
        for item_id in rule.item_ids:
            out.setdefault(item_id, []).append(rule)
    return out


def _modality_conflict(rules_a: Sequence[Rule], rules_b: Sequence[Rule]):
    """Two rules with the same content and a different modality.

    The rule that carries the same condition and the same consequence
    on both sides, but a different normative force, is a disagreement
    about the modality.  The solver compares the content of the rule
    sets and cannot see that difference, so it is detected before the
    comparison and reported with its own disposition.
    """
    def signature(rule: Rule) -> tuple:
        try:
            guard, consequent = norm_projection(rule)
        except ValueError:
            return ("", "")
        return (render_term(guard), render_term(consequent))

    by_content_a: dict = {}
    for rule in rules_a:
        by_content_a.setdefault(signature(rule), rule)
    for rule in rules_b:
        other = by_content_a.get(signature(rule))
        if other is None:
            continue
        if other.modality is rule.modality:
            continue
        return (
            other,
            rule,
            "the two rules state the same condition and the same consequence",
        )
    return None


def _binder_mismatch(rules_a: Sequence[Rule], rules_b: Sequence[Rule]) -> str:
    """Whether the two sides bind the same binder to different concepts.

    Two sides that talk about different objects cannot be compared; the
    reason is the missing binding and not a missing rule.
    """
    concepts_a: dict = {}
    for rule in rules_a:
        for binder in rule.binders:
            concepts_a.setdefault(binder.name, set()).add(binder.concept_id)
    concepts_b: dict = {}
    for rule in rules_b:
        for binder in rule.binders:
            concepts_b.setdefault(binder.name, set()).add(binder.concept_id)
    for name in sorted(set(concepts_a) & set(concepts_b)):
        left = {c for c in concepts_a[name] if c}
        right = {c for c in concepts_b[name] if c}
        if left and right and left != right:
            return (
                "the two versions bind the variable "
                + name
                + " to different concepts ("
                + ", ".join(sorted(left))
                + " against "
                + ", ".join(sorted(right))
                + "), so they do not talk about the same object"
            )
    return ""


def _binding_identities(rules: Sequence[Rule]) -> dict:
    """The objects the rules of one side are bound to.

    The identity of a binding is the concept it ranges over together
    with the position of the binder among the binders of that concept.
    The name of the variable is not part of it: an alpha renaming does
    not change the meaning of a rule.
    """
    out: dict = {}
    for rule in rules:
        ordinals = binding_ordinals(rule)
        for binder in rule.binders:
            concept = binder.concept_id or ""
            if not concept:
                continue
            out.setdefault(concept, set()).add(ordinals.get(binder.name, 0))
    return out


def _binding_admission(
    encoder, rules_a: Sequence[Rule], rules_b: Sequence[Rule], snapshot: KnowledgeSnapshot
) -> str:
    """Whether the two sides of the comparison bind the same objects.

    The comparison is decided in the single case model: an object is the
    concept its binder ranges over together with the position of the
    binder among the binders of that concept.  Two sides that bind
    different objects are not two versions of one clause, and a verdict
    computed over them would be a verdict about two different
    situations.  Such a comparison is not comparable, and it says so
    instead of reporting a difference that it did not really measure.

    The objects are the ones the encoder resolves, so that a side which
    binds its objects by the position heuristic and a side which binds
    them by the concept are recognised as two different objects: an
    alpha renaming that changes one side only is caught here instead of
    being decided by the solver.

    A binder whose concept the shared library does not contain is
    refused for the same reason: the two sides cannot be linked to the
    same object, because one of them is not in the shared space at all.
    """
    left = encoder.bound_objects(rules_a)
    right = encoder.bound_objects(rules_b)
    only_left = sorted(left - right)
    only_right = sorted(right - left)
    if only_left or only_right:
        return (
            "the two versions bind different objects ("
            + ", ".join(only_left[:4])
            + " against "
            + ", ".join(only_right[:4])
            + "), so they do not talk about the same objects"
        )
    for label, rules in (("the current", rules_a), ("the independent", rules_b)):
        for rule in rules:
            for binder in rule.binders:
                if not binder.concept_id:
                    continue
                if binder.type.kind is not ExprTypeKind.ENTITY_TYPE:
                    continue
                if snapshot.concept(binder.concept_id) is None:
                    return (
                        "the "
                        + label
                        + " version binds the variable "
                        + binder.name
                        + " to the concept "
                        + binder.concept_id
                        + ", which the shared concept library does not contain, "
                        + "so the two versions cannot be compared on the same object"
                    )
    return ""


def _binding_identity_mismatch(rules_a: Sequence[Rule], rules_b: Sequence[Rule]) -> str:
    """Whether the two sides bind the same concept to different objects.

    Two sides that talk about different objects cannot be compared; the
    reason is the missing binding and not a missing rule.  The check
    compares the concept and the position of the binder, never the name
    of the variable.
    """
    left = _binding_identities(rules_a)
    right = _binding_identities(rules_b)
    for concept in sorted(set(left) & set(right)):
        if left[concept] != right[concept]:
            return (
                "the two versions bind the concept "
                + concept
                + " to different objects ("
                + ", ".join(str(value) for value in sorted(left[concept]))
                + " against "
                + ", ".join(str(value) for value in sorted(right[concept]))
                + "), so they do not talk about the same object"
            )
    return ""


def _revised_bundle(bundle: LocalBundle, revised: dict) -> LocalBundle:
    """The independent version of a clause, with the revisions applied.

    A revision of an independent rule is carried by the working
    knowledge state.  The artefact of the run keeps the original
    formalisation; the comparison reads the revised rule.
    """
    if not revised:
        return bundle
    rules = tuple(revised.get(rule.rule_id, rule) for rule in bundle.rules)
    return bundle.model_copy(update={"rules": rules})


def _revised_bundles(bundles_b: Sequence[LocalBundle], revised: dict) -> dict:
    """The independent versions of the clauses, by item.

    A clause whose independent formalisation was revised but whose
    bundle is missing keeps its revised rules: an item that only one
    side produced never disappears.
    """
    by_item = {bundle.item_id: bundle for bundle in bundles_b}
    if not revised:
        return by_item
    by_item = {
        item_id: _revised_bundle(bundle, revised) for item_id, bundle in by_item.items()
    }
    items: set = set()
    for rule in revised.values():
        items |= set(rule.item_ids)
    for item_id in sorted(items):
        if item_id in by_item:
            continue
        rules = tuple(
            rule for rule in revised.values() if item_id in rule.item_ids
        )
        if not rules:
            continue
        by_item[item_id] = LocalBundle(
            item_id=item_id,
            side=rules[0].side,
            role="B",
            status="complete",
            rules=rules,
        )
    return by_item


def check_equivalence(
    snapshot: KnowledgeSnapshot,
    bundles_a: Sequence[LocalBundle] = (),
    bundles_b: Sequence[LocalBundle] = (),
    *,
    mapping: dict,
    argument_maps: Optional[dict] = None,
    solver: Z3Solver,
    artifact_dir=None,
    items: Optional[Sequence[str]] = None,
    only_items: Optional[Sequence[str]] = None,
) -> list:
    """Compare the two independent formalisations of every item.

    The A side of the comparison is read from the *current* snapshot: the
    rules are aggregated by the item provenance of the rules, so that a
    rule that the optimiser revised really enters the fidelity recheck.
    The V side stays the original independent version and is realigned
    through the current mapping; the A rules are never copied into it.
    A revision of an independent rule that the working knowledge state
    carries replaces the rule it revises, so that a corrected reading of
    the second version really enters the comparison.

    The items of the comparison are the frozen union of the items of the
    snapshot, of the two formalisations and of the explicit list, so that
    an item that only one side produced never disappears.
    """
    results: list = []
    by_item_a = {bundle.item_id: bundle for bundle in bundles_a}
    by_item_b = _revised_bundles(
        bundles_b,
        {rule.rule_id: rule for rule in snapshot.independent_norms},
    )
    snapshot_rules = _snapshot_rules_by_item(snapshot)
    a_mapping, a_argument_maps = _mapping_of(snapshot)
    b_argument_maps = _alignment_permutations(
        argument_maps, mapping, bundles_b, snapshot
    )
    item_ids = set(snapshot_rules)
    item_ids |= set(by_item_a)
    item_ids |= set(by_item_b)
    if items:
        item_ids |= set(items)
    if only_items is not None:
        item_ids &= set(only_items)
    for item_id in sorted(item_ids):
        results.append(
            _compare_item(
                item_id,
                snapshot,
                snapshot_rules.get(item_id, []),
                by_item_a.get(item_id),
                by_item_b.get(item_id),
                a_mapping,
                a_argument_maps,
                mapping,
                b_argument_maps,
                solver,
            )
        )
    return results


def _compare_item(
    item_id: str,
    snapshot: KnowledgeSnapshot,
    snapshot_rules: list,
    bundle_a,
    bundle_b,
    a_mapping: dict,
    a_argument_maps: dict,
    mapping: dict,
    b_argument_maps: dict,
    solver: Z3Solver,
) -> CheckResult:
    """Compare the whole rule set of one item in the two directions."""
    query_id = "eq:" + item_id
    base = {
        "query_id": query_id,
        "type": "equivalence",
        "snapshot_hash": snapshot.hash(),
        "target_item_ids": (item_id,),
        "phase": "fidelity",
        "solver_version": solver.version,
    }
    limitations: list = []

    # The main side: the rules of the current snapshot, aggregated by the
    # item provenance of the rules.
    rules_a = list(snapshot_rules)
    if not rules_a and bundle_a is not None:
        # The snapshot carries no rule for this item: the formalisation of
        # role A is used, rewritten into the canonical space.  The
        # fallback is recorded, never silent.
        rules_a = _canonical_rules(bundle_a, a_mapping, a_argument_maps)
        limitations.append(
            "the snapshot carries no rule for this item, so the rules of the role A "
            "formalisation were used instead"
        )
    # The independent side: the original independent version, realigned
    # through the current mapping.
    rules_b = (
        _canonical_rules(bundle_b, mapping, b_argument_maps)
        if bundle_b is not None
        else []
    )

    if bundle_b is None:
        return CheckResult(
            **base,
            status="unsupported",
            disposition="missing_independent_version",
            note="the independent formalisation of this item is missing",
            limitations=tuple(limitations),
        )
    if bundle_b.status == "failed":
        return CheckResult(
            **base,
            status="unsupported",
            disposition="independent_failed",
            note=(
                "the independent formalisation of this item failed: "
                + (bundle_b.error or "the reason was not recorded")
            ),
            limitations=tuple(limitations),
        )
    if bundle_a is not None and bundle_a.status == "failed":
        return CheckResult(
            **base,
            status="unsupported",
            disposition="main_failed",
            note=(
                "the main formalisation of this item failed: "
                + (bundle_a.error or "the reason was not recorded")
            ),
            limitations=tuple(limitations),
        )
    partial_sides = [
        label
        for label, bundle in (("the main", bundle_a), ("the independent", bundle_b))
        if bundle is not None and bundle.status == "partial"
    ]
    if not rules_a and not rules_b:
        # A clause that is not normative and a clause whose formalisation
        # failed completely are two different things.
        return CheckResult(
            **base,
            status="unsupported",
            disposition="non_normative",
            note="neither version produced a rule for this clause",
            limitations=tuple(limitations),
        )

    unbound_b = [rule for rule in rules_b if _unbound(rule, snapshot)]
    if unbound_b:
        return CheckResult(
            **base,
            status="unsupported",
            disposition="not_aligned",
            all_input_rule_ids=tuple(rule.rule_id for rule in unbound_b),
            note=(
                "the independent formalisation uses a symbol that the shared "
                "concept library does not contain"
            ),
            limitations=tuple(limitations),
        )
    mismatch = _binding_identity_mismatch(rules_a, rules_b)
    if mismatch:
        return CheckResult(
            **base,
            status="unsupported",
            disposition="not_comparable",
            all_input_rule_ids=tuple(rule.rule_id for rule in rules_a + rules_b),
            note=mismatch,
            limitations=tuple(limitations),
        )

    # The two sides may agree on the content of a rule and disagree on
    # its normative force.  That is a disagreement about the modality,
    # not a difference of the content, and it is reported as such: the
    # solver compares the content, and it cannot see the modality.
    modality_conflict = _modality_conflict(rules_a, rules_b)
    if modality_conflict is not None:
        left, right, detail = modality_conflict
        return CheckResult(
            **base,
            status="unknown",
            disposition="modality_disagreement",
            all_input_rule_ids=tuple(sorted({left.rule_id, right.rule_id})),
            target_rule_id=left.rule_id,
            note=(
                "the two formalisations disagree on the modality: "
                + left.modality.value
                + " against "
                + right.modality.value
                + " ("
                + detail
                + ")"
            ),
            limitations=tuple(limitations),
        )

    encoder = Encoder(snapshot, rules=list(rules_a) + list(rules_b), name=query_id)
    set_a = encoder.rule_set_constraints(rules_a)
    set_b = encoder.rule_set_constraints(rules_b)
    limitations.extend(encoder.limitations)
    omitted = list(set_a.omitted) + list(set_b.omitted)
    if omitted:
        return CheckResult(
            **base,
            status="unsupported",
            disposition="unsupported",
            all_input_rule_ids=tuple(rule_id for rule_id, _ in omitted),
            note=(
                "the fragment of the following rules is not supported: "
                + "; ".join(rule_id + ": " + why for rule_id, why in omitted[:5])
            ),
            limitations=tuple(limitations),
        )
    open_objects = encoder.undetermined_objects(list(rules_a) + list(rules_b))
    if open_objects:
        # The referent of an object is an open question: the two
        # versions cannot be compared over an object that nobody can
        # tell apart.  The comparison stays open instead of being
        # decided over a situation the text does not determine.
        return CheckResult(
            **base,
            status="unsupported",
            disposition="not_comparable",
            all_input_rule_ids=tuple(rule.rule_id for rule in rules_a + rules_b),
            note=(
                "the referent of the object bound by "
                + ", ".join(name for _, name in open_objects[:5])
                + " cannot be determined from the text, so the two versions "
                + "cannot be compared"
            ),
            limitations=tuple(limitations),
        )
    admission = _binding_admission(encoder, rules_a, rules_b, snapshot)
    if admission:
        return CheckResult(
            **base,
            status="unsupported",
            disposition="not_comparable",
            all_input_rule_ids=tuple(rule.rule_id for rule in rules_a + rules_b),
            note=admission,
            limitations=tuple(limitations),
        )

    # The background of the comparison: the shared knowledge without the
    # elements of the item under comparison, so that the comparison cannot
    # justify itself with the rules it compares.
    background, omitted_background = encoder.background_constraints(
        exclude_items=(item_id,)
    )
    unsupported_background = [
        entry for entry in omitted_background if entry[2] == "unsupported"
    ]
    if unsupported_background:
        limitations.append(
            str(len(unsupported_background))
            + " background elements could not be encoded and are therefore not part "
            + "of the background of this comparison: "
            + ", ".join(entry[0] for entry in unsupported_background[:10])
        )

    session = solver.session(background, name="equivalence:" + item_id)
    terms = _rule_terms(list(rules_a) + list(rules_b), encoder)
    calls = 0
    timing = 0.0

    background_status = session.check(query_id + ":background", terms=terms)
    calls += 1
    timing += background_status.timing_ms
    if background_status.status != STATUS_SAT:
        return CheckResult(
            **base,
            status=background_status.status,
            disposition="inconsistent_background",
            all_input_rule_ids=_all_inputs(rules_a, rules_b, background),
            replay_status=(
                "replayed" if background_status.replayed else "failed"
            ),
            solver_calls=calls,
            timing_ms=timing,
            smt2_path=background_status.smt2_path,
            unsat_core=tuple(background_status.core),
            note=(
                "the shared background theory is not satisfiable, so no conclusion "
                "can be drawn about the two versions"
            ),
            limitations=tuple(limitations),
        )

    main_status = session.check(
        query_id + ":main", extra=list(set_a.constraints), terms=terms
    )
    independent_status = session.check(
        query_id + ":independent", extra=list(set_b.constraints), terms=terms
    )
    calls += 2
    timing += main_status.timing_ms + independent_status.timing_ms
    if main_status.status != STATUS_SAT:
        return CheckResult(
            **base,
            status=main_status.status,
            disposition="inconsistent_main",
            all_input_rule_ids=_all_inputs(rules_a, rules_b, background),
            replay_status="replayed" if main_status.replayed else "failed",
            solver_calls=calls,
            timing_ms=timing,
            smt2_path=main_status.smt2_path,
            unsat_core=tuple(main_status.core),
            note=(
                "the rule set of the current snapshot is not satisfiable under the "
                "shared background, so it cannot be compared"
            ),
            limitations=tuple(limitations),
        )
    if independent_status.status != STATUS_SAT:
        return CheckResult(
            **base,
            status=independent_status.status,
            disposition="inconsistent_independent",
            all_input_rule_ids=_all_inputs(rules_a, rules_b, background),
            replay_status=(
                "replayed" if independent_status.replayed else "failed"
            ),
            solver_calls=calls,
            timing_ms=timing,
            smt2_path=independent_status.smt2_path,
            unsat_core=tuple(independent_status.core),
            note=(
                "the rule set of the independent formalisation is not satisfiable "
                "under the shared background, so it cannot be compared"
            ),
            limitations=tuple(limitations),
        )

    # The two real directions.
    forward = session.check(
        query_id + ":main-not-independent",
        extra=list(set_a.constraints),
        goal=z3.Not(set_b.conjunction()),
        terms=terms,
    )
    backward = session.check(
        query_id + ":independent-not-main",
        extra=list(set_b.constraints),
        goal=z3.Not(set_a.conjunction()),
        terms=terms,
    )
    calls += 2
    timing += forward.timing_ms + backward.timing_ms

    # A permission is compared by its own semantics: the other side must
    # not forbid what this side permits.
    permission_note, permission_calls, permission_timing, permission_outcome = (
        _permission_checks(session, query_id, set_a, set_b, terms)
    )
    calls += permission_calls
    timing += permission_timing
    if permission_note:
        limitations.append(permission_note)

    formula_hash = encoder.formula_hash(
        [term for _, term in background]
        + [term for _, term in set_a.constraints]
        + [term for _, term in set_b.constraints]
    )
    inputs = _all_inputs(rules_a, rules_b, background)
    target_rule_id = ""
    if rules_a:
        target_rule_id = rules_a[0].rule_id
    elif rules_b:
        target_rule_id = rules_b[0].rule_id

    if forward.status == STATUS_SAT or backward.status == STATUS_SAT:
        distinguishing = forward if forward.status == STATUS_SAT else backward
        note = (
            "the two versions of this clause are distinguishable under the shared "
            "background: a model satisfies one rule set and not the other"
        )
        if permission_note:
            note = note + "; " + permission_note
        return CheckResult(
            **base,
            status="sat",
            disposition="not_equivalent",
            all_input_rule_ids=inputs,
            formula_hash=formula_hash,
            witness=_witness(distinguishing),
            replay_status="replayed" if distinguishing.replayed else "failed",
            target_rule_id=target_rule_id,
            solver_calls=calls,
            timing_ms=timing,
            smt2_path=distinguishing.smt2_path,
            note=note,
            limitations=tuple(limitations),
        )
    if forward.status == STATUS_UNSAT and backward.status == STATUS_UNSAT:
        if permission_outcome is not None:
            # a permission that the other side forbids is a difference of
            # its own kind: the two versions are not equivalent
            return CheckResult(
                **base,
                status=permission_outcome.status,
                disposition="not_equivalent" if permission_outcome.status == STATUS_UNSAT else "unknown",
                all_input_rule_ids=inputs,
                formula_hash=formula_hash,
                unsat_core=tuple(permission_outcome.core),
                replay_status=(
                    "replayed" if permission_outcome.replayed else "failed"
                ),
                target_rule_id=target_rule_id,
                solver_calls=calls,
                timing_ms=timing,
                smt2_path=permission_outcome.smt2_path,
                note=permission_note,
                limitations=tuple(limitations),
            )
        note = (
            "the two versions of this clause are logically equivalent under the "
            "shared background"
        )
        if partial_sides:
            # A partial formalisation only compiled part of the clause.
            # The conclusion is limited to the compiled part and the
            # whole clause is never reported as equivalent.
            note = (
                "the compiled parts of the two versions are logically equivalent "
                "under the shared background, but "
                + " and ".join(partial_sides)
                + " formalisation is partial, so the conclusion does not cover "
                + "the whole clause"
            )
        return CheckResult(
            **base,
            status="unsat",
            disposition="equivalent_partial" if partial_sides else "equivalent",
            unsat_core=tuple(dict.fromkeys((*forward.core, *backward.core))),
            all_input_rule_ids=inputs,
            formula_hash=formula_hash,
            replay_status=(
                "replayed"
                if forward.replayed and backward.replayed
                else "failed"
            ),
            target_rule_id=target_rule_id,
            solver_calls=calls,
            timing_ms=timing,
            smt2_path=forward.smt2_path,
            note=note,
            limitations=tuple(limitations),
        )
    undecided = backward if forward.status == STATUS_UNSAT else forward
    return CheckResult(
        **base,
        status=undecided.status,
        disposition="unknown",
        all_input_rule_ids=inputs,
        formula_hash=formula_hash,
        target_rule_id=target_rule_id,
        solver_calls=calls,
        timing_ms=timing,
        smt2_path=undecided.smt2_path,
        note=(
            "the solver could not decide the equivalence of the two versions: "
            + (forward.reason or backward.reason)
        ),
        limitations=tuple(limitations),
    )


def _permission_checks(session, query_id: str, set_a, set_b, terms: dict) -> tuple:
    """Compare the permissions of the two sides by their own semantics.

    A permission constrains nothing, so it is never encoded as an
    obligation.  What has to be checked is whether the other side still
    allows what this side permits: a model of the other side in which the
    permitted behaviour holds.
    """
    calls = 0
    timing = 0.0
    note = ""
    outcome = None
    for label, own, other in (
        ("main", set_a, set_b),
        ("independent", set_b, set_a),
    ):
        for rule_id, guard, consequent in own.permissions:
            check = session.check(
                query_id + ":permission:" + label + ":" + rule_id,
                extra=list(other.constraints),
                goal=z3.And(guard, consequent),
                terms=terms,
            )
            calls += 1
            timing += check.timing_ms
            if check.status == STATUS_UNSAT:
                note = (
                    "the "
                    + label
                    + " version permits what the other version forbids: the "
                    + "permission "
                    + rule_id
                    + " has no model under the rules of the other side"
                )
                outcome = check
            elif check.status != STATUS_SAT and (outcome is None or outcome.status != STATUS_UNSAT):
                note = (
                    "the permission "
                    + rule_id
                    + " could not be checked against the rules of the other side: "
                    + check.reason
                )
                outcome = check
    return note, calls, timing, outcome


def _rule_terms(rules: Sequence[Rule], encoder: Encoder) -> dict:
    """The terms of the rules, for the witness of a satisfiable query."""
    terms: dict = {}
    for rule in rules:
        if rule.kind is not RuleKind.NORM:
            continue
        try:
            guard, consequent = norm_projection(rule)
        except ValueError:
            continue
        try:
            terms[rule.rule_id + ":activation"] = encoder.rule_expr(rule, guard)
            terms[rule.rule_id + ":consequent"] = encoder.rule_expr(rule, consequent)
        except UnsupportedFragment:
            continue
    return terms


def _all_inputs(rules_a, rules_b, background) -> tuple:
    """Every rule and every background element that took part."""
    out = [rule.rule_id for rule in rules_a]
    out += [rule.rule_id for rule in rules_b]
    out += [label for label, _ in background]
    return tuple(out)


def _witness(outcome) -> dict:
    """The mathematical witness of a satisfiable query.

    The witness is the model of the solver and nothing else: the business
    reading of a counterexample is never part of it.
    """
    return Witness(
        assignments=dict(outcome.witness),
        described_facts=tuple(
            label + "=" + str(value) for label, value in sorted(outcome.terms.items())
        ),
    ).model_dump(mode="json")
