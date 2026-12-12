"""V2 M2: the canonicalisation service.

Two entry points:

* build(bundles) -- the first snapshot K0.  All the local bundles are
  aggregated first, then the candidates are generated, then the clusters
  are judged, then the safe merges are applied and the whole rule base is
  rewritten into the canonical symbol space.  A rule that does not type
  check is admitted as unsupported: it is kept and marked, so that the
  gap stays visible, and the solver does not read it as a usable rule.
* extend_readonly(snapshot, bundles) -- the alignment view of the
  independent second formalisation.  It never changes the snapshot: the
  new symbols keep their own identity and the unresolved ones are
  registered as pending semantics.

The aggregation happens *after* all the bundles exist.  Merging a concept
as soon as it is extracted is explicitly forbidden by the contract, because
a concept that is seen only once looks unique.

The alignment view uses the same machinery as the first snapshot: the
same candidate retrieval, the same definition, signature and scope
comparison and the same judgement.  A symbol of the second formalisation
is therefore bound to a canonical symbol only when the machinery says so;
a same name with a different meaning is never bound automatically.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from ..core.logic import Definition
from ..core.records import (
    CanonicalConcept,
    alignment_basis,
    content_hash,
    KnowledgeSnapshot,
    LocalBundle,
    LocalConcept,
    LocalToCanonical,
    PendingSemantic,
)
from ..core.rewrite import rewrite_rules, rule_symbol_refs, substitute_symbols
from ..core.types import ConceptKind, RelationKind, RuleKind
from ..core.validate import admit_rules, symbol_table
from ..io.clients import SemanticServiceUnavailable
from .candidates import CandidateGenerator
from .definitions import defined_symbol_of, definition_specs_of
from .judge import GROUP_PROMPT_VERSION, JUDGE_PROMPT_VERSION, RelationJudge
from .reconcile import (
    Reconciler,
    UnionFind,
    scope_conflict,
    signature_compatibility,
)
from .relations import DefinitionSpec, RelationVerdict, Z3RelationChecker


@dataclass
class Alignment:
    """The read-only alignment view of a second set of bundles.

    mapping maps the local id of a symbol of the second formalisation to
    the canonical id it is bound to; an unbound symbol maps to None and
    keeps its own identity.  argument_mappings and evidence carry the
    parameter mapping and the provenance of every binding, and pending
    carries the hypotheses that were not decided.
    """

    snapshot_hash: str = ""
    mapping: dict = field(default_factory=dict)
    new_symbols: list = field(default_factory=list)
    pending: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    #: the parameter mapping of every bound symbol
    argument_mappings: dict = field(default_factory=dict)
    #: the evidence of every binding: local id -> the source refs
    evidence: dict = field(default_factory=dict)
    #: the judged pairs of the alignment
    judgements: list = field(default_factory=list)
    #: the candidate statistics of the alignment retrieval
    candidate_stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "snapshot_hash": self.snapshot_hash,
            "mapping": dict(self.mapping),
            "new_symbols": [c.model_dump(mode="json") for c in self.new_symbols],
            "pending": [p.model_dump(mode="json") for p in self.pending],
            "argument_mappings": dict(self.argument_mappings),
            "evidence": {
                key: [
                    r if isinstance(r, dict) else r.model_dump(mode="json")
                    for r in value
                ]
                for key, value in self.evidence.items()
            },
            "judgements": [dict(j) for j in self.judgements],
            "candidate_stats": dict(self.candidate_stats),
            "stats": dict(self.stats),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Alignment":
        """Read an alignment view back from its artefact."""
        return cls(
            snapshot_hash=data.get("snapshot_hash", ""),
            mapping=dict(data.get("mapping", {})),
            new_symbols=[
                LocalConcept.model_validate(item)
                for item in data.get("new_symbols", [])
            ],
            pending=[
                PendingSemantic.model_validate(item)
                for item in data.get("pending", [])
            ],
            argument_mappings={
                str(key): dict(value)
                for key, value in (data.get("argument_mappings") or {}).items()
            },
            evidence={
                str(key): list(value)
                for key, value in (data.get("evidence") or {}).items()
            },
            judgements=[dict(j) for j in data.get("judgements", [])],
            candidate_stats=dict(data.get("candidate_stats", {})),
            stats=dict(data.get("stats", {})),
        )


class Canonicalizer:
    """The M2 entry point."""

    def __init__(
        self,
        *,
        generator: CandidateGenerator,
        judge: RelationJudge,
        reconciler: Reconciler,
        store: Any = None,
        solver_timeout_ms: int = 10000,
    ) -> None:
        self.generator = generator
        self.judge = judge
        self.reconciler = reconciler
        self.store = store
        self.solver_timeout_ms = int(solver_timeout_ms)
        self._alignment_cache: dict = {}

    # -- public ---------------------------------------------------------

    def build(
        self,
        bundles: Sequence[LocalBundle],
        *,
        source_manifest_hash: str = "",
        texts: Optional[dict] = None,
    ) -> KnowledgeSnapshot:
        """Build the first knowledge snapshot K0."""
        started = time.perf_counter()
        texts = texts or {}
        symbols: list = []
        for bundle in bundles:
            for concept in bundle.concepts:
                if concept.role != "A":
                    continue
                symbols.append(concept)
        concepts = {c.local_id: c for c in symbols}
        candidates = self.generator.build(symbols)
        if self.generator.semantic is not None and candidates.blockers:
            raise SemanticServiceUnavailable("; ".join(candidates.blockers))
        clusters = self._clusters(candidates)
        judgements = self.judge.judge(clusters, concepts, texts)
        definitions = self._definition_specs(bundles, role="A")
        background = self._background_formulas(bundles, role="A")
        self._install_checker(concepts, definitions, background)
        reconciliation = self.reconciler.reconcile(
            judgements, concepts, definitions=definitions
        )
        canonical, mapping, argument_maps = self._canonical_symbols(reconciliation, concepts)
        rules_by_side = self._rewrite_rules(bundles, mapping, argument_maps)
        # The admission: a rule that does not type check does not enter
        # the shared knowledge base as a valid rule.  It is kept and
        # marked, so that the gap stays visible, and the solver and the
        # equivalence check do not read it as a usable rule.
        table = symbol_table(canonical)
        usable_by_side: dict = {}
        unsupported: list = []
        for side, rules in rules_by_side.items():
            usable, refused = admit_rules(rules, table)
            usable_by_side[side] = usable
            unsupported.extend(refused)
        definitions_out, facts, relations, index = self._background(
            reconciliation, usable_by_side, mapping, definitions
        )
        pending = self._canonical_pending(reconciliation.pending, mapping)
        blockers = list(candidates.blockers)
        snapshot = KnowledgeSnapshot(
            revision=0,
            parent_hash="",
            source_manifest_hash=source_manifest_hash,
            canonical_symbols=tuple(canonical),
            local_to_canonical=tuple(reconciliation.local_to_canonical),
            definitions=tuple(definitions_out),
            relations=tuple(relations),
            b_facts=tuple(facts),
            i_norms=tuple(usable_by_side.get("internal", [])),
            e_norms=tuple(usable_by_side.get("external", [])),
            unsupported_norms=tuple(rule for rule, _ in unsupported),
            unresolved=tuple(
                sorted(
                    {
                        str(record.get("reason") or record)
                        for record in reconciliation.rejected
                    }
                    | set(blockers)
                    | set(index["unresolved"])
                    | {reason for _, reason in unsupported}
                )
            ),
            pending_semantics=tuple(pending),
            provenance={
                "symbols": len(symbols),
                "candidate_stats": candidates.stats,
                "candidate_blockers": blockers,
                "clusters": len(clusters),
                "judgements": len(judgements),
                "reconciliation": reconciliation.stats,
                "relation_checker": self._checker_name(),
                "definitions": index["definitions"],
                "relations": index["relations"],
                "verdicts": [dict(v) for v in reconciliation.verdicts],
                "unsupported_norms": [rule.rule_id for rule, _ in unsupported],
                "elapsed_s": round(time.perf_counter() - started, 2),
            },
        )
        if self.store is not None:
            self.store.write_artifact("snapshot", "K0.json", snapshot.model_dump(mode="json"))
        return snapshot

    def extend_readonly(
        self,
        snapshot: KnowledgeSnapshot,
        bundles: Sequence[LocalBundle],
        *,
        texts: Optional[dict] = None,
        publish: bool = True,
    ) -> Alignment:
        """The alignment view of a second set of bundles.

        The snapshot is never modified: a new symbol keeps its own
        identity, and an unresolved match stays a pending semantic.  The
        alignment uses the same candidate retrieval and the same
        judgement as the first snapshot, so a same name with a different
        meaning is not bound automatically.
        """
        texts = texts or {}
        role_b = _role_symbols(bundles, "B")
        proxies = [_proxy_of(concept) for concept in snapshot.canonical_symbols]
        grouped = getattr(self.judge, "grouped", False)
        client = getattr(self.judge, "client", None)
        basis = content_hash({
            "snapshot": alignment_basis(snapshot),
            "quote_fallbacks": [(c.local_id, texts.get(c.item_id, "")[:200])
                                for c in role_b + proxies if not c.source_refs],
            "judge": [GROUP_PROMPT_VERSION if grouped else JUDGE_PROMPT_VERSION,
                      getattr(self.judge, "cluster_size", None), getattr(client, "provider", None),
                      getattr(client, "model", None), getattr(client, "endpoint", None)],
            "solver_timeout_ms": self.solver_timeout_ms,
            "independent": [c.model_dump(mode="json") for c in role_b],
            "definitions": [rule.model_dump(mode="json") for b in bundles for rule in b.rules if rule.kind is RuleKind.DEFINITION],
            "encoder": getattr(self.generator.semantic, "identity", "legacy"),
            "top_k": [self.generator.top_k, self.generator.semantic_top_k],
        })
        cached = self._alignment_cache.get(basis)
        if cached is None and self.store is not None:
            cached = self.store.read_artifact("alignment", basis + ".json")
        if cached is not None:
            alignment = Alignment.from_dict(cached)
            alignment.snapshot_hash = snapshot.hash()
            alignment.stats["reused"] = True
            if self.store is not None:
                if publish:
                    self.store.write_artifact("alignment", "alignment.json", alignment.to_dict())
                self.store.event("alignment.reused", basis, {"snapshot_hash": alignment.snapshot_hash})
            return alignment
        pool = list(role_b) + proxies
        by_id = {c.local_id: c for c in pool}
        if self.generator.global_retrieval:
            candidates = self.generator.build(pool, queries=role_b, documents=proxies)
        else:
            candidates = self.generator.build(pool)
        if self.generator.semantic is not None and candidates.blockers:
            raise SemanticServiceUnavailable("; ".join(candidates.blockers))
        canonical_ids = {proxy.local_id for proxy in proxies}
        targets_by_symbol = {
            concept.local_id: [
                entry.target_local_id
                for entry in candidates.candidates.get(concept.local_id, [])
                if entry.kind_compatible and entry.target_local_id in canonical_ids
            ]
            for concept in role_b
        }
        if not self.generator.global_retrieval:
            targets_by_symbol = {key: ids[:self.generator.top_k] for key, ids in targets_by_symbol.items()}
        pairs = [(source, target) for source, targets in targets_by_symbol.items() for target in targets]
        judgements = self.judge.judge([pairs], by_id, texts)
        by_pair: dict = {}
        for judgement in judgements:
            by_pair.setdefault((judgement.a, judgement.b), judgement)
            by_pair.setdefault((judgement.b, judgement.a), judgement)
        alignment = Alignment(snapshot_hash=snapshot.hash())
        mapping: dict = {}
        argument_mappings: dict = {}
        evidence: dict = {}
        new_symbols: list = []
        pending: list = []
        role_b_definitions = self._definition_specs(bundles, role="B")
        for concept in role_b:
            targets = targets_by_symbol[concept.local_id]
            interpretations: list = []
            bound: Optional[tuple] = None
            for target in targets:
                judgement = by_pair.get((concept.local_id, target))
                if judgement is None:
                    continue
                canonical = by_id[target]
                problem = _binding_problem(concept, canonical, judgement)
                interpretation = {
                    "interpretation": "bind",
                    "kind": judgement.relation,
                    "canonical_id": target,
                    "canonical_name": canonical.name,
                    "direction": judgement.direction,
                    "guard": judgement.guard,
                    "argument_mapping": dict(judgement.argument_mapping),
                    "reason": judgement.reason,
                    "evidence_quote": judgement.evidence_quote,
                }
                if problem:
                    interpretation["refused"] = problem
                    interpretations.append(interpretation)
                    continue
                if bound is not None:
                    interpretations.append(interpretation)
                    continue
                verdict = self._alignment_verdict(
                    concept, canonical, snapshot, mapping, role_b_definitions
                )
                if verdict is not None:
                    interpretation["proved"] = verdict.kind
                    interpretation["proved_detail"] = verdict.detail[:300]
                    interpretation["solver"] = verdict.to_dict()
                    if verdict.kind != "equivalent":
                        interpretations.append(interpretation)
                        continue
                bound = (target, judgement)
                interpretations.append(interpretation)
                if not self.generator.global_retrieval:
                    break
            if bound is not None:
                target, judgement = bound
                mapping[concept.local_id] = target
                argument_mappings[concept.local_id] = dict(judgement.argument_mapping)
                evidence[concept.local_id] = [
                    ref.model_dump(mode="json")
                    for ref in tuple(concept.source_refs) + tuple(by_id[target].source_refs)
                ]
            else:
                mapping[concept.local_id] = None
                new_symbols.append(concept)
            unresolved = [
                item for item in interpretations
                if bound is None or item.get("canonical_id") != bound[0]
            ]
            if bound is None or (self.generator.global_retrieval and unresolved):
                pending.append(
                    PendingSemantic(
                        id="pend:align:" + concept.local_id,
                        kind="binding",
                        symbol_ids=(concept.local_id,)
                        + tuple(
                            item.get("canonical_id")
                            for item in unresolved
                            if item.get("canonical_id")
                        ),
                        candidate_interpretations=tuple(unresolved),
                        scope=concept.scope,
                        argument_mapping=_argument_mapping_of(unresolved),
                        evidence=tuple(concept.source_refs),
                        status="pending",
                        note=(
                            "the symbol of the second formalisation could not be bound "
                            "to a canonical symbol" if bound is None
                            else "alternative bindings retained for evidence-driven investigation"
                        ),
                    )
                )
        alignment.mapping = mapping
        alignment.new_symbols = new_symbols
        alignment.pending = pending
        alignment.argument_mappings = argument_mappings
        alignment.evidence = evidence
        alignment.judgements = [j.to_dict() for j in judgements]
        alignment.candidate_stats = candidates.stats
        alignment.stats = {
            "bundles": len(bundles),
            "symbols": len(role_b),
            "bound": sum(1 for v in mapping.values() if v),
            "unbound": sum(1 for v in mapping.values() if not v),
            "pending": len(pending),
            "candidate_blockers": list(candidates.blockers),
            "relation_checker": self._checker_name(),
        }
        self._alignment_cache[basis] = alignment.to_dict()
        if self.store is not None:
            self.store.write_artifact("alignment", basis + ".json", self._alignment_cache[basis])
        if self.store is not None and publish:
            self.store.write_artifact("alignment", "alignment.json", alignment.to_dict())
        return alignment

    # -- internals ------------------------------------------------------

    def _install_checker(self, concepts: dict, definitions: dict, background: list) -> None:
        """Make sure the reconciler really computes the relations.

        The production path builds the Reconciler without a checker, so
        the canonicaliser installs the real one: a relation between two
        defined symbols is a mathematical question and it is decided by
        the solver, never by a missing callback.
        """
        checker = self.reconciler.relation_checker
        if checker is None:
            checker = Z3RelationChecker(
                timeout_ms=self.solver_timeout_ms,
                artifact_dir=self._solver_dir(),
                store=self.store,
            )
            self.reconciler.relation_checker = checker
        bind = getattr(checker, "bind", None)
        if callable(bind):
            bind(symbols=concepts, definitions=definitions, background=background)

    def _solver_dir(self):
        run_dir = getattr(self.store, "run_dir", None)
        if run_dir is None:
            return None
        try:
            return run_dir / "solver"
        except TypeError:
            return None

    def _checker_name(self) -> str:
        checker = self.reconciler.relation_checker
        if checker is None:
            return "none"
        return type(checker).__name__

    def _definition_specs(self, bundles: Sequence[LocalBundle], *, role: str) -> dict:
        """The explicit definitions of the local symbols of one role."""
        return definition_specs_of(bundles, role=role)

    def _background_formulas(self, bundles: Sequence[LocalBundle], *, role: str) -> list:
        """The facts of the run: the independent background of the relations."""
        out: list = []
        for bundle in bundles:
            if role and bundle.role != role:
                continue
            for rule in bundle.rules:
                if rule.kind is not RuleKind.FACT:
                    continue
                out.append(rule.formula)
        return out

    def _clusters(self, candidates) -> list:
        """Group the candidate pairs into the clusters the judge sees."""
        union = UnionFind()
        edges = {
            tuple(sorted((source, entry.target_local_id)))
            for source, entries in candidates.candidates.items()
            for entry in entries
            if entry.kind_compatible and entry.fused() > 0 and source != entry.target_local_id
        }
        for source, target in sorted(edges):
            union.union(source, target)
        clusters: dict = {}
        for pair in sorted(edges):
            clusters.setdefault(union.find(pair[0]), []).append(pair)
        return list(clusters.values())

    def _canonical_symbols(self, reconciliation, concepts: dict) -> tuple:
        canonical: list = []
        mapping: dict = {}
        argument_maps: dict = {}
        for merge in reconciliation.merges:
            representative = concepts[merge.members[0]]
            canonical.append(
                CanonicalConcept(
                    id=merge.canonical_id,
                    name=merge.name,
                    kind=representative.kind,
                    definition=merge.definition,
                    signature=representative.signature,
                    scope=representative.scope,
                    aliases=tuple(representative.aliases),
                    local_ids=tuple(merge.members),
                    source_refs=tuple(merge.source_refs),
                    revision=0,
                )
            )
            for member in merge.members:
                mapping[member] = merge.canonical_id
                member_map = merge.argument_mappings.get(member)
                if member_map:
                    argument_maps[member] = member_map
        for local_id in sorted(concepts):
            mapping.setdefault(local_id, None)
        return canonical, mapping, argument_maps

    def _rewrite_rules(
        self,
        bundles: Sequence[LocalBundle],
        mapping: dict,
        argument_maps: dict,
    ) -> dict:
        """Rewrite every rule into the canonical symbol space."""
        out: dict = {"internal": [], "external": []}
        for bundle in bundles:
            for rule in bundle.rules:
                local_map = {}
                for symbol_id in rule_symbol_refs(rule):
                    local_map[symbol_id] = mapping.get(symbol_id)
                rewritten = rewrite_rules([rule], local_map, argument_maps)[0]
                key = "internal" if rewritten.side.value == "internal" else "external"
                out[key].append(rewritten)
        return out

    def _background(
        self,
        reconciliation,
        rules_by_side: dict,
        mapping: dict,
        definition_specs: dict,
    ) -> tuple:
        """Split the rules into definitions, facts and relations.

        A definition only enters the background theory B when it is
        unconditional and comes from the internal side or from a scope
        that applies to the whole domain.  An external definition is kept
        in the snapshot but never changes the internal constraints.

        Every record carries the canonical id of the symbol it talks
        about; the local id stays in the provenance index.
        """
        definitions: list = []
        facts: list = []
        unresolved: list = []
        definition_index: list = []
        relation_index: list = []
        local_by_rule = {
            spec.rule_id: spec for spec in definition_specs.values() if spec.rule_id
        }
        for side, rules in rules_by_side.items():
            for rule in rules:
                if rule.kind is RuleKind.DEFINITION:
                    symbol = _definition_symbol(rule)
                    if symbol is None:
                        unresolved.append(
                            "the definition "
                            + rule.rule_id
                            + " does not state the symbol it defines"
                        )
                        continue
                    spec = local_by_rule.get(rule.rule_id)
                    local_symbol = spec.local_id if spec else ""
                    direction = rule.definition_direction or "equivalent"
                    status = (
                        "validated"
                        if side == "internal" and not rule.scope_text
                        else "proposed"
                    )
                    definitions.append(
                        Definition(
                            id="def:" + rule.rule_id,
                            symbol_id=symbol,
                            formula=rule.formula,
                            scope=rule.scope_text,
                            source_refs=tuple(rule.source_refs),
                            status=status,
                            direction=direction,
                            binders=tuple(rule.binders),
                            item_id=rule.item_ids[0] if rule.item_ids else "",
                        )
                    )
                    definition_index.append(
                        {
                            "id": "def:" + rule.rule_id,
                            "rule_id": rule.rule_id,
                            "symbol_id": symbol,
                            "local_symbol": local_symbol,
                            "local_ids": [local_symbol] if local_symbol else [],
                            "direction": direction,
                            "scope": rule.scope_text,
                            "side": side,
                            "status": status,
                            "item_id": rule.item_ids[0] if rule.item_ids else "",
                        }
                    )
                elif rule.kind is RuleKind.FACT:
                    if side != "internal":
                        # an external statement is a requirement, not a fact
                        continue
                    facts.append(
                        {
                            "id": "fact:" + rule.rule_id,
                            "expr": rule.formula.model_dump(mode="json"),
                            "source_refs": [r.model_dump(mode="json") for r in rule.source_refs],
                            "scope": rule.scope_text,
                            "status": "validated",
                        }
                    )
        relations: list = []
        for relation in reconciliation.relations:
            lhs = mapping.get(relation.lhs) or relation.lhs
            rhs = mapping.get(relation.rhs) or relation.rhs
            if lhs == rhs:
                # the two local symbols are the same canonical symbol:
                # the relation is trivial and never a fact
                relation_index.append(
                    {
                        "id": relation.id,
                        "kind": relation.kind.value,
                        "lhs": lhs,
                        "rhs": rhs,
                        "status": "trivial",
                        "reason": "both sides are the same canonical symbol",
                    }
                )
                continue
            relations.append(
                relation.model_copy(
                    update={"id": "rel:" + lhs + ":" + rhs, "lhs": lhs, "rhs": rhs}
                )
            )
            relation_index.append(
                {
                    "id": "rel:" + lhs + ":" + rhs,
                    "kind": relation.kind.value,
                    "lhs": lhs,
                    "rhs": rhs,
                    "lhs_local": relation.lhs,
                    "rhs_local": relation.rhs,
                    "status": relation.status,
                    "scope": relation.scope,
                    "argument_mapping": relation.argument_mapping or {},
                    "evidence": len(relation.evidence),
                }
            )
        return (
            definitions,
            facts,
            relations,
            {"definitions": definition_index, "relations": relation_index, "unresolved": unresolved},
        )

    def _canonical_pending(self, pending: Sequence[PendingSemantic], mapping: dict) -> list:
        """Rewrite the pending semantics into the canonical id space."""
        out: list = []
        for item in pending:
            symbol_ids = tuple(mapping.get(sid, sid) for sid in item.symbol_ids)
            interpretations: list = []
            for raw in item.candidate_interpretations:
                data = dict(raw)
                for side in ("lhs", "rhs", "canonical_id"):
                    if side in data and data[side]:
                        data[side + "_local"] = data[side]
                        data[side] = mapping.get(data[side], data[side])
                interpretations.append(data)
            out.append(
                item.model_copy(
                    update={
                        "symbol_ids": symbol_ids,
                        "candidate_interpretations": tuple(interpretations),
                    }
                )
            )
        return out

    def _alignment_verdict(
        self,
        concept: LocalConcept,
        canonical: LocalConcept,
        snapshot: KnowledgeSnapshot,
        mapping: dict,
        role_b_definitions: dict,
    ) -> Optional[RelationVerdict]:
        """Decide a binding mathematically, when it can be decided.

        The definition of the symbol of the second formalisation is
        rewritten into the canonical space and compared with the
        definition of the canonical symbol.  When the definition cannot
        be expressed in the canonical space yet, no verdict is returned:
        the judgement of the model then decides.
        """
        spec = role_b_definitions.get(concept.local_id)
        if spec is None:
            return None
        canonical_definition = None
        for definition in snapshot.definitions:
            if definition.symbol_id == canonical.local_id:
                canonical_definition = definition
                break
        if canonical_definition is None:
            return None
        symbol_map: dict = {}
        for symbol_id in _symbols_of_expr(spec.formula):
            target = mapping.get(symbol_id)
            if not target:
                return None
            symbol_map[symbol_id] = target
        formula = substitute_symbols(spec.formula, symbol_map)
        checker = Z3RelationChecker(
            timeout_ms=self.solver_timeout_ms,
            artifact_dir=self._solver_dir(),
            store=self.store,
        )
        checker.bind(
            symbols={c.id: c for c in snapshot.canonical_symbols},
            definitions=_canonical_definition_specs(snapshot),
            background=[],
        )
        left = DefinitionSpec(
            symbol_id=canonical.local_id,
            formula=formula,
            direction=spec.direction,
            scope=spec.scope,
            binders=spec.binders,
            source_refs=spec.source_refs,
            local_id=concept.local_id,
            item_id=spec.item_id,
            rule_id=spec.rule_id,
        )
        right = DefinitionSpec(
            symbol_id=canonical.local_id,
            formula=canonical_definition.formula,
            direction=canonical_definition.direction,
            scope=canonical_definition.scope,
            binders=tuple(canonical_definition.binders),
            source_refs=tuple(canonical_definition.source_refs),
            local_id=canonical.local_id,
            item_id=canonical_definition.item_id,
            rule_id=canonical_definition.id,
        )
        return checker.check(left, right)


def _canonical_definition_specs(snapshot: KnowledgeSnapshot) -> dict:
    specs: dict = {}
    for definition in snapshot.definitions:
        specs[definition.symbol_id] = DefinitionSpec(
            symbol_id=definition.symbol_id,
            formula=definition.formula,
            direction=definition.direction,
            scope=definition.scope,
            binders=tuple(definition.binders),
            source_refs=tuple(definition.source_refs),
            local_id=definition.symbol_id,
            item_id=definition.item_id,
            rule_id=definition.id,
        )
    return specs


def _binding_problem(
    concept: LocalConcept, canonical: LocalConcept, judgement
) -> str:
    """The reasons why a symbol of the second formalisation is not bound."""
    if judgement.relation != "equivalent":
        return "the judgement is not an equivalence"
    if not judgement.evidence_verified:
        return "the evidence quote of the judgement could not be verified"
    if judgement.guard:
        return "the equivalence is conditional on a guard"
    if judgement.direction not in ("symmetric", "na", ""):
        return "the equivalence is directed"
    status, reason = signature_compatibility(
        concept.signature, canonical.signature, judgement.argument_mapping
    )
    if status != "compatible":
        return reason
    if scope_conflict(concept, canonical):
        return "the scopes of the two symbols differ"
    return ""


def _argument_mapping_of(interpretations: Sequence[dict]):
    from ..core.types import ArgumentMapping

    for item in interpretations:
        mapping = item.get("argument_mapping") or {}
        if mapping:
            return ArgumentMapping(
                lhs_params=tuple(mapping.keys()),
                rhs_params=tuple(mapping.values()),
            )
    return None


def _proxy_of(concept: CanonicalConcept) -> LocalConcept:
    """The canonical symbol seen as a local symbol of the alignment pool."""
    return LocalConcept(
        local_id=concept.id,
        item_id="",
        role="A",
        name=concept.name,
        kind=concept.kind,
        definition=concept.definition,
        signature=concept.signature,
        scope=concept.scope,
        aliases=tuple(concept.aliases),
        source_refs=tuple(concept.source_refs),
    )


def _role_symbols(bundles: Sequence[LocalBundle], role: str) -> list:
    out: list = []
    for bundle in bundles:
        for concept in bundle.concepts:
            out.append(concept)
    if any(concept.role == role for concept in out):
        return [concept for concept in out if concept.role == role]
    return out


def _key(name: str) -> str:
    return "".join((name or "").split()).lower()


def _symbols_of(rule) -> set:
    from ..core.rewrite import collect_symbols

    out: set = set()
    for expr in rule.all_exprs():
        collect_symbols(expr, out)
    return out


def _symbols_of_expr(expr) -> set:
    from ..core.rewrite import collect_symbols

    return collect_symbols(expr, set())


def _definition_symbol(rule) -> Optional[str]:
    """The symbol a definition rule defines.

    The explicit rule.defined_symbol wins; the derivation of the
    defining side is the documented fallback (canonicalize.definitions).
    """
    return defined_symbol_of(rule)
