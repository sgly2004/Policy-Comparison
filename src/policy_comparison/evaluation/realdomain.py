"""Freeze the local procurement benchmark and audit its review provenance.

The second-round corpus stores lower/internal clauses as query_id (qid) and
upper/external clauses as doc_id (did). Neither field names a document here.
Historical labels describe examined pairs, not exhaustive links or target-level
compliance. They are kept out of target selection and blind review packets.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from ..hashing import canonical_json, content_hash, hash_file
from ..ingestion import AtomsGlmAdapter
from ..schemas import Item, Side

HISTORICAL_FILE = "judge150-truth-v2.jsonl"
OLD_OUTPUT_FILE = "review-conflicts.jsonl"
SAMPLE_VERSION = "m5-procurement-freeze-v3"
SEED = 20261210
PROCUREMENT_TITLE_TERMS = ("采购", "招标", "供应商", "评标")
REQUIREMENT_FIELDS = (
    "mandatory_obligations",
    "prohibited_actions",
    "conditional_requirements",
    "timeline_requirements",
)


@dataclass(frozen=True)
class HistoricalCase:
    case_id: int | str
    internal_id: str
    external_id: str
    review_type: str
    review_difference: str


def _jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
            except ValueError as exc:
                raise ValueError(f"{path.name}:{line_no}: invalid JSONL row") from exc
            records.append(row)
    return records


def _checked_pair(
    row: dict, internal_key: str, external_key: str, items: dict[str, Item]
) -> tuple[str, str]:
    internal_id, external_id = row[internal_key], row[external_key]
    internal, external = items.get(internal_id), items.get(external_id)
    if internal is None or external is None:
        raise ValueError(f"comparison pair has a missing source: {internal_id}, {external_id}")
    if internal.side != Side.INTERNAL or external.side != Side.EXTERNAL:
        raise ValueError(f"comparison pair has unexpected direction: {internal_id}, {external_id}")
    return internal_id, external_id


def _historical_cases(path: Path, items: dict[str, Item]) -> tuple[HistoricalCase, ...]:
    cases = []
    seen_ids = set()
    seen_pairs = set()
    for row in _jsonl(path):
        pair = _checked_pair(row, "qid", "did", items)
        if row["cid"] in seen_ids or pair in seen_pairs:
            raise ValueError(f"duplicate case ID or pair in {path.name}: {row['cid']}")
        seen_ids.add(row["cid"])
        seen_pairs.add(pair)
        difference = str(row["truth_diff"])
        if difference not in {"0", "1"} or not str(row["truth_type"]).strip():
            raise ValueError(f"invalid historical label in {path.name}: {row['cid']}")
        cases.append(HistoricalCase(row["cid"], *pair, row["truth_type"], difference))
    return tuple(sorted(cases, key=lambda c: (c.internal_id, c.external_id)))


def _sample_targets(
    candidates: list[Item], sample_size: int, seed: int
) -> tuple[list[Item], set[str], set[str]]:
    """Assign entire documents to folds and draw targets without looking at labels."""
    by_doc = defaultdict(list)
    for item in candidates:
        by_doc[item.doc_id].append(item)
    docs = sorted(by_doc, key=lambda doc_id: content_hash((seed, "doc", doc_id)))
    # Reserve whole documents for development when that leaves a full test
    # sample and at least two test sources. No evaluation labels enter this
    # assignment or the subsequent seeded draw.
    dev_docs: set[str] = set()
    available = len(candidates)
    for doc_id in docs:
        if available - len(by_doc[doc_id]) >= sample_size and len(docs) - len(dev_docs) > 2:
            dev_docs.add(doc_id)
            available -= len(by_doc[doc_id])
    test_docs = set(docs) - dev_docs
    test_pool = [item for doc_id in test_docs for item in by_doc[doc_id]]
    test_pool.sort(key=lambda item: content_hash((seed, "query", item.id)))
    return test_pool[:sample_size], test_docs, dev_docs


def _target_frame(
    root: Path, documents: list[dict], items: dict[str, Item]
) -> tuple[list[Item], set[str], dict]:
    domain_docs = [
        doc for doc in documents
        if doc.get("included", True)
        and any(term in Path(doc["relative_path"]).name for term in PROCUREMENT_TITLE_TERMS)
    ]
    eligible = []
    atom_count = 0
    requirements_hashes = {}
    for doc in domain_docs:
        if doc["side"] not in {"upper", "external"}:
            continue
        atoms_path = root / "atoms-glm" / doc["id"] / "atoms.json"
        requirements_hashes[doc["id"]] = hash_file(str(atoms_path))
        extracted = json.loads(atoms_path.read_text(encoding="utf-8"))
        for row in extracted["rows"]:
            atom_count += 1
            requirements = (row.get("regulation") or {}).get("requirements") or {}
            if any(requirements.get(field) for field in REQUIREMENT_FIELDS):
                eligible.append(items[row["id"]])
    return eligible, {doc["id"] for doc in domain_docs}, {
        "documents_by_side": dict(Counter(doc["side"] for doc in domain_docs)),
        "external_atoms_in_domain_documents": atom_count,
        "eligible_external_atoms": len(eligible),
        "selection_terms": list(PROCUREMENT_TITLE_TERMS),
        "selection_fields": list(REQUIREMENT_FIELDS),
        "requirements_input_hashes": requirements_hashes,
    }


def _item_record(item: Item) -> dict:
    return {
        "item_id": item.id,
        "doc_id": item.doc_id,
        "doc_version": item.doc_version,
        "article_path": item.article_path,
        "source_span": item.source_span.model_dump(mode="json"),
        "content_hash": item.content_hash,
    }


def _anchor(item: Item) -> tuple:
    span = item.source_span
    return item.doc_id, item.doc_version, span.basis, span.start, span.end


def _item_manifest_hash(items: list[Item]) -> str:
    digest = hashlib.sha256()
    for item in items:
        digest.update(canonical_json(item).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def freeze_domain(root: Path, *, sample_size: int = 30, seed: int = SEED) -> tuple[dict, list[dict]]:
    """Read the authorized source and produce private provenance and blind requests."""
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    manifest_path = root / "manifest.json"
    documents = json.loads(manifest_path.read_text(encoding="utf-8"))["documents"]
    imported = AtomsGlmAdapter(root).import_items()
    items = {item.id: item for item in imported.items}
    if len(items) != len(imported.items):
        raise ValueError("duplicate Item IDs across document imports")
    backlinks = {
        item.id: item.verify_backlink(imported.document_texts.get(item.doc_id, ""))
        for item in imported.items
    }
    old_path = root / OLD_OUTPUT_FILE
    historical_path = root / HISTORICAL_FILE
    old_rows = _jsonl(old_path)
    old_pairs = {_checked_pair(r, "query_id", "doc_id", items) for r in old_rows}
    cases = _historical_cases(historical_path, items)
    old_internal_ids = {internal for internal, _ in old_pairs}
    old_external_ids = {external for _, external in old_pairs}
    historical_internal_ids = {c.internal_id for c in cases}
    historical_external_ids = {c.external_id for c in cases}
    paired = [c for c in cases if (c.internal_id, c.external_id) in old_pairs]
    case_only = [c for c in cases if c.internal_id not in old_internal_ids]

    frame, focused_doc_ids, frame_stats = _target_frame(root, documents, items)
    # Multiple extracted atoms often share one source passage. Freeze one
    # passage once and exclude old or historical anchors even under other IDs.
    excluded_anchors = {_anchor(items[item_id]) for item_id in old_external_ids | historical_external_ids}
    frame_by_anchor = defaultdict(list)
    for item in sorted(frame, key=lambda item: item.id):
        if _anchor(item) not in excluded_anchors:
            frame_by_anchor[_anchor(item)].append(item)
    independent_frame = [aliases[0] for aliases in frame_by_anchor.values()]
    selected, test_docs, dev_docs = _sample_targets(independent_frame, sample_size, seed)
    target_entries = [
        {
            **_item_record(item),
            "source_item_ids": [alias.id for alias in frame_by_anchor[_anchor(item)]],
        }
        for item in selected
    ]
    check_ids = historical_internal_ids | historical_external_ids | {
        alias_id for target in target_entries for alias_id in target["source_item_ids"]
    }
    frame_stats.update({
        "eligible_previously_reported_external_atoms": sum(
            item.id in old_external_ids for item in frame
        ),
        "eligible_historical_pair_external_atoms": sum(
            item.id in historical_external_ids for item in frame
        ),
        "independent_frame_count": len(independent_frame),
        "independent_frame_atom_count": sum(len(aliases) for aliases in frame_by_anchor.values()),
        "independent_frame_hash": content_hash(
            sorted(
                (_anchor(item), [(alias.id, alias.content_hash) for alias in frame_by_anchor[_anchor(item)]])
                for item in independent_frame
            )
        ),
        "test_document_ids": sorted(test_docs),
        "development_document_ids": sorted(dev_docs),
        "sampled_targets": len(selected),
        "requested_targets": sample_size,
        "target_backlinks_passed": sum(backlinks[item.id][0] for item in selected),
        "distinct_sampled_source_anchors": len({_anchor(item) for item in selected}),
        "independent_labels_available": 0,
    })
    historical_records = [
        {
            "case_id": c.case_id,
            "internal": _item_record(items[c.internal_id]),
            "external": _item_record(items[c.external_id]),
            "historical_review_type": c.review_type,
            "historical_review_difference": c.review_difference,
            "exact_pair_in_old_output": (c.internal_id, c.external_id) in old_pairs,
        }
        for c in cases
    ]
    evidence = {
        "sample_version": SAMPLE_VERSION,
        "seed": seed,
        "input_hashes": {
            file.name: hash_file(str(file)) for file in (manifest_path, historical_path, old_path)
        },
        "corpus": {
            **imported.to_dict(),
            "documents_declared": len(documents),
            "documents_excluded_in_manifest": sum(not d.get("included", True) for d in documents),
            "items_by_side": dict(Counter(item.side.value for item in imported.items)),
            "item_manifest_sha256": _item_manifest_hash(imported.items),
            "item_backlinks_passed": sum(ok for ok, _ in backlinks.values()),
            "cohort_backlinks_passed": sum(backlinks[item_id][0] for item_id in check_ids),
            "cohort_unique_items": len(check_ids),
            "scope_and_effectivity_certified_complete": False,
            "validated_organization_facts_supplied": False,
        },
        "historical": {
            "rows": len(cases),
            "distinct_internal_qids": len(historical_internal_ids),
            "distinct_external_dids": len(historical_external_ids),
            "old_output_rows": len(old_rows),
            "old_output_distinct_pairs": len(old_pairs),
            "exact_pair_overlap": len(paired),
            "old_pairs_without_historical_review": len(old_pairs) - len(paired),
            "historical_types": dict(Counter(c.review_type for c in cases)),
            "matched_pair_historical_types": dict(Counter(c.review_type for c in paired)),
            "focused_procurement_external_rows": sum(
                items[c.external_id].doc_id in focused_doc_ids for c in cases
            ),
            "focused_procurement_either_endpoint_rows": sum(
                items[c.external_id].doc_id in focused_doc_ids or items[c.internal_id].doc_id in focused_doc_ids
                for c in cases
            ),
            "historical_human_review_provenance_verified": False,
            "inference_scope": (
                "复核历史输出只能评估误报，不能作为召回率金标准。"
                "当前留样与旧系统精确配对交集仅可报告历史标签分布。"
            ),
            "overall_recall": None,
            "historical_internal_only_absent_from_old_query_ids": sorted(
                historical_internal_ids - old_internal_ids
            ),
            "historical_pairs_with_internal_id_absent_from_old": len(case_only),
            "cases": historical_records,
        },
        "independent": {**frame_stats, "targets": target_entries},
        "failed_backlinks": [
            {"item_id": item_id, "reason": reason}
            for item_id, (ok, reason) in backlinks.items()
            if not ok
        ],
        "import_issues": [issue.model_dump(mode="json") for issue in imported.issues],
    }
    evidence["freeze_sha256"] = content_hash(evidence)
    review_packet = [
        {
            "freeze_sha256": evidence["freeze_sha256"],
            "target": target,
            "target_text": item.text,
            "expected_disposition": None,
            "reviewer": None,
            "scope_evidence": [],
            "supporting_evidence": [],
            "review_status": "pending",
        }
        for item, target in zip(selected, target_entries, strict=True)
    ]
    return evidence, review_packet


def evaluate_frozen_ir(
    root: Path, evidence: dict, bundle: dict, *, artifact_dir: Path, timeout_ms: int = 5000
) -> dict:
    """Audit precompiled Norms and check them using both full and sliced M4 queries.

    The bundle is bound to this exact freeze. Partial inputs retain every
    selected target in the denominator and produce only local diagnostics.
    """
    from ..hashing import snapshot_hash
    from ..indexing import DependencyIndex, get_slice
    from ..schemas import InterpretationStatus, Norm, RegistrySnapshot
    from ..solver import SolverQuery, compare_with_run
    from ..solver.z3_backend import Z3Backend
    from ..validation import check_rule_set, validate_norm, validate_snapshot

    if bundle.get("freeze_sha256") != evidence["freeze_sha256"]:
        raise ValueError("typed IR bundle does not match the frozen source and cohort")
    imported = AtomsGlmAdapter(root).import_items()
    if _item_manifest_hash(imported.items) != evidence["corpus"]["item_manifest_sha256"]:
        raise ValueError("source changed after the experiment freeze")
    items = {item.id: item for item in imported.items}
    snapshot = RegistrySnapshot.model_validate(bundle["registry"])
    if not validate_snapshot(snapshot).ok:
        raise ValueError("typed IR bundle registry failed structural validation")
    if snapshot.snapshot_hash and snapshot.snapshot_hash != snapshot_hash(snapshot):
        raise ValueError("typed IR bundle registry hash does not match its contents")

    def valid_anchor(ref) -> bool:
        item = items.get(ref.item_id)
        span = ref.span
        if item is None or span is None or span.basis != "codepoint":
            return False
        # The compiler emits evidence offsets relative to the originating Item.
        return 0 <= span.start < span.end <= len(item.text)

    def expression_refs(expr):
        yield from expr.evidence
        for child in getattr(expr, "args", ()):
            yield from expression_refs(child)

    accepted = []
    rejected = {}
    seen_rules = set()
    known_ids = set(items)
    for raw in bundle["norms"]:
        norm = Norm.model_validate(raw)
        if norm.rule_id in seen_rules:
            raise ValueError(f"duplicate rule ID in typed IR bundle: {norm.rule_id}")
        seen_rules.add(norm.rule_id)
        checked = validate_norm(norm, snapshot, known_ids)
        errors = sorted(code.value for code in checked.codes)
        if norm.interpretation_status != InterpretationStatus.VALIDATED:
            errors.append("norm_not_validated")
        if any(item_id not in items or items[item_id].side != norm.side for item_id in norm.item_ids):
            errors.append("source_side_mismatch")
        if not any(ref.item_id in norm.item_ids and valid_anchor(ref) for ref in norm.evidence):
            errors.append("norm_without_source_span")
        node_refs = [ref for expr in norm.all_exprs() for ref in expression_refs(expr)]
        if any(ref.span is not None and not valid_anchor(ref) for ref in node_refs):
            errors.append("invalid_node_source_span")
        if errors:
            rejected[norm.rule_id] = errors
        else:
            accepted.append(norm)
    cross_rule_report = check_rule_set(accepted, snapshot, known_ids)
    if not cross_rule_report.ok:
        raise ValueError("typed IR bundle failed cross-rule validation")

    # Evidence from the frozen external targets cannot count as corporate facts.
    validated_facts = tuple(fact for fact in snapshot.facts if
        fact.status == InterpretationStatus.VALIDATED
        and any(valid_anchor(ref) for ref in fact.evidence)
        and all(
            ref.item_id in items
            and items[ref.item_id].side == Side.INTERNAL
            and valid_anchor(ref)
            for ref in (*fact.evidence, *expression_refs(fact.expr))
        )
    )
    internal = tuple(rule for rule in accepted if rule.side == Side.INTERNAL)
    external_by_item = defaultdict(list)
    for rule in accepted:
        if rule.side == Side.EXTERNAL:
            for item_id in rule.item_ids:
                external_by_item[item_id].append(rule)
    index = DependencyIndex.build(snapshot, internal, validated_facts)
    backend = Z3Backend(timeout_ms=timeout_ms, artifact_dir=artifact_dir)
    comparison_total = 0
    comparison_equal = 0
    target_results = {}
    for source in evidence["independent"]["targets"]:
        item_id = source["item_id"]
        target_results[item_id] = {"disposition": "unknown", "atomic_targets": []}
        targets = {
            target.rule_id: target
            for alias_id in source["source_item_ids"]
            for target in external_by_item[alias_id]
        }
        for target in targets.values():
            selection = get_slice(target, index)
            slice_ids = set(selection.rule_ids)
            outputs = {}
            for variant, rules in (
                ("full_available_ir", internal),
                ("slice", tuple(rule for rule in internal if rule.rule_id in slice_ids)),
            ):
                query = SolverQuery(
                    query_id=content_hash((item_id, target.rule_id, variant)),
                    target=target,
                    rules=rules,
                    facts=validated_facts,
                    snapshot=snapshot,
                    timeout_ms=timeout_ms,
                )
                result, run = compare_with_run(query, backend)
                outputs[variant] = {
                    "result": result.model_dump(mode="json"),
                    "checks": {name: check.status for name, check in run.checks.items()},
                }
            equal = outputs["full_available_ir"]["checks"] == outputs["slice"]["checks"]
            comparison_total += 1
            comparison_equal += equal
            target_results[item_id]["atomic_targets"].append({
                "rule_id": target.rule_id,
                "dependency_slice": selection.to_dict(),
                "same_check_statuses": equal,
                **outputs,
            })
        target_results[item_id]["reason"] = (
            "采购制度、组织事实与语义完备性尚待独立核定"
            if targets else "无通过校验的目标 Norm"
        )

    return {
        "freeze_sha256": evidence["freeze_sha256"],
        "registry_sha256": snapshot_hash(snapshot),
        "solver_version": backend.version,
        "timeout_ms": timeout_ms,
        "norms_accepted": len(accepted),
        "norms_input": len(bundle["norms"]),
        "norms_rejected": rejected,
        "facts_accepted": len(validated_facts),
        "facts_input": len(snapshot.facts),
        "targets_total": len(target_results),
        "targets_with_solver_attempts": sum(bool(r["atomic_targets"]) for r in target_results.values()),
        "targets_unknown": len(target_results),
        "atomic_check_status_agreement": {
            "matched": comparison_equal, "total": comparison_total,
        },
        "raw_predictions": target_results,
        "business_precision_recall_f1": None,
    }
