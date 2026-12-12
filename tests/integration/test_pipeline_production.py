"""The integration test of the whole production pipeline.

This test goes through the one entry point of the system,
policy_comparison.pipeline.Pipeline, and it exercises the four modules
in the order of the contract:

    freeze -> formalize A -> canonicalize -> formalize B
    -> equivalence -> fidelity loop -> compliance -> business loop
    -> report

The model is a deterministic local server that speaks the real gateway
protocol, so the production client, the production prompt, the
production compiler and the production run store are the code under
test.  The mathematics is real: the verification runs the real Z3
backend.

The assertions are concrete.  A test that accepts two opposite
outcomes is forbidden, so every assertion below states what the run
must actually produce.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from policy_comparison.config import RunConfig  # noqa: E402
from policy_comparison.io.run_store import Fingerprint, RunStore  # noqa: E402
from policy_comparison.pipeline import Pipeline  # noqa: E402
from tests.support.fake_services import FakeServices  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "mini-corpus"


def _config(tmp_path: Path, base_url: str) -> RunConfig:
    """The configuration of the integration run.

    The run uses the local services of the test, the fixture corpus and
    a short optimisation budget, so that the whole state machine is
    really executed.
    """
    return RunConfig(
        name="v2-integration",
        data_root=str(FIXTURE),
        run_root=str(tmp_path / "runs"),
        role_a={"provider": "glm", "model_name": "glm-pro", "temperature": 0.0, "attempts": 2},
        role_b={
            "provider": "deepseek",
            "model_name": "deepseek",
            "temperature": 0.0,
            "attempts": 2,
        },
        judge={
            "provider": "deepseek",
            "model_name": "deepseek",
            "temperature": 0.0,
            "attempts": 2,
        },
        encoder={"backend": "legacy_bge", "endpoint": base_url, "top_k": 8, "cluster_size": 16},
        solver={"timeout_ms": 20000},
        optimizer={
            "max_rounds_per_phase": 2,
            "batch_size": 8,
            "sensitivity_budget": 12,
            "max_joint_combinations": 1,
            "evidence_snippets": 4,
        },
        concurrency=2,
        domain={
            "title": "V2 工程集成样例域",
            "include_doc_ids": ("test-internal-0001", "test-external-0001"),
            "reasons": {
                "test-internal-0001": "内规样例。",
                "test-external-0001": "外规样例。",
            },
        },
    )


@pytest.fixture
def services():
    fake = FakeServices()
    base_url = fake.start()
    try:
        yield base_url
    finally:
        fake.stop()


def _store(tmp_path: Path, config: RunConfig) -> RunStore:
    """A store with the identity of the run."""
    fingerprint = Fingerprint(
        source_commit="integration",
        dirty_diff_hash="integration",
        config_hash="integration",
        model_ids=("glm-pro", "deepseek"),
        prompt_hashes=("integration",),
        schema_version="pc-logic/2.1",
        encoder="integration",
        split="integration",
    )
    return RunStore(
        tmp_path / "run",
        fingerprint=fingerprint,
        run_id="integration-run",
    )


def test_the_whole_pipeline_runs_and_produces_its_artefacts(tmp_path, services, monkeypatch):
    """The four modules run in order and every artefact is produced.

    The test asserts the concrete state of the run: the frozen domain
    holds the two clauses of the fixture, both roles produced a bundle
    for every clause, the knowledge base is not empty, the verification
    really called the solver, the optimiser ran, and the report exists
    with its review package.
    """
    monkeypatch.setenv("PIPELINE_GLM_URL", services + "/v1/chat/completions")
    monkeypatch.setenv("PIPELINE_DEEPSEEK_URL", services + "/v1/chat/completions")
    monkeypatch.setenv("RETRIEVER_ENDPOINT", services)
    monkeypatch.setenv("PIPELINE_GLM_PRO_API_KEY", "test-key")
    monkeypatch.setenv("PIPELINE_DEEPSEEK_API_KEY", "test-key")

    config = _config(tmp_path, services)
    store = _store(tmp_path, config)
    pipeline = Pipeline(config, store, data_root=Path(config.data_root))
    result = pipeline.run()

    # -- the run itself ------------------------------------------------
    assert result["status"] in ("complete", "partial"), (
        "the pipeline did not complete: " + json.dumps(result["stages"], ensure_ascii=False)
    )
    stages = [stage["name"] for stage in result["stages"]]
    for name in (
        "freeze",
        "formalize_a",
        "canonicalize",
        "formalize_b",
        "verify_equivalence",
        "optimize_fidelity",
        "verify_equivalence_final",
        "verify_compliance",
        "optimize_compliance",
        "verify_final",
        "report",
    ):
        assert name in stages, "the stage " + name + " did not run"

    # -- the frozen domain ---------------------------------------------
    domain = json.loads(
        (store.run_dir / "artifacts" / "freeze" / "domain.json").read_text(encoding="utf-8")
    )
    assert domain["n_total"] == 2, "the frozen domain does not hold the two fixture clauses"
    assert domain["n_internal"] == 1
    assert domain["n_external"] == 1

    # -- both roles formalised every clause ----------------------------
    for role in ("A", "B"):
        bundles = json.loads(
            (
                store.run_dir / "artifacts" / "formalize" / ("bundles." + role + ".json")
            ).read_text(encoding="utf-8")
        )
        assert len(bundles) == 2, "role " + role + " did not formalise every clause"
        for bundle in bundles:
            assert bundle["status"] == "complete", (
                "role " + role + " produced a bundle of status " + bundle["status"]
            )
            assert bundle["concepts"], "a bundle of role " + role + " has no concept"
            assert bundle["rules"], "a bundle of role " + role + " has no rule"

    # -- the knowledge base is not empty --------------------------------
    snapshot = json.loads(
        (store.run_dir / "artifacts" / "snapshot" / "K0.json").read_text(encoding="utf-8")
    )
    assert snapshot["canonical_symbols"], "the knowledge base has no canonical symbol"
    assert snapshot["i_norms"], "the knowledge base has no internal rule"
    assert snapshot["e_norms"], "the knowledge base has no external rule"

    # -- the verification really used the solver ------------------------
    compliance = json.loads(
        (store.run_dir / "artifacts" / "verify" / "compliance.C0.json").read_text(
            encoding="utf-8"
        )
    )
    assert compliance, "the compliance check produced no result"
    statuses = {result["status"] for result in compliance}
    assert statuses <= {"sat", "unsat", "unknown", "unsupported", "error"}, (
        "the compliance check produced a status outside the contract: " + repr(statuses)
    )
    assert any(
        result["solver_version"].startswith("z3-") for result in compliance
    ), "the compliance check did not run on the real solver"

    # -- the report and its review package ------------------------------
    report = json.loads(
        (store.run_dir / "artifacts" / "reports" / "report.json").read_text(encoding="utf-8")
    )
    assert report["summary"]["snapshots"]["K0"]["canonical_symbols"] > 0
    assert "Kf" in report["summary"]["snapshots"]
    assert "Kfinal" in report["summary"]["snapshots"]
    packet = (
        store.run_dir / "reports" / "review_packet.jsonl"
    ).read_text(encoding="utf-8").strip()
    assert packet, "the review package is empty"
    for line in packet.splitlines():
        record = json.loads(line)
        assert record["kind"] in (
            "business_candidate",
            "unresolved_case",
            "fidelity_candidate",
            "fidelity_unresolved",
            "pending_semantic",
            "patch",
        )

    # -- the run can be verified from its raw artefacts -----------------
    verification = store.verify_run()
    assert verification["ok"], (
        "the run did not verify: " + json.dumps(verification["problems"], ensure_ascii=False)
    )
    assert verification["detail"]["expected_items"] == 2
    assert verification["detail"]["formalised_a"] == 2
    assert verification["detail"]["formalised_b"] == 2


def test_the_resumed_run_produces_the_same_result(tmp_path, services, monkeypatch):
    """A resumed run continues at the first stage that is not reusable.

    The test crashes the run after the canonicalisation, resumes it and
    compares the result with the result of the uninterrupted run.  The
    two results have to agree on the content, not only on the counts.
    """
    monkeypatch.setenv("PIPELINE_GLM_URL", services + "/v1/chat/completions")
    monkeypatch.setenv("PIPELINE_DEEPSEEK_URL", services + "/v1/chat/completions")
    monkeypatch.setenv("RETRIEVER_ENDPOINT", services)
    monkeypatch.setenv("PIPELINE_GLM_PRO_API_KEY", "test-key")
    monkeypatch.setenv("PIPELINE_DEEPSEEK_API_KEY", "test-key")

    config = _config(tmp_path, services)

    # -- the uninterrupted run -----------------------------------------
    store_a = _store(tmp_path / "a", config)
    pipeline_a = Pipeline(config, store_a, data_root=Path(config.data_root))
    full = pipeline_a.run()

    # -- the interrupted run -------------------------------------------
    store_b = _store(tmp_path / "b", config)
    pipeline_b = Pipeline(config, store_b, data_root=Path(config.data_root))
    pipeline_b.run(stages=["freeze", "formalize_a", "canonicalize"])
    first = len(store_b.steps())
    assert first >= 3

    # the writer lease of the interrupted run is released, exactly as a
    # crashed process would release it
    store_b.close()

    # the resumed run continues and reuses the stages that are done
    resumed_store = RunStore(store_b.run_dir, create=False)
    pipeline_c = Pipeline(config, resumed_store, data_root=Path(config.data_root))
    resumed = pipeline_c.run()

    assert resumed["status"] == full["status"], (
        "the resumed run ended in a different state: "
        + resumed["status"]
        + " against "
        + full["status"]
    )
    reused = [
        stage["name"]
        for stage in resumed["stages"]
        if stage["status"] == "reused"
    ]
    assert "canonicalize" in reused, (
        "the resumed run did not reuse the canonicalisation: " + repr(reused)
    )

    report_a = json.loads(
        (store_a.run_dir / "artifacts" / "reports" / "report.json").read_text(
            encoding="utf-8"
        )
    )
    report_b = json.loads(
        (store_b.run_dir / "artifacts" / "reports" / "report.json").read_text(
            encoding="utf-8"
        )
    )
    assert (
        report_a["summary"]["snapshots"]["K0"]["hash"]
        == report_b["summary"]["snapshots"]["K0"]["hash"]
    ), "the resumed run built a different knowledge base"
    assert (
        report_a["summary"]["formalization"]["role_a"]["rules"]
        == report_b["summary"]["formalization"]["role_a"]["rules"]
    )


def test_a_broken_model_is_blocked_and_not_reported_as_a_success(tmp_path, monkeypatch):
    """A stage whose model calls all fail is blocked, not complete.

    The run must not continue as if the empty result were a formal
    result: the state of the run says that the stage was blocked.
    """
    broken = "http://127.0.0.1:9/v1/chat/completions"
    monkeypatch.setenv("PIPELINE_GLM_URL", broken)
    monkeypatch.setenv("PIPELINE_DEEPSEEK_URL", broken)
    monkeypatch.setenv("PIPELINE_GLM_PRO_API_KEY", "test-key")
    monkeypatch.setenv("PIPELINE_DEEPSEEK_API_KEY", "test-key")

    config = _config(tmp_path, "http://127.0.0.1:9")
    store = _store(tmp_path, config)
    pipeline = Pipeline(config, store, data_root=Path(config.data_root))
    result = pipeline.run(stages=["freeze", "formalize_a", "canonicalize"])
    states = {stage.name: stage.status for stage in pipeline.stage_results}
    assert states.get("formalize_a") == "blocked", (
        "a formalisation whose calls all failed was reported as " + repr(states)
    )
    # The canonicalisation depends on the formalisation, so it is
    # blocked as well: the run must not continue with an empty library
    # and report the result of the later stage as a real answer.
    assert states.get("canonicalize") == "blocked", (
        "the canonicalisation ran after a blocked formalisation: " + repr(states)
    )
    assert result["status"] == "blocked", (
        "the run was reported as " + repr(result["status"]) + " after a blocked stage"
    )
    # The failure is kept, not swallowed: the bundles of the role carry
    # the error and the run records the failure.
    bundles = json.loads(
        (store.run_dir / "artifacts" / "formalize" / "bundles.A.json").read_text(
            encoding="utf-8"
        )
    )
    assert bundles, "the failed formalisation produced no bundle record"
    assert all(bundle["status"] == "failed" for bundle in bundles), (
        "a bundle of a failed formalisation is not marked failed"
    )
    assert all(bundle["error"] for bundle in bundles), (
        "a failed bundle carries no error"
    )


@pytest.mark.parametrize("recovered_item", [False, True])
def test_partial_m1_resumes_only_missing_results(tmp_path, services, monkeypatch, recovered_item):
    from policy_comparison.formalize.service import Formalizer

    monkeypatch.setenv("PIPELINE_GLM_URL", services + "/v1/chat/completions")
    monkeypatch.setenv("PIPELINE_GLM_PRO_API_KEY", "test-key")
    config = _config(tmp_path, services)
    store = _store(tmp_path, config)
    Pipeline(config, store).run(stages=["freeze", "formalize_a"])
    partial = store.read_artifact("formalize", "bundles.A.json")
    assert len(partial) == 2 and all(row["status"] != "failed" for row in partial)
    failed = partial[0]
    failed_id = failed["item_id"]
    failed["status"] = "failed"
    store.write_artifact("formalize", "bundles.A.json", partial)
    if not recovered_item:
        key = failed_id + ".A.json"
        record = store.read_artifact("formalize", key)
        record["status"] = "failed"
        record["bundle"]["status"] = "failed"
        store.write_artifact("formalize", key, record)
    store.finish_step("formalize_a", status="partial")
    directory = store.run_dir
    store.close()

    called = []
    original = Formalizer.formalize

    def tracked(self, clause, **kwargs):
        called.append(clause.item_id)
        return original(self, clause, **kwargs)

    monkeypatch.setattr(Formalizer, "formalize", tracked)
    restarted = RunStore(directory, create=False)
    assert Pipeline(config, restarted).run(stages=["freeze", "formalize_a"])["status"] == "complete"
    assert called == ([] if recovered_item else [failed_id])
    assert len(restarted.read_artifact("formalize", "bundles.A.json")) == 2
    restarted.close()
