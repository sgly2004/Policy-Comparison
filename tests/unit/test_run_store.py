"""The fault injection tests of the run store.

Issue #8 (V2-G03) requires that the store refuses a second writer, that a
late write from an old process does not overwrite a newer result, that a
half written file is never visible, that a resume with a different
fingerprint is refused and that a missing group is reported.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest

from policy_comparison.io.run_store import (
    Fingerprint,
    RunLocked,
    RunStore,
    atomic_write_text,
    utc_run_id,
)


def _store(tmp_path: Path, **kwargs) -> RunStore:
    return RunStore(
        tmp_path / "run",
        fingerprint=Fingerprint(config_hash=kwargs.pop("config_hash", "c1")),
        run_id=kwargs.pop("run_id", "r1"),
        **kwargs,
    )


def test_a_run_directory_is_immutable(tmp_path):
    store = _store(tmp_path)
    store.write_artifact("x", "a.json", {"v": 1})
    with pytest.raises(RunLocked):
        _store(tmp_path, run_id="r2")


def test_a_second_writer_is_refused(tmp_path):
    # V2-G03: a run has exactly one writer.  A second writer is
    # refused, not silently accepted.
    store = _store(tmp_path)
    with pytest.raises(RunLocked):
        RunStore(tmp_path / "run", create=False, writer_id="w-other")
    store.close()


def test_a_dead_writer_lease_is_taken_over(tmp_path):
    # A writer whose process is gone leaves a stale lease: the lease is
    # taken over, so that a crashed run can be resumed instead of being
    # locked forever.
    store = _store(tmp_path)
    store.close()
    with store._transaction():
        store.db.execute(
            "INSERT OR REPLACE INTO writers(writer_id, started_at, pid, hostname)"
            " VALUES('w-dead', 0, 999999, ?)",
            (os.uname().nodename,),
        )
    resumed = RunStore(tmp_path / "run", create=False, writer_id="w-new")
    assert resumed.writer_id == "w-new"
    kinds = [event["kind"] for event in resumed.events()]
    assert "writer.stale_taken_over" in kinds


def test_a_late_write_from_a_displaced_writer_is_refused(tmp_path):
    # A writer whose lease was taken over may not write into the run.
    store = _store(tmp_path)
    with store._transaction():
        store.db.execute("DELETE FROM writers WHERE writer_id = ?", (store.writer_id,))
    with pytest.raises(RunLocked):
        store.write_artifact("formalize", "i1.json", {"v": 1})


def test_a_late_write_does_not_overwrite_the_earlier_artifact(tmp_path):
    store = _store(tmp_path)
    store.write_artifact("formalize", "i1.json", {"v": 1})
    store.write_artifact("formalize", "i1.json", {"v": 2})
    index = store.artifact_index()
    ids = [record["artifact_id"] for record in index]
    assert "formalize/i1.json" in ids
    assert "formalize/i1.json.r2" in ids
    first = [r for r in index if r["artifact_id"] == "formalize/i1.json"][0]
    assert Path(first["path"]).is_file()


def test_the_same_content_is_not_written_twice(tmp_path):
    store = _store(tmp_path)
    store.write_artifact("formalize", "i1.json", {"v": 1})
    store.write_artifact("formalize", "i1.json", {"v": 1})
    ids = [record["artifact_id"] for record in store.artifact_index()]
    assert ids.count("formalize/i1.json") == 1


def test_a_resume_with_a_different_fingerprint_is_refused(tmp_path):
    store = _store(tmp_path)
    with pytest.raises(Exception):
        store.check_fingerprint(Fingerprint(config_hash="other"))


def test_a_resume_with_the_same_fingerprint_is_accepted(tmp_path):
    store = _store(tmp_path)
    store.check_fingerprint(Fingerprint(config_hash="c1"))


def test_the_event_log_is_append_only_and_ordered(tmp_path):
    store = _store(tmp_path)
    for index in range(5):
        store.event("t", "s" + str(index), {"i": index})
    events = store.events()
    assert [e["seq"] for e in events] == [1, 2, 3, 4, 5]


def test_an_atomic_write_never_leaves_a_partial_file(tmp_path):
    target = tmp_path / "a" / "b.json"
    digest = atomic_write_text(target, "x" * 100)
    assert target.is_file()
    assert not list(target.parent.glob("*.tmp-*"))
    assert len(digest) == 64


def test_the_verification_reports_a_missing_artifact(tmp_path):
    store = _store(tmp_path)
    store.write_artifact("x", "a.json", {"v": 1})
    result = store.verify_run()
    assert result["ok"]
    index = store.artifact_index()
    Path(index[0]["path"]).unlink()
    result = store.verify_run()
    assert not result["ok"]
    assert any("missing artefact" in problem for problem in result["problems"])


def test_the_verification_reports_a_changed_artifact(tmp_path):
    store = _store(tmp_path)
    store.write_artifact("x", "a.json", {"v": 1})
    index = store.artifact_index()
    Path(index[0]["path"]).write_text('{"v": 2}', encoding="utf-8")
    result = store.verify_run()
    assert not result["ok"]
    assert any("hash mismatch" in problem for problem in result["problems"])


def test_the_concurrent_writes_do_not_lose_a_record(tmp_path):
    store = _store(tmp_path)
    def work(index):
        store.write_artifact("formalize", "i%d.json" % index, {"i": index})
    threads = [threading.Thread(target=work, args=(i,)) for i in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    ids = [r["artifact_id"] for r in store.artifact_index()]
    assert len(ids) == 16
    assert len(set(ids)) == 16


def test_the_run_id_is_unique():
    assert utc_run_id() != utc_run_id()
