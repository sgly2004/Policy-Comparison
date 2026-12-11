"""The fault injection of the run store: the kills and the late writes."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from policy_comparison.io.run_store import Fingerprint, RunStore

ROOT = Path(__file__).resolve().parents[2]


def test_a_step_is_reused_only_with_the_same_fingerprint(tmp_path):
    store = RunStore(tmp_path / "run", fingerprint=Fingerprint(config_hash="c"), run_id="r")
    store.start_step("freeze", fingerprint="fp1")
    store.finish_step("freeze", detail="done")
    assert store.step_status("freeze") == "done"
    assert store.step_fingerprint("freeze") == "fp1"
    store.start_step("freeze", fingerprint="fp2")
    store.finish_step("freeze", detail="again")
    assert store.step_fingerprint("freeze") == "fp2"


def test_the_events_survive_a_kill(tmp_path):
    """A killed process leaves the events that were already written."""
    script = (
        "import sys; sys.path.insert(0, %r)\n"
        "from policy_comparison.io.run_store import RunStore, Fingerprint\n"
        "s = RunStore(%r, fingerprint=Fingerprint(config_hash='c'), run_id='r')\n"
        "s.event('x', 'before', {'i': 1})\n"
        "import os; os._exit(9)\n"
    ) % (str(ROOT / "src"), str(tmp_path / "run"))
    subprocess.run([sys.executable, "-c", script], check=False)
    store = RunStore(tmp_path / "run", create=False)
    kinds = [event["kind"] for event in store.events()]
    assert "x" in kinds
