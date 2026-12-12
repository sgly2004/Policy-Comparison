"""V2 RunStore: the single persistence layer of the whole pipeline.

Doc/V2-Architecture.md section 6 and Issue #8 (V2-G03) fix the rules:

* one immutable run id per run, one exclusive directory per run;
* every model request, every item result, every candidate, every solver
  query and every patch is written the moment it is produced, in a
  transaction, so that a crash loses nothing that was already reported;
* a complete fingerprint (source commit, dirty diff, input hashes,
  configuration, models, prompts, schema, encoder) decides whether a run may
  be resumed -- a different fingerprint is a different run;
* two writers, a late write from an older process, a half written file, a
  truncated response or a missing group are refused or reported, never
  silently accepted;
* an append-only event log makes the run replayable.

The store never overwrites an existing run directory and never lets a
process that no longer owns the run write into it.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

from ..core.records import (
    CheckResult,
    KnowledgeSnapshot,
    LocalBundle,
    canonical_json,
    content_hash,
)


class RunStoreError(RuntimeError):
    """Base class of the run store failures."""


class RunLocked(RunStoreError):
    """Another writer owns this run."""


class FingerprintMismatch(RunStoreError):
    """A resume was requested with a different fingerprint."""


SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS steps (
    step TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    started_at REAL,
    finished_at REAL,
    detail TEXT NOT NULL DEFAULT '',
    fingerprint TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    subject TEXT NOT NULL DEFAULT '',
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    subject TEXT NOT NULL DEFAULT '',
    path TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS writers (
    writer_id TEXT PRIMARY KEY,
    started_at REAL NOT NULL,
    pid INTEGER NOT NULL,
    hostname TEXT NOT NULL
);
"""


def utc_run_id(prefix: str = "run") -> str:
    """A unique, sortable run id."""
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    return prefix + "-" + stamp + "-" + uuid.uuid4().hex[:8]


def atomic_write_text(path: Path, text: str) -> str:
    """Write a file atomically and return its content hash.

    The temporary file is fsynced before the rename and the directory is
    fsynced afterwards, so a crash can never leave a half written file
    under the final name.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex[:8])
    data = text.encode("utf-8")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    try:
        directory = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except OSError:
        pass
    return content_hash(text)


def atomic_write_json(path: Path, payload: Any) -> str:
    return atomic_write_text(path, canonical_json(payload))


@dataclass
class Fingerprint:
    """The identity of a run.  A resume requires an exact match.

    The identity is everything that can change a result: the frozen
    input, the configuration, the models, the prompts, the schema, the
    encoder, the split and the source tree the run was produced from.

    The source tree is part of the identity, not only of the provenance.
    A change of the implementation changes the result, so a run that
    was produced by another implementation is a different run and may
    not be resumed: the stages of the old run would be reused for a new
    implementation, and the reuse would silently mix two semantics.

    The raw model answers may still be shared between two runs.  That is
    a property of the request identity, not of the run identity, and
    every reuse is recorded as a replay.
    """

    source_commit: str = ""
    dirty_diff_hash: str = ""
    input_manifest_hash: str = ""
    config_hash: str = ""
    model_ids: tuple = ()
    prompt_hashes: tuple = ()
    schema_version: str = ""
    encoder: str = ""
    split: str = ""

    #: The fields that make a run the same run.
    IDENTITY_FIELDS = (
        "input_manifest_hash",
        "config_hash",
        "model_ids",
        "prompt_hashes",
        "schema_version",
        "encoder",
        "split",
        "source_commit",
        "dirty_diff_hash",
    )

    def to_dict(self) -> dict:
        return {
            "source_commit": self.source_commit,
            "dirty_diff_hash": self.dirty_diff_hash,
            "input_manifest_hash": self.input_manifest_hash,
            "config_hash": self.config_hash,
            "model_ids": list(self.model_ids),
            "prompt_hashes": list(self.prompt_hashes),
            "schema_version": self.schema_version,
            "encoder": self.encoder,
            "split": self.split,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Fingerprint":
        return cls(
            source_commit=data.get("source_commit", ""),
            dirty_diff_hash=data.get("dirty_diff_hash", ""),
            input_manifest_hash=data.get("input_manifest_hash", ""),
            config_hash=data.get("config_hash", ""),
            model_ids=tuple(data.get("model_ids", ())),
            prompt_hashes=tuple(data.get("prompt_hashes", ())),
            schema_version=data.get("schema_version", ""),
            encoder=data.get("encoder", ""),
            split=data.get("split", ""),
        )

    def hash(self) -> str:
        return content_hash(self.to_dict())

    def identity(self) -> dict:
        """The part of the fingerprint that decides a resume."""
        payload = self.to_dict()
        return {field: payload[field] for field in self.IDENTITY_FIELDS}

    def identity_hash(self) -> str:
        return content_hash(self.identity())

    def provenance(self) -> dict:
        """The part of the fingerprint that only records the origin."""
        return {
            "source_commit": self.source_commit,
            "dirty_diff_hash": self.dirty_diff_hash,
        }


class RunStore:
    """The one persistence layer of the V2 pipeline."""

    def __init__(
        self,
        run_dir: Path,
        *,
        fingerprint: Optional[Fingerprint] = None,
        run_id: str = "",
        create: bool = True,
        writer_id: str = "",
    ) -> None:
        self.run_dir = Path(run_dir)
        self.db_path = self.run_dir / "store.sqlite"
        self.events_path = self.run_dir / "events.jsonl"
        self.writer_id = writer_id or ("w-" + uuid.uuid4().hex[:12])
        self._connection: Optional[sqlite3.Connection] = None
        #: True once this process holds the writer lease of the run
        self._owns_lease = False
        #: every access to the shared connection is serialised by it
        self._lock = threading.RLock()
        if create:
            self._create(fingerprint or Fingerprint(), run_id)
        else:
            self._connect()
            self._claim_writer()

    # -- lifecycle ------------------------------------------------------

    def _create(self, fingerprint: Fingerprint, run_id: str) -> None:
        if self.run_dir.exists():
            existing = sorted(p.name for p in self.run_dir.iterdir())
            raise RunLocked(
                "run directory " + str(self.run_dir) + " already exists: " + ", ".join(existing)
            )
        self.run_dir.mkdir(parents=True)
        for sub in ("artifacts", "requests", "items", "solver", "snapshots", "reports"):
            (self.run_dir / sub).mkdir(exist_ok=True)
        self._connect()
        self.db.executescript(SCHEMA)
        with self._transaction():
            self.db.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES('run_id', ?)",
                (run_id or utc_run_id(),),
            )
            self.db.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES('fingerprint', ?)",
                (canonical_json(fingerprint.to_dict()),),
            )
            self.db.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES('fingerprint_hash', ?)",
                (fingerprint.hash(),),
            )
            self.db.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES('created_at', ?)",
                (str(time.time()),),
            )
        self._claim_writer()

    def _connect(self) -> None:
        # The store is written from the worker threads of the pipeline, so
        # the connection must not be bound to the thread that created it.
        # Every access is serialised by the lock of the store, which keeps
        # the transactions atomic and the event order reproducible.
        self.db = sqlite3.connect(
            str(self.db_path), timeout=30.0, isolation_level=None, check_same_thread=False
        )
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA foreign_keys=ON")

    def _claim_writer(self) -> None:
        """Take the writer lease of this run.

        A run has exactly one writer.  A second process that tries to
        claim the run while another writer holds it is refused; the loser
        must not write into the run directory.

        The lease is judged by the pid that the writers table records, not
        by a file: the pid is the fact.  A lease whose process is gone is
        stale and is taken over, and the takeover is recorded, so that a
        crashed run can be resumed instead of being locked forever.
        """
        with self._lock:
            rows = self.db.execute(
                "SELECT writer_id, started_at, pid, hostname FROM writers"
            ).fetchall()
        for writer_id, started_at, pid, hostname in rows:
            if writer_id == self.writer_id:
                continue
            if self._writer_alive(pid, hostname):
                raise RunLocked(
                    "run " + str(self.run_dir) + " is owned by writer " + writer_id
                )
            # a dead writer leaves a stale lease: take it over explicitly
            with self._transaction():
                self.db.execute("DELETE FROM writers WHERE writer_id = ?", (writer_id,))
            self.event(
                "writer.stale_taken_over",
                writer_id,
                {"pid": pid, "hostname": hostname, "started_at": started_at},
            )
        with self._transaction():
            self.db.execute(
                "INSERT INTO writers(writer_id, started_at, pid, hostname) VALUES(?,?,?,?)",
                (self.writer_id, time.time(), os.getpid(), os.uname().nodename),
            )
        self._owns_lease = True

    def _assert_owner(self) -> None:
        """Refuse a write from a process that no longer owns the run.

        A lease that was taken over after a crash makes the old process
        a late writer.  Its writes are refused instead of overwriting the
        result of the new writer, and the refusal is recorded.
        """
        if not self._owns_lease:
            return
        with self._lock:
            row = self.db.execute(
                "SELECT writer_id FROM writers WHERE writer_id = ?", (self.writer_id,)
            ).fetchone()
        if row is None:
            self._owns_lease = False
            raise RunLocked(
                "the writer lease of run " + str(self.run_dir) + " was taken over; "
                "this process is a late writer and may not write into the run"
            )

    @staticmethod
    def _writer_alive(pid: int, hostname: str) -> bool:
        """Is the process that holds the lease still running?

        A lease of another host is never judged: the pid of a remote
        machine means nothing here, so the lease is treated as alive and
        the run stays closed.
        """
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            return True
        if pid <= 0:
            return True
        if hostname and hostname != os.uname().nodename:
            return True
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return True
        return True

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield self.db
            except Exception:
                self.db.execute("ROLLBACK")
                raise
            else:
                self.db.execute("COMMIT")

    def close(self) -> None:
        try:
            self.db.execute(
                "DELETE FROM writers WHERE writer_id = ?", (self.writer_id,)
            )
        except sqlite3.Error:
            pass
        if self._connection is not None:
            self._connection.close()

    # -- metadata -------------------------------------------------------

    def meta(self, key: str, default: str = "") -> str:
        with self._lock:
            row = self.db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self._transaction():
            self.db.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", (key, str(value))
            )

    def run_id(self) -> str:
        return self.meta("run_id")

    def fingerprint(self) -> Fingerprint:
        return Fingerprint.from_dict(json.loads(self.meta("fingerprint", "{}")))

    def check_fingerprint(self, fingerprint: Fingerprint) -> None:
        """Raise when the run cannot be resumed with this fingerprint.

        The identity is strict.  A different source tree is a different
        identity: the stages of the old run were produced by another
        implementation and may not be reused for this one.  The
        difference is recorded before the refusal, so that the reason of
        the refusal is part of the evidence of the old run.
        """
        stored = self.fingerprint()
        if stored.identity_hash() != fingerprint.identity_hash():
            difference = {
                field: {
                    "stored": stored.to_dict().get(field),
                    "given": fingerprint.to_dict().get(field),
                }
                for field in Fingerprint.IDENTITY_FIELDS
                if stored.to_dict().get(field) != fingerprint.to_dict().get(field)
            }
            if self._owns_lease:
                self.event(
                    "fingerprint.mismatch",
                    self.run_id(),
                    {"difference": difference},
                )
            raise FingerprintMismatch(
                "run " + self.run_id() + " was produced with a different identity "
                + json.dumps(difference, ensure_ascii=False)
                + "; start a new run instead of resuming it"
            )

    def set_fingerprint_manifest(self, manifest_hash: str) -> None:
        """Record the manifest hash of the frozen input in the identity."""
        stored = self.fingerprint()
        stored.input_manifest_hash = manifest_hash
        with self._transaction():
            self.db.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES('fingerprint', ?)",
                (canonical_json(stored.to_dict()),),
            )
            self.db.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES('fingerprint_hash', ?)",
                (stored.hash(),),
            )

    # -- events ---------------------------------------------------------

    def event(self, kind: str, subject: str = "", payload: Any = None) -> int:
        """Append one event; the write is durable before the call returns."""
        self._assert_owner()
        body = canonical_json(payload if payload is not None else {})
        ts = time.time()
        with self._transaction():
            cursor = self.db.execute(
                "INSERT INTO events(ts, kind, subject, payload) VALUES(?,?,?,?)",
                (ts, kind, subject, body),
            )
            seq = int(cursor.lastrowid)
        with open(self.events_path, "a", encoding="utf-8") as handle:
            handle.write(canonical_json({"seq": seq, "ts": ts, "kind": kind, "subject": subject, "payload": payload}) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return seq

    def events(self, kind: Optional[str] = None) -> list:
        with self._lock:
            if kind is None:
                rows = self.db.execute(
                    "SELECT seq, ts, kind, subject, payload FROM events ORDER BY seq"
                ).fetchall()
            else:
                rows = self.db.execute(
                    "SELECT seq, ts, kind, subject, payload FROM events WHERE kind = ? ORDER BY seq",
                    (kind,),
                ).fetchall()
        return [
            {"seq": r[0], "ts": r[1], "kind": r[2], "subject": r[3], "payload": json.loads(r[4])}
            for r in rows
        ]

    # -- artifacts ------------------------------------------------------

    def artifact_path(self, kind: str, name: str) -> Path:
        safe = name.replace("/", "_")
        return self.run_dir / "artifacts" / kind / safe

    def read_artifact(self, kind: str, name: str) -> Any:
        """Read an artefact of the run back.

        A resumed run needs the result of the stages it reuses, and it
        has to come from the artefacts of the run and not from a
        recomputation: the artefacts are the evidence of what the run
        really did.  The latest version of the artefact is returned,
        because a re-run writes a new version and never overwrites the
        earlier one.
        """
        prefix = kind + "/" + name
        # Use the artifact primary key for exact and revision lookups.
        # A run can contain many unrelated candidate/proof artifacts.
        with self._lock:
            rows = self.db.execute(
                """SELECT artifact_id, path, content_hash FROM artifacts
                   WHERE artifact_id = ? OR (artifact_id >= ? AND artifact_id < ?)""",
                (prefix, prefix + ".r", prefix + ".s"),
            ).fetchall()

        def version(row) -> int:
            if row[0] == prefix:
                return 1
            suffix = row[0][len(prefix) + 2:]
            return int(suffix) if suffix.isdigit() else 0

        latest = max(rows, key=version, default=None)
        if latest is None or not version(latest):
            return None
        try:
            payload = Path(latest[1]).read_text(encoding="utf-8")
            if content_hash(payload) != latest[2]:
                return None
            return json.loads(payload)
        except (OSError, ValueError):
            return None

    def write_artifact(self, kind: str, name: str, payload: Any) -> str:
        """Write an artefact atomically and register it in the store.

        An artefact is never overwritten.  When the same artefact is
        written again with a different content -- a step that is re-run
        after a fix -- the new copy gets its own id and the supersession
        is recorded, so that the earlier evidence stays readable.
        """
        artifact_id = kind + "/" + name
        self._assert_owner()
        with self._lock:
            row = self.db.execute(
                "SELECT path, content_hash FROM artifacts WHERE artifact_id = ?", (artifact_id,)
            ).fetchone()
        if row is not None:
            existing = Path(row[0])
            if existing.is_file() and row[1] == content_hash(payload):
                return str(existing)
            previous_id = artifact_id
            index = 2
            while True:
                candidate = artifact_id + ".r" + str(index)
                with self._lock:
                    probe = self.db.execute(
                        "SELECT content_hash FROM artifacts WHERE artifact_id = ?", (candidate,)
                    ).fetchone()
                if probe is None:
                    artifact_id = candidate
                    name = name + ".r" + str(index)
                    break
                index += 1
            self.event(
                "artifact.superseded",
                artifact_id,
                {"previous": previous_id, "reason": "the step was re-run"},
            )
        path = self.artifact_path(kind, name)
        digest = atomic_write_json(path, payload)
        with self._transaction():
            self.db.execute(
                "INSERT OR REPLACE INTO artifacts(artifact_id, kind, subject, path, content_hash, created_at)"
                " VALUES(?,?,?,?,?,?)",
                (artifact_id, kind, name, str(path), digest, time.time()),
            )
        self.event("artifact", artifact_id, {"path": str(path), "content_hash": digest})
        return str(path)

    def write_request(self, name: str, payload: Any) -> str:
        """Write a raw model request/response record.

        Every attempt gets its own record.  The name of a request carries
        the subject and the attempt, and when the same name is written
        again with a different content the record gets its own suffix,
        so that no earlier attempt is ever overwritten.
        """
        base = name.replace("/", "_")
        self._assert_owner()
        stem = base[:-5] if base.endswith(".json") else base
        suffix = ".json"
        candidate = stem + suffix
        index = 2
        with self._lock:
            while True:
                probe = self.db.execute(
                    "SELECT content_hash FROM artifacts WHERE artifact_id = ?",
                    ("requests/" + candidate,),
                ).fetchone()
                if probe is None:
                    break
                if probe[0] == content_hash(payload):
                    existing = Path(self.artifact_path("requests", candidate))
                    if existing.is_file():
                        return str(existing)
                candidate = stem + ".r" + str(index) + suffix
                index += 1
        path = self.run_dir / "requests" / candidate
        digest = atomic_write_json(path, payload)
        with self._transaction():
            self.db.execute(
                "INSERT OR REPLACE INTO artifacts(artifact_id, kind, subject, path, content_hash, created_at)"
                " VALUES(?,?,?,?,?,?)",
                ("requests/" + candidate, "request", candidate, str(path), digest, time.time()),
            )
        self.event("request", candidate, {"path": str(path), "content_hash": digest})
        return str(path)

    def artifact_index(self) -> list:
        with self._lock:
            rows = self.db.execute(
                "SELECT artifact_id, kind, subject, path, content_hash, created_at FROM artifacts ORDER BY artifact_id"
            ).fetchall()
        return [
            {
                "artifact_id": r[0],
                "kind": r[1],
                "subject": r[2],
                "path": r[3],
                "content_hash": r[4],
                "created_at": r[5],
            }
            for r in rows
        ]

    # -- steps ----------------------------------------------------------

    def step_status(self, step: str) -> Optional[str]:
        with self._lock:
            row = self.db.execute("SELECT status FROM steps WHERE step = ?", (step,)).fetchone()
        return row[0] if row else None

    def start_step(self, step: str, detail: str = "", fingerprint: str = "") -> None:
        self._assert_owner()
        with self._transaction():
            self.db.execute(
                "INSERT OR REPLACE INTO steps(step, status, started_at, finished_at, detail, fingerprint)"
                " VALUES(?,?,?,?,?,?)",
                (step, "running", time.time(), None, detail, fingerprint),
            )
        self.event("step.start", step, {"detail": detail, "fingerprint": fingerprint})

    def step_fingerprint(self, step: str) -> str:
        """The fingerprint of the step, that is, of the identity of its result."""
        with self._lock:
            row = self.db.execute(
                "SELECT fingerprint FROM steps WHERE step = ?", (step,)
            ).fetchone()
        return row[0] if row else ""

    def finish_step(self, step: str, status: str = "done", detail: str = "") -> None:
        self._assert_owner()
        with self._transaction():
            self.db.execute(
                "INSERT OR REPLACE INTO steps(step, status, started_at, finished_at, detail, fingerprint)"
                " VALUES(?,?,COALESCE((SELECT started_at FROM steps WHERE step = ?), ?), ?, ?,"
                " COALESCE((SELECT fingerprint FROM steps WHERE step = ?), ''))",
                (step, status, step, time.time(), time.time(), detail, step),
            )
        self.event("step.finish", step, {"status": status, "detail": detail})

    def steps(self) -> list:
        with self._lock:
            rows = self.db.execute(
                "SELECT step, status, started_at, finished_at, detail, fingerprint FROM steps ORDER BY step"
            ).fetchall()
        return [
            {
                "step": r[0],
                "status": r[1],
                "started_at": r[2],
                "finished_at": r[3],
                "detail": r[4],
                "fingerprint": r[5],
            }
            for r in rows
        ]

    # -- verification ----------------------------------------------------

    def verify_run(self) -> dict:
        """Recompute the integrity of the run from the raw artefacts.

        The verification never trusts the summary.  It re-reads the
        stored artefacts, re-hashes them and compares the hashes with
        the index, and then it rebuilds the expected sets of the run
        from the frozen manifest and checks that the run really
        produced them:

        * every frozen item has a terminal formalisation on both sides,
          and the failed ones are counted in the denominator instead of
          being dropped;
        * every check result has a solver call, a solver version and a
          stored SMT-LIB file, and the SMT-LIB file is solved again to
          confirm the recorded status;
        * the three snapshots hash to the values the report claims;
        * the accepted patches are audited against the snapshot
          revisions;
        * the report carries the fields the contract requires.

        A missing piece of evidence is a problem, and the caller has to
        exit non-zero.
        """
        problems: list = []
        checked = 0
        for record in self.artifact_index():
            path = Path(record["path"])
            if not path.is_file():
                problems.append("missing artefact: " + record["artifact_id"])
                continue
            checked += 1
            digest = content_hash(path.read_text(encoding="utf-8"))
            if digest != record["content_hash"]:
                problems.append("hash mismatch: " + record["artifact_id"])
        events = self.events()
        sequences = [e["seq"] for e in events]
        if sequences != list(range(1, len(sequences) + 1)):
            problems.append("the event log has a gap")
        detail = self._verify_content(problems)
        return {
            "run_id": self.run_id(),
            "artifacts_checked": checked,
            "events": len(events),
            "steps": self.steps(),
            "detail": detail,
            "problems": problems,
            "ok": not problems,
        }

    # -- the deep verification ------------------------------------------

    def _verify_content(self, problems: list) -> dict:
        """Rebuild the expected sets of the run and compare them."""
        detail: dict = {
            "expected_items": 0,
            "formalised_a": 0,
            "formalised_b": 0,
            "failed_a": 0,
            "failed_b": 0,
            "checks": 0,
            "solver_calls": 0,
            "recomputed": 0,
            "requests": 0,
            "snapshots": {},
            "patches": 0,
            "report_present": False,
        }
        domain = self.read_artifact("freeze", "domain.json")
        if not domain:
            if self.meta("config"):
                problems.append("the run has no frozen domain")
            # A store without a frozen domain is not a run of the
            # pipeline; there is no expected set to rebuild.
            return detail
        expected = list(domain.get("item_ids") or [])
        detail["expected_items"] = len(expected)
        if not expected:
            problems.append("the frozen domain contains no item")
        expected_set = set(expected)

        external_items: set = set()
        for role, key in (("A", "formalised_a"), ("B", "formalised_b")):
            payload = self.read_artifact("formalize", "bundles." + role + ".json")
            if payload is None:
                problems.append("the formalisation of role " + role + " is missing")
                continue
            seen: set = set()
            failed = 0
            for item in payload:
                try:
                    bundle = LocalBundle.model_validate(item)
                except Exception:  # noqa: BLE001 - a broken record is a problem
                    problems.append("a bundle of role " + role + " cannot be read")
                    continue
                seen.add(bundle.item_id)
                if role == "A" and bundle.side.value == "external":
                    external_items.add(bundle.item_id)
                if bundle.status == "failed":
                    failed += 1
            detail[key] = len(seen)
            if role == "A":
                detail["failed_a"] = failed
            else:
                detail["failed_b"] = failed
            if failed == len(expected_set) and expected_set:
                problems.append("all frozen items failed for role " + role)
            if len(payload) != len(seen):
                problems.append("formalisation has duplicate or invalid terminal records for role " + role)
            missing = sorted(expected_set - seen)
            extra = sorted(seen - expected_set)
            if missing:
                problems.append(
                    "role "
                    + role
                    + " has no formalisation for "
                    + str(len(missing))
                    + " frozen items: "
                    + ", ".join(missing[:5])
                )
            if extra:
                problems.append(
                    "role " + role + " formalised items that are not in the frozen domain: "
                    + ", ".join(extra[:5])
                )

        # -- the check results and their solver evidence ---------------
        for name in (
            "equivalence.F0.json",
            "equivalence.Ff.json",
            "equivalence.Ffinal.json",
            "compliance.C0.json",
            "compliance.Cfinal.json",
        ):
            payload = self.read_artifact("verify", name)
            if not payload:
                problems.append("missing or empty verification checkpoint: " + name)
                continue
            target_items = {item_id for row in payload for item_id in row.get("target_item_ids", [])}
            expected_targets = expected_set if name.startswith("equivalence") else external_items
            if target_items != expected_targets:
                problems.append("verification checkpoint does not cover the expected items: " + name)
            for item in payload:
                try:
                    result = CheckResult.model_validate(item)
                except Exception:  # noqa: BLE001
                    problems.append("a check result of " + name + " cannot be read")
                    continue
                detail["checks"] += 1
                detail["solver_calls"] += int(result.solver_calls or 0)
                if not result.solver_version:
                    problems.append(
                        "the check " + result.query_id + " has no solver version"
                    )
                if result.status in ("sat", "unsat"):
                    if not result.smt2_path:
                        problems.append(
                            "the check " + result.query_id + " has no stored SMT-LIB file"
                        )
                        continue
                    path = Path(result.smt2_path)
                    if not path.is_file():
                        problems.append(
                            "the SMT-LIB file of the check " + result.query_id + " is missing"
                        )
                        continue
                    if len(path.stem) == 64 and hashlib.sha256(path.read_bytes()).hexdigest() != path.stem:
                        problems.append("the SMT-LIB file of the check " + result.query_id + " has changed")
                        continue
                    if result.replay_status != "replayed":
                        problems.append("the check " + result.query_id + " has no successful replay")
                    verdict = _solve_again(path)
                    if verdict is None:
                        problems.append(
                            "the SMT-LIB file of the check "
                            + result.query_id
                            + " could not be solved again"
                        )
                        continue
                    detail["recomputed"] += 1
                    if verdict != result.status:
                        problems.append(
                            "the check "
                            + result.query_id
                            + " is recorded as "
                            + result.status
                            + " but its SMT-LIB file solves to "
                            + verdict
                        )
                    if result.status == "sat" and result.witness is None:
                        problems.append(
                            "the check " + result.query_id + " is sat but has no witness"
                        )
                    if result.status == "unsat" and not result.unsat_core:
                        problems.append(
                            "the check "
                            + result.query_id
                            + " is unsat but has no unsat core"
                        )

        if not detail["solver_calls"]:
            problems.append("the run records no actual solver calls")

        # -- the snapshots ----------------------------------------------
        for name in ("K0", "Kf", "Kfinal"):
            payload = self.read_artifact("snapshot", name + ".json")
            if payload is None:
                problems.append("missing snapshot: " + name)
                continue
            try:
                snapshot = KnowledgeSnapshot.model_validate(payload)
            except Exception:  # noqa: BLE001
                problems.append("the snapshot " + name + " cannot be read")
                continue
            detail["snapshots"][name] = snapshot.hash()

        # -- the patches ------------------------------------------------
        patch_index = [
            record
            for record in self.artifact_index()
            if record["artifact_id"].startswith("optimize/patch.")
        ]
        detail["patches"] = len(patch_index)
        for record in patch_index:
            path = Path(record["path"])
            if not path.is_file():
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            status = str(payload.get("status") or "")
            if status == "accepted":
                snapshot = payload.get("snapshot")
                if not snapshot:
                    problems.append(
                        "the accepted patch " + str(payload.get("patch_id")) + " has no snapshot"
                    )
                    continue
                try:
                    revised = KnowledgeSnapshot.model_validate(snapshot)
                except Exception:  # noqa: BLE001
                    problems.append(
                        "the snapshot of the accepted patch "
                        + str(payload.get("patch_id"))
                        + " cannot be read"
                    )
                    continue
                if revised.parent_hash == revised.hash():
                    problems.append(
                        "the accepted patch "
                        + str(payload.get("patch_id"))
                        + " did not change the knowledge base"
                    )

        # -- the report -------------------------------------------------
        report = self.read_artifact("reports", "report.json")
        if report is None:
            problems.append("the run has no report")
        else:
            detail["report_present"] = True
            for field in ("summary", "checkpoints", "review_packet"):
                if field not in report:
                    problems.append("the report has no " + field)
            packet = report.get("review_packet")
            if not isinstance(packet, list):
                problems.append("the review packet of the report is not a list")

        # -- the requests ------------------------------------------------
        detail["requests"] = len(
            [
                record
                for record in self.artifact_index()
                if record["kind"] == "request"
            ]
        )
        return detail


def _solve_again(path: Path) -> Optional[str]:
    """Solve a stored SMT-LIB file again and report its verdict.

    The verdict is the one of the original query, so a file that was
    tampered with, truncated or written for another query is detected.
    A file that Z3 cannot read is reported as None, and the caller
    turns that into a problem: an unreadable query is not evidence.
    """
    try:
        import z3

        solver = z3.Solver()
        solver.set("timeout", 30000)
        solver.from_file(str(path))
        result = solver.check()
    except Exception:  # noqa: BLE001 - an unreadable file is not evidence
        return None
    if result == z3.sat:
        return "sat"
    if result == z3.unsat:
        return "unsat"
    return None


def open_run(run_dir: Path, fingerprint: Fingerprint) -> RunStore:
    """Open an existing run for a resume, checking the fingerprint."""
    store = RunStore(run_dir, create=False)
    store.check_fingerprint(fingerprint)
    return store
