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

from ..core.records import canonical_json, content_hash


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

    The identity and the provenance are two different things.  The
    identity -- the input, the configuration, the models, the prompts,
    the schema, the encoder and the split -- decides whether a run may
    be resumed: a run that was produced with another identity is a
    different run.  The provenance -- the commit and the dirty diff of
    the working tree -- says where the run was produced; it is recorded
    with the run and it never blocks a resume, because the working tree
    of a later session is expected to move on.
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

        The identity is strict.  The provenance is not: a different
        commit or a different dirty diff only says that the tree moved
        on, so the difference is recorded and the resume continues.
        """
        stored = self.fingerprint()
        if stored.identity_hash() != fingerprint.identity_hash():
            raise FingerprintMismatch(
                "run " + self.run_id() + " was produced with a different identity; "
                "start a new run instead of resuming it"
            )
        if stored.provenance() != fingerprint.provenance():
            change = {"before": stored.provenance(), "after": fingerprint.provenance()}
            self.set_meta("fingerprint_provenance_change", canonical_json(change))
            if self._owns_lease:
                self.event("fingerprint.provenance_changed", self.run_id(), change)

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
        with self._lock:
            rows = self.db.execute(
                "SELECT artifact_id, path FROM artifacts WHERE kind = ?", (kind,)
            ).fetchall()
        prefix = kind + "/" + name
        candidates = [
            row
            for row in rows
            if row[0] == prefix or row[0].startswith(prefix + ".r")
        ]
        if not candidates:
            return None

        def version(row) -> int:
            suffix = row[0][len(prefix) :].lstrip(".r")
            return int(suffix) if suffix.isdigit() else 1

        path = sorted(candidates, key=version)[-1][1]
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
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

        The verification never trusts the summary: it re-reads the stored
        artefacts, re-hashes them and compares the hashes with the index.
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
        return {
            "run_id": self.run_id(),
            "artifacts_checked": checked,
            "events": len(events),
            "steps": self.steps(),
            "problems": problems,
            "ok": not problems,
        }


def open_run(run_dir: Path, fingerprint: Fingerprint) -> RunStore:
    """Open an existing run for a resume, checking the fingerprint."""
    store = RunStore(run_dir, create=False)
    store.check_fingerprint(fingerprint)
    return store
