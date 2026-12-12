"""V2: the only command line entry point.

    inventory   -- what exists in the extraction root
    freeze      -- the frozen domain: the documents, the items, the hashes
    run         -- the whole pipeline, one run directory
    resume      -- continue a run at the first stage that is not reusable
    report      -- the report and the review package of a finished run
    verify-run  -- recompute the integrity of a run from its raw artefacts

Every command has an explicit exit code.  A run that completed is not a
run whose business effect is good: the exit code of run says that the
pipeline executed, the report says what it found.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import typer

from .config import RunConfig
from .core.records import content_hash
from .io.corpus import CorpusReader, freeze_corpus
from .io.run_store import Fingerprint, RunStore, utc_run_id

app = typer.Typer(add_completion=False, help="Policy-Comparison V2 pipeline")


def _source_state() -> dict:
    """The identity of the source tree: the commit and the content diff.

    The identity of a run contains the content of the change, not only
    the names of the changed files: a file whose content changed and a
    file that was only renamed have to be two different identities.
    An untracked file is therefore read and hashed, because git does not
    report its content in the diff.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30
        ).stdout.strip()
        diff = subprocess.run(
            ["git", "diff", "HEAD"], capture_output=True, text=True, timeout=60
        ).stdout
        porcelain = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all", "-z"],
            capture_output=True, text=True, timeout=30, check=True
        ).stdout
        parts = [diff]
        status_records = [row for row in porcelain.split("\0") if row]
        untracked = 0
        for row in status_records:
            parts.append(row)
            if row.startswith("?? "):
                untracked += 1
                path = Path(row[3:])
                parts.append(hashlib.sha256(path.read_bytes()).hexdigest())
        return {
            "source_commit": commit,
            "dirty_diff_hash": content_hash(chr(10).join(parts)),
            "dirty_files": len(status_records),
            "untracked_files": untracked,
        }
    except Exception as exc:  # noqa: BLE001 - the provenance is best effort
        return {
            "source_commit": "unknown",
            "dirty_diff_hash": "",
            "dirty_files": 0,
            "untracked_files": 0,
        }


def _fingerprint(config: RunConfig) -> Fingerprint:
    from .formalize.prompts import prompt_hash
    from .canonicalize.judge import JUDGE_PROMPT_VERSION, REPRESENTATIVE_PROMPT_VERSION
    from .canonicalize.embedding import encoder_identity

    state = _source_state()
    return Fingerprint(
        source_commit=state["source_commit"],
        dirty_diff_hash=state["dirty_diff_hash"],
        input_manifest_hash="",
        config_hash=content_hash(config.model_dump(mode="json")),
        model_ids=(config.role_a.model_name, config.role_b.model_name, config.judge.model_name),
        prompt_hashes=(prompt_hash(), REPRESENTATIVE_PROMPT_VERSION if config.encoder.backend == "global" else JUDGE_PROMPT_VERSION),
        schema_version="pc-logic/2.1",
        encoder=encoder_identity(config.encoder),
        split=config.name,
    )


@app.command()
def inventory(
    data_root: str = typer.Option("data/第二轮-智网/解析与抽取结果", help="the extraction root"),
    out: Optional[str] = typer.Option(None, help="write the inventory to this file"),
) -> None:
    """Read every document of the extraction root and report what exists."""
    reader = CorpusReader(Path(data_root))
    records = [record.to_dict() for record in reader.inventory()]
    total = sum(record["item_count"] for record in records)
    payload = {
        "data_root": str(data_root),
        "documents": len(records),
        "items": total,
        "records": records,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if out:
        Path(out).write_text(text, encoding="utf-8")
    typer.echo(json.dumps({"documents": len(records), "items": total}, ensure_ascii=False))
    raise typer.Exit(0)


@app.command()
def freeze(
    config: str = typer.Option(..., help="the run configuration"),
    data_root: str = typer.Option(None, help="the extraction root"),
    out: str = typer.Option(..., help="the manifest file to write"),
) -> None:
    """Freeze the domain: the documents, the item ids and their hashes."""
    run_config = RunConfig.from_yaml(Path(config))
    root = Path(data_root or run_config.data_root)
    reader = CorpusReader(root)
    domain = freeze_corpus(
        reader,
        include_doc_ids=run_config.domain.include_doc_ids,
        reasons=run_config.domain.reasons,
        context_doc_ids=run_config.domain.context_doc_ids,
        title=run_config.domain.title,
        domain_id=run_config.name,
        include_item_ids=run_config.domain.include_item_ids,
        item_reasons=run_config.domain.item_reasons,
    )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(
        json.dumps(domain.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    typer.echo(
        json.dumps(
            {
                "n_total": domain.n_total,
                "n_internal": domain.n_internal,
                "n_external": domain.n_external,
                "manifest_hash": domain.manifest_hash,
            },
            ensure_ascii=False,
        )
    )
    raise typer.Exit(0)


@app.command()
def run(
    config: str = typer.Option(..., help="the run configuration"),
    data_root: str = typer.Option(None, help="the extraction root"),
    run_root: str = typer.Option(None, help="where the run directories live"),
    stages: Optional[List[str]] = typer.Option(None, help="run only these stages"),
    manifest: Optional[str] = typer.Option(None, help="a frozen manifest to reuse"),
) -> None:
    """Run the whole pipeline into a new, immutable run directory."""
    from .pipeline import Pipeline

    run_config = RunConfig.from_yaml(Path(config))
    root = Path(data_root or run_config.data_root)
    base = Path(run_root or run_config.run_root)
    run_id = utc_run_id(run_config.name)
    run_dir = base / run_id
    expected = None
    if manifest:
        expected = json.loads(Path(manifest).read_text(encoding="utf-8"))
        if not expected.get("manifest_hash") or not expected.get("item_hashes"):
            raise typer.BadParameter("a frozen manifest must include its hash and per-item hashes")
    fingerprint = _fingerprint(run_config)
    store = RunStore(run_dir, fingerprint=fingerprint, run_id=run_id)
    if expected is not None:
        store.write_artifact("manifest", "expected-domain.json", expected)
    store.set_meta("config", json.dumps(run_config.model_dump(mode="json"), ensure_ascii=False))
    store.set_meta("data_root", str(root))
    store.write_artifact(
        "manifest",
        "run.json",
        {
            "run_id": run_id,
            "created_at": run_config.name,
            "config": run_config.model_dump(mode="json"),
            "fingerprint": fingerprint.to_dict(),
            "source": _source_state(),
            "manifest": manifest,
        },
    )
    pipeline = Pipeline(run_config, store, data_root=root)
    result = pipeline.run(stages=stages)
    typer.echo(json.dumps(result, ensure_ascii=False))
    # A blocked stage is not a successful run: the exit code says that
    # the pipeline executed, and the status says whether it could.
    raise typer.Exit(0 if result.get("status") != "blocked" else 3)


@app.command()
def resume(
    run_dir: str = typer.Option(..., help="the run directory to continue"),
    config: str = typer.Option(None, help="the run configuration"),
    stages: Optional[List[str]] = typer.Option(None, help="run only these stages"),
) -> None:
    """Continue a run at the first stage whose result is not reusable."""
    from .pipeline import Pipeline

    directory = Path(run_dir)
    store = RunStore(directory, create=False)
    run_config = (
        RunConfig.from_yaml(Path(config))
        if config
        else RunConfig.model_validate(json.loads(store.meta("config", "{}")))
    )
    fingerprint = _fingerprint(run_config)
    # The manifest hash of the frozen input is part of the identity of
    # the run: the resume has to use the very same input.
    fingerprint.input_manifest_hash = store.meta("manifest_hash")
    store.check_fingerprint(fingerprint)
    pipeline = Pipeline(
        run_config, store, data_root=Path(store.meta("data_root") or run_config.data_root)
    )
    result = pipeline.run(stages=stages)
    typer.echo(json.dumps(result, ensure_ascii=False))
    raise typer.Exit(0 if result.get("status") != "blocked" else 3)


@app.command()
def report(
    run_dir: str = typer.Option(..., help="the run directory"),
    out: Optional[str] = typer.Option(None, help="write the report to this file"),
) -> None:
    """Print the summary of a finished run."""
    directory = Path(run_dir)
    store = RunStore(directory, create=False)
    payload = store.read_artifact("reports", "report.json")
    if payload is None:
        typer.echo(json.dumps({"error": "the run has no report"}, ensure_ascii=False))
        raise typer.Exit(2)
    summary = payload.get("summary", {})
    if out:
        Path(out).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))
    raise typer.Exit(0)


@app.command()
def verify_run(
    run_dir: str = typer.Option(..., help="the run directory"),
) -> None:
    """Recompute the integrity of a run from its raw artefacts.

    The verification never trusts the summary: it re-reads the stored
    artefacts, re-hashes them and compares the hashes with the index.
    """
    directory = Path(run_dir)
    store = RunStore(directory, create=False)
    result = store.verify_run()
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    raise typer.Exit(0 if result["ok"] else 3)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
