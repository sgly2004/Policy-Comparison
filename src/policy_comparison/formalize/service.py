"""V2 M1: the formalisation service.

    Formalizer.formalize(clause, role, registry_hint=None) -> LocalBundle

One normal call per clause.  The role decides what the model may see:

* role A -- no registry hint.  The model invents its own local concepts.
* role B -- a hint with the shared concept names and their types, but
  never the rules of role A, never the conclusions of an earlier run and
  never a business label.  The model may propose new concepts.

A structurally invalid answer is repaired with a second call that carries
the error message; every attempt is recorded.  When the repair also fails,
the clause is marked partial or failed -- it is never silently accepted
and never silently dropped.
"""
from __future__ import annotations

import time
from typing import Any, Optional, Sequence

from ..core.records import LocalBundle
from ..core.source import AtomicClause
from ..io.clients import GatewayUnavailable, LLMClient
from .compiler import compile_bundle
from .prompts import (
    FORMALIZER_PROMPT_VERSION,
    build_messages,
    build_repair_messages,
    prompt_hash,
)
from .schema import LOCAL_SCHEMA_VERSION


class Formalizer:
    """The M1 entry point."""

    def __init__(
        self,
        client: LLMClient,
        *,
        max_attempts: int = 4,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        store: Any = None,
        role: str = "A",
    ) -> None:
        self.client = client
        if model_name is not None:
            self.client.model_name = model_name
        self.temperature = temperature if temperature is not None else getattr(client, "temperature", 0.0)
        self.max_attempts = max_attempts
        self.store = store
        self.role = role
        self.attempts: list = []
        self.usage: list = []

    # -- public ---------------------------------------------------------

    def formalize(
        self,
        clause: AtomicClause,
        *,
        role: str = "A",
        registry_hint: Optional[Sequence[dict]] = None,
        context_lines: Sequence[str] = (),
    ) -> LocalBundle:
        """Formalise one clause into a LocalBundle."""
        started = time.perf_counter()
        context = list(context_lines)
        if registry_hint:
            context = context + _hint_lines(registry_hint)
        request_settings = {"model": self.client.model, "temperature": self.temperature}
        errors: list = []
        bundle: Optional[LocalBundle] = None
        attempt_records: list = []
        for attempt in range(1, self.max_attempts + 1):
            if attempt == 1:
                messages = build_messages(clause, context)
            else:
                messages = build_repair_messages(clause, context, errors)
            try:
                result = self.client.chat(
                    messages,
                    temperature=self.temperature,
                    schema=LOCAL_SCHEMA_VERSION,
                    subject=clause.item_id + "." + role,
                )
            except GatewayUnavailable as exc:
                attempt_records.append({**request_settings, "attempt": attempt, "error": str(exc)})
                if self.store is not None:
                    self.store.event(
                        "formalize.error",
                        clause.item_id + "." + role,
                        {**request_settings, "attempt": attempt, "error": str(exc)},
                    )
                errors = [str(exc)]
                break
            parsed = result.get("parsed")
            if isinstance(parsed, dict):
                bundle, errors = compile_bundle(clause, parsed, role=role)
            else:
                errors = ["the answer is not a JSON object"]
            attempt_records.append(
                {
                    **request_settings,
                    "attempt": attempt,
                    "errors": errors,
                    "replayed": result.get("replayed", False),
                    "identity": result.get("identity", ""),
                    "usage": result.get("usage", {}),
                }
            )
            if not errors:
                break
        elapsed = (time.perf_counter() - started) * 1000.0
        if bundle is None:
            bundle = LocalBundle(
                item_id=clause.item_id,
                side=clause.side,
                role=role,
                status="failed",
                concepts=(),
                rules=(),
                unresolved=tuple(errors[:20]) or ("the formalisation call did not produce an answer",),
                source_hash=clause.content_hash,
                model=self.client.model,
                prompt_hash=prompt_hash(),
                attempts=len(attempt_records),
                error="; ".join(errors[:5]),
                elapsed_ms=elapsed,
            )
        elif errors:
            bundle = bundle.model_copy(update={
                "status": "partial" if bundle.status == "complete" else bundle.status,
                "unresolved": tuple(dict.fromkeys((*bundle.unresolved, *errors[:20]))),
                "error": "; ".join(errors[:5]),
            })
        bundle = bundle.model_copy(update={
            "attempts": len(attempt_records),
            "elapsed_ms": elapsed,
            "model": self.client.model,
            "prompt_hash": prompt_hash(),
            "usage": {
                **request_settings,
                "attempts": len(attempt_records),
                "max_attempts": self.max_attempts,
                "prompt_hash": prompt_hash(),
                "request_identities": [record["identity"] for record in attempt_records if record.get("identity")],
            },
        })
        self.attempts.append({"item_id": clause.item_id, "role": role, "attempts": attempt_records})
        if self.store is not None:
            # The bundle and its attempts are written exactly once, here.
            # The pipeline does not write them again: a second write with
            # the same artefact id would look like a supersession and
            # would hide the first one.
            self.store.write_artifact(
                "formalize",
                clause.item_id + "." + role + ".json",
                {
                    "item_id": clause.item_id,
                    "role": role,
                    "status": bundle.status,
                    "attempts": attempt_records,
                    "bundle": bundle.model_dump(mode="json"),
                },
            )
        return bundle

    def prompt_version(self) -> str:
        return FORMALIZER_PROMPT_VERSION

    def prompt_fingerprint(self) -> str:
        return prompt_hash()

    def schema_fingerprint(self) -> str:
        return LOCAL_SCHEMA_VERSION


def _hint_lines(hint: Sequence[dict]) -> list:
    """The registry hint for role B.

    The hint contains the shared concept names, their kinds and their
    types.  It never contains the rules of the other role, a conclusion or
    a business label.
    """
    lines = ["", "共享概念库（可以绑定到这些概念，也可以提出新概念）："]
    for entry in hint:
        name = str(entry.get("name") or "")
        kind = str(entry.get("kind") or "")
        definition = str(entry.get("definition") or "")
        if not name:
            continue
        lines.append(
            "- "
            + name
            + " ("
            + kind
            + (", " + str(entry["returns"]) if entry.get("returns") else "")
            + (": " + definition if definition else "")
            + ")"
        )
    return lines
