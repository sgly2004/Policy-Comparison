"""V2 run configuration.

One configuration file drives the whole pipeline: configs/v2-procurement.yaml.
Everything that can change a result is in here, and the hash of the
configuration is part of the run fingerprint, so a run can never be resumed
with a different configuration.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class ModelSettings(BaseModel):
    """The model of one role.

    The roles are separate on purpose.  Issue #11 requires the second
    formalisation to be an independent one; using a different model for
    role B is the strongest form of that independence and it is recorded
    in the manifest.
    """

    model_config = ConfigDict(frozen=True)

    provider: str = "glm"
    model_name: str = "glm-pro"
    temperature: float = 0.0
    timeout: float = 240.0
    attempts: int = 3
    max_tokens: Optional[int] = None


class EncoderSettings(BaseModel):
    """The real semantic encoder and the lexical channel."""

    model_config = ConfigDict(frozen=True)

    backend: Literal["global", "legacy_bge"] = "global"
    model_path: str = ""
    vector_cache: str = ""
    device: str = "cuda:0"
    query_prefix: str = ""
    embedding_batch: int = Field(default=32, gt=0)
    endpoint: str = ""
    #: the candidate pool size of one remote call
    max_pool: int = 400
    #: the number of queries of one remote call
    max_queries: int = Field(default=64, gt=0)
    #: the top k candidates kept per local symbol
    top_k: int = Field(default=16, gt=0)
    #: the number of symbols of one cluster that the judge may see
    cluster_size: int = 128
    timeout: float = 240.0


class SolverSettings(BaseModel):
    """The single Z3 backend."""

    model_config = ConfigDict(frozen=True)

    timeout_ms: int = 10000
    keep_smt2: bool = True
    #: the finite domains that the model is allowed to use
    entity_domains: dict = Field(default_factory=dict)
    numeric_bounds: dict = Field(default_factory=dict)


class OptimizerSettings(BaseModel):
    """The budget of the two optimisation loops."""

    model_config = ConfigDict(frozen=True)

    max_rounds_per_phase: int = 3
    max_issue_batches: int = 200
    batch_size: int = 12
    #: the number of candidate interpretations one pending semantic may carry
    max_candidates_per_pending: int = 3
    #: the number of joint combinations the sensitivity analysis may test
    max_joint_combinations: int = 2
    sensitivity_budget: int = 60
    #: the number of evidence snippets one investigation may retrieve
    evidence_snippets: int = 12


class DomainSettings(BaseModel):
    """The frozen domain.

    The document selection is explicit: every document is either included
    with a reason or excluded with a reason.  A document is never selected
    by a keyword filter at run time.
    """

    model_config = ConfigDict(frozen=True)

    title: str = ""
    #: the document ids that are formalised and verified
    include_doc_ids: tuple[str, ...] = ()
    #: the documents that are only used as context
    context_doc_ids: tuple[str, ...] = ()
    #: the human readable reason of every inclusion and exclusion
    reasons: dict = Field(default_factory=dict)
    #: the maximum number of items, 0 means no limit
    max_items: int = 0
    #: the exact items of the development preflight.  The selection is
    #: explicit: an item is never chosen by a keyword filter at run
    #: time, and the reason of every selected item is recorded.
    include_item_ids: tuple[str, ...] = ()
    #: the human readable reason of every selected item
    item_reasons: dict = Field(default_factory=dict)

    @field_validator("reasons", "item_reasons", mode="before")
    @classmethod
    def _string_keys(cls, value: Any) -> Any:
        """The identifiers of a document are text, never a number.

        A configuration that writes a document id without quotes makes
        YAML read it as a number, and the manifest would carry a mixed
        key set that cannot be serialised.  The keys are therefore
        always text.
        """
        if isinstance(value, dict):
            return {str(key): item for key, item in value.items()}
        return value


class RunConfig(BaseModel):
    """The configuration of one run."""

    model_config = ConfigDict(frozen=True)

    name: str = "v2-procurement"
    data_root: str = "data/第二轮-智网/解析与抽取结果"
    run_root: str = "artifacts/local/runs"
    #: the role A formalisation
    role_a: ModelSettings = Field(default_factory=ModelSettings)
    #: the role B formalisation; a different provider by default
    role_b: ModelSettings = Field(
        default_factory=lambda: ModelSettings(provider="deepseek", model_name="deepseek")
    )
    #: the judge of M2 and the diagnostics of M4
    judge: ModelSettings = Field(
        default_factory=lambda: ModelSettings(provider="deepseek", model_name="deepseek")
    )
    encoder: EncoderSettings = Field(default_factory=EncoderSettings)
    solver: SolverSettings = Field(default_factory=SolverSettings)
    optimizer: OptimizerSettings = Field(default_factory=OptimizerSettings)
    domain: DomainSettings = Field(default_factory=DomainSettings)
    #: the number of parallel model calls
    concurrency: int = 8
    #: The directory of the raw model responses.  When it is empty every
    #: run has its own cache and nothing is shared.  When it is set, the
    #: responses are shared by every run, keyed by the full request
    #: identity: a new run that changes the code reuses the raw answers
    #: of the old run, and every reuse is marked as a replay.  The
    #: compiled rules, the normalisation, the solving and the report are
    #: always recomputed.
    cache_root: str = ""
    #: the maximum number of items of the development preflight
    preflight_items: int = 16
    notes: str = ""

    # -- loading ---------------------------------------------------------

    @classmethod
    def from_yaml(cls, path: Path) -> "RunConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data or {})

    def to_yaml(self, path: Path) -> None:
        Path(path).write_text(
            yaml.safe_dump(self.model_dump(mode="json"), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    def fingerprint_payload(self) -> dict:
        return self.model_dump(mode="json")
