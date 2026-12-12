"""Local Qwen3 vectors for the existing M2 candidate generator."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
import time
from functools import cached_property
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from ..core.records import content_hash
from ..io.clients import SemanticServiceUnavailable

BACKEND = "qwen3-global-v2"


def model_path(settings) -> Path:
    name = settings.model_path or os.environ.get("POLICY_QWEN_MODEL_PATH")
    if not name:
        raise SemanticServiceUnavailable("set encoder.model_path or POLICY_QWEN_MODEL_PATH to local Qwen3 weights")
    path = Path(name).resolve()
    if not path.is_dir() or not (path / "config.json").is_file():
        raise SemanticServiceUnavailable(f"local Qwen3 model is missing: {path}")
    return path


def encoder_identity(settings) -> str:
    if settings.backend == "legacy_bge":
        return "legacy-qwen3-bge-v1"
    path = model_path(settings)
    files = sorted(
        p for p in path.rglob("*")
        if ".cache" not in p.relative_to(path).parts and p.is_file()
        and (p.suffix in {".json", ".safetensors", ".bin", ".model", ".tiktoken", ".txt"})
    )
    if not any(p.suffix in {".safetensors", ".bin"} for p in files):
        raise SemanticServiceUnavailable(f"local Qwen3 weights are missing: {path}")
    hashes = {}
    for p in files:
        with p.open("rb") as stream:
            hashes[str(p.relative_to(path))] = hashlib.file_digest(stream, "sha256").hexdigest()
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for dependency in ("torch", "transformers", "tokenizers", "numpy"):
        try:
            versions[dependency] = version(dependency)
        except PackageNotFoundError:
            versions[dependency] = "unavailable"
    return content_hash({
        "backend": BACKEND, "files": hashes, "libraries": versions,
        "device": settings.device, "precision": "float32" if settings.device == "cpu" else "float16",
        "batch_size": settings.embedding_batch, "max_length": 512, "query_prefix": settings.query_prefix,
    })


class GlobalEmbedding:
    """One resident model, exact blocked cosine search and content-addressed local vectors."""

    def __init__(self, settings, cache_root: Path, identity: str) -> None:
        self.settings = settings
        self.cache_root = Path(cache_root) / identity
        self.identity = identity
        self._loaded = None
        self.metrics: dict = {}

    def available(self) -> bool:
        return model_path(self.settings).is_dir()

    def _encode(self, texts: list[str]) -> np.ndarray:
        started = time.perf_counter()
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            if self._loaded is None:
                path = model_path(self.settings)
                device = torch.device(self.settings.device)
                dtype = torch.float32 if device.type == "cpu" else torch.float16
                tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
                model = AutoModel.from_pretrained(path, local_files_only=True, torch_dtype=dtype).to(device).eval()
                self._loaded = tokenizer, model
                self.metrics["model_init_s"] += time.perf_counter() - started
            tokenizer, model = self._loaded
            started = time.perf_counter()
            parts = []
            with torch.inference_mode():
                for start in range(0, len(texts), self.settings.embedding_batch):
                    tok = tokenizer(texts[start:start + self.settings.embedding_batch],
                                    max_length=512, padding=True, truncation=True,
                                    return_tensors="pt").to(model.device)
                    last = model(**tok).last_hidden_state[:, -1]
                    parts.append(torch.nn.functional.normalize(last.float(), dim=-1).cpu().numpy())
            self.metrics["cold_encode_s"] += time.perf_counter() - started
            return np.concatenate(parts).astype(np.float32, copy=False)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise SemanticServiceUnavailable(f"local Qwen3 failed: {type(exc).__name__}: {exc}") from exc

    @cached_property
    def dimensions(self) -> int:
        try:
            size = json.loads((model_path(self.settings) / "config.json").read_bytes())["hidden_size"]
            if type(size) is not int or size < 1:
                raise ValueError("hidden_size must be a positive integer")
            return size
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise SemanticServiceUnavailable("cannot verify Qwen3 vector dimensions") from exc

    def _vector_digest(self, text_hash: str, vector: np.ndarray) -> str:
        checksum = hashlib.sha256()
        checksum.update(self.identity.encode())
        checksum.update(text_hash.encode())
        checksum.update(vector.tobytes())
        return checksum.hexdigest()

    def _vectors(self, texts: list[str]) -> np.ndarray:
        # Serialize read/miss/encode/publish across processes sharing this
        # encoder cache, so a cold miss cannot be encoded twice.
        self.cache_root.mkdir(parents=True, exist_ok=True)
        with (self.cache_root / ".vectors.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._verified_vectors(texts)

    def _verified_vectors(self, texts: list[str]) -> np.ndarray:
        started = time.perf_counter()
        dimensions = self.dimensions
        keys = [content_hash(text) for text in texts]
        paths = [self.cache_root / (key + ".npz") for key in keys]
        vectors = {}
        for i, path in enumerate(paths):
            if not path.is_file():
                continue
            try:
                with np.load(path, allow_pickle=False) as cached:
                    vector = cached["vector"]
                    digest = cached["digest"].item()
                if (vector.dtype != np.float32 or vector.shape != (dimensions,)
                    or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector), 1, atol=0.001)
                    or digest != self._vector_digest(keys[i], vector)):
                    raise ValueError("vector identity, shape, or normalization mismatch")
            except (OSError, ValueError, KeyError, EOFError, BadZipFile) as exc:
                raise SemanticServiceUnavailable(f"invalid cached vector: {path.name}") from exc
            vectors[i] = vector
        self.metrics["cache_read_s"] += time.perf_counter() - started
        self.metrics["cached_vectors"] += len(vectors)
        missing = [i for i in range(len(paths)) if i not in vectors]
        if missing:
            encoded = self._encode([texts[i] for i in missing])
            if (encoded.dtype != np.float32 or encoded.shape != (len(missing), dimensions)
                or not np.isfinite(encoded).all()
                or not np.allclose(np.linalg.norm(encoded, axis=1), 1.0, atol=0.001)):
                raise SemanticServiceUnavailable("Qwen3 returned invalid normalized vectors")
            started = time.perf_counter()
            for i, vector in zip(missing, encoded):
                with tempfile.NamedTemporaryFile(dir=self.cache_root, suffix=".tmp", delete=False) as tmp:
                    temp = Path(tmp.name)
                    try:
                        np.savez(tmp, vector=vector, digest=self._vector_digest(keys[i], vector))
                        tmp.flush()
                        os.fsync(tmp.fileno())
                        os.replace(temp, paths[i])
                    finally:
                        temp.unlink(missing_ok=True)
                vectors[i] = vector
            self.metrics["cache_write_s"] += time.perf_counter() - started
            self.metrics["encoded_vectors"] += len(missing)
        return np.stack([vectors[i] for i in range(len(paths))])

    def rank(self, queries, documents, top_k):
        """Rank the whole document pool, retaining only bounded score blocks."""
        self.metrics = dict.fromkeys(("model_init_s", "cold_encode_s", "cache_read_s", "cache_write_s",
                                     "score_s", "cached_vectors", "encoded_vectors"), 0)
        if not queries or not documents or top_k <= 0:
            return {}
        prefix = self.settings.query_prefix
        actual_queries = [prefix + q for q in queries]
        unique = sorted(set(actual_queries) | set(documents))
        vectors = self._vectors(unique)
        rows = dict(zip(unique, range(len(unique))))
        doc_vectors = vectors[[rows[d] for d in documents]].T.copy()
        query_vectors = vectors[[rows[q] for q in actual_queries]]
        started = time.perf_counter()
        hits = {}
        limit = min(top_k, len(documents))
        for start in range(0, len(queries), self.settings.max_queries):
            # Some BLAS builds report floating-point flags for normalized
            # inputs with subnormals. Validate the actual block explicitly.
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                matrix = query_vectors[start:start + self.settings.max_queries] @ doc_vectors
            if not np.isfinite(matrix).all():
                raise SemanticServiceUnavailable("global cosine produced a non-finite score")
            for offset, row in enumerate(matrix):
                cutoff = np.partition(row, len(row) - limit)[len(row) - limit]
                better = np.flatnonzero(row > cutoff)
                ties = np.flatnonzero(row == cutoff)[:limit - len(better)]
                # Resolve the boundary by the sorted text index, then sort
                # only the retained neighbours by score and index.
                indices = np.concatenate((better, ties))
                ranked = indices[np.lexsort((indices, -row[indices]))]
                hits[queries[start + offset]] = [(documents[i], float(row[i])) for i in ranked]
        self.metrics["score_s"] = time.perf_counter() - started
        return hits
