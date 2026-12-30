"""Optional on-device semantic layer (``pip install immune-mem[semantic]``).

The model is a local ONNX folder that *you* provide. This module never downloads anything, and the
core package works without it. Vectors are cached in the same SQLite file, keyed by model and by a
digest of the embedded text, so superseded facts and time-travel queries keep working.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from .models import ValidationError

if TYPE_CHECKING:
    from .store import ImmuneStore

MAX_TOKENS = 256
BATCH_SIZE = 16
# Memories without a cached vector that a single recall may embed; `immune-mem index` does the rest.
MAX_INLINE_EMBEDS = 32

# snowflake-arctic-embed-m-v2.0 marks queries with this prefix and leaves passages untouched.
QUERY_PREFIX = "query: "


class Embedder(Protocol):
    """Anything that turns text into unit-length vectors. ``name`` keys the vector cache."""

    name: str

    def embed(self, texts: Sequence[str], *, is_query: bool) -> Any:
        """Return a float32 array of shape ``(len(texts), dim)`` with L2-normalized rows."""
        ...


class OnnxEmbedder:
    """Local ONNX embedder for ``snowflake-arctic-embed-m-v2.0`` (multilingual, Apache-2.0).

    Loads ``tokenizer.json`` and one ``*.onnx`` file from ``model_dir`` (or ``model_dir/onnx``).
    The recall weights are calibrated for this model; for another one, implement ``Embedder`` and
    rerun ``benchmarks/calibrate.py``.
    """

    def __init__(self, model_dir: str | Path) -> None:
        root = Path(model_dir)
        tokenizer_path = root / "tokenizer.json"
        models = sorted(root.glob("*.onnx")) or sorted((root / "onnx").glob("*.onnx"))
        if not tokenizer_path.is_file() or not models:
            raise ValidationError(f"{root} must contain tokenizer.json and one .onnx model.")
        if len(models) > 1:
            raise ValidationError(f"{root} contains several .onnx files; keep only one.")
        try:
            import numpy
            import onnxruntime
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ValidationError(
                "Semantic recall needs the optional extra: pip install immune-mem[semantic]"
            ) from exc

        # Official Windows builds of ONNX Runtime ship with telemetry enabled: switch it off.
        onnxruntime.disable_telemetry_events()
        self._np = numpy
        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(max_length=MAX_TOKENS)
        pad_id = self._tokenizer.token_to_id("<pad>")
        self._tokenizer.enable_padding(pad_id=pad_id if pad_id is not None else 0)
        self._session = onnxruntime.InferenceSession(
            str(models[0]), providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name for i in self._session.get_inputs()}
        self._outputs = [o.name for o in self._session.get_outputs()]
        self.name = f"{models[0].name}:{models[0].stat().st_size}"

    def embed(self, texts: Sequence[str], *, is_query: bool) -> Any:
        np = self._np
        prefix = QUERY_PREFIX if is_query else ""
        rows = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = [prefix + t for t in texts[start : start + BATCH_SIZE]]
            enc = self._tokenizer.encode_batch(batch)
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": ids * 0}
            feeds = {k: v for k, v in feeds.items() if k in self._inputs}
            if "sentence_embedding" in self._outputs:
                vec = self._session.run(["sentence_embedding"], feeds)[0]
            else:
                vec = self._session.run([self._outputs[0]], feeds)[0][:, 0]
            vec = vec.astype(np.float32)
            rows.append(vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9))
        return np.concatenate(rows) if rows else np.zeros((0, 1), dtype=np.float32)


def load_embedder(model_dir: str | Path | None) -> OnnxEmbedder | None:
    """Embedder for ``model_dir``, or ``None`` when semantic recall is not configured."""
    return OnnxEmbedder(model_dir) if model_dir else None


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def cached_vectors(
    store: ImmuneStore,
    embedder: Embedder,
    texts: Sequence[str],
    *,
    max_new: int = MAX_INLINE_EMBEDS,
) -> dict[str, Any]:
    """Return ``{digest: vector}`` for ``texts``, embedding at most ``max_new`` missing ones.

    New vectors are persisted when the store is writable and kept in memory otherwise.
    """
    import numpy as np

    wanted = {text_digest(t): t for t in texts}
    found = {
        digest: np.frombuffer(blob, dtype=np.float32)
        for digest, blob in store.load_embeddings(embedder.name)
        if digest in wanted
    }
    missing = [(d, t) for d, t in wanted.items() if d not in found][:max_new]
    if missing:
        vectors = embedder.embed([t for _, t in missing], is_query=False)
        fresh = {d: v for (d, _), v in zip(missing, vectors, strict=True)}
        found.update(fresh)
        if not store.read_only:
            try:
                store.save_embeddings(embedder.name, {d: v.tobytes() for d, v in fresh.items()})
            except sqlite3.OperationalError:
                # Another process holds the write lock: the cache is only an optimization.
                return found
    return found
