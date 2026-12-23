"""Batch the existing BGE-M3 encoder with a bounded local model worker."""

import math
import os
import re
from importlib.util import find_spec
from functools import partial
from pathlib import Path

from pyspark.sql import types as T

from ai.rag.index_laws import Encoder, MODEL

DIMENSION = 1024
MAX_LENGTH = 1024
EMBEDDING_FIELDS = [
    T.StructField("embedding", T.ArrayType(T.FloatType(), False), False),
    T.StructField("embedding_model", T.StringType(), False),
    T.StructField("model_version", T.StringType(), False),
    T.StructField("embedding_dimension", T.IntegerType(), False),
    T.StructField("embedding_max_length", T.IntegerType(), False),
]


def model_version(revision):
    """A traceable version; moving names such as latest or main are refused."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise ValueError("model revision must be the full 40-character Hugging Face commit hash")
    return f"{MODEL}@{revision}"


def check_model(path, revision):
    """Fail before Spark starts when the real model cannot be loaded or is mislabelled."""
    model_version(revision)
    path = Path(path)
    if not (path / "config.json").is_file() or not (
            any(path.glob("*.safetensors")) or any(path.glob("pytorch_model*.bin"))):
        raise ValueError("model path must contain config.json and the BGE-M3 weights")
    missing = [name for name in ("torch", "transformers") if find_spec(name) is None]
    if missing:
        raise ValueError(f"missing packages for BGE-M3: {', '.join(missing)}")
    # The HF cache names the snapshot by commit; --local-dir downloads record it in metadata.
    metadata = path / ".cache/huggingface/download/config.json.metadata"
    actual = path.name if path.parent.name == "snapshots" else (
        metadata.read_text(encoding="utf-8").split("\n", 1)[0].strip() if metadata.is_file() else None)
    if actual is not None and actual != revision:
        raise ValueError("model revision differs from the downloaded snapshot")
    return actual is not None


def validate_vector(vector):
    if len(vector) != DIMENSION or not all(math.isfinite(value) for value in vector):
        raise ValueError("BGE-M3 must return finite 1024-dimensional vectors")
    if not math.isclose(math.sqrt(sum(value * value for value in vector)), 1.0, abs_tol=1e-3):
        raise ValueError("BGE-M3 vector is not L2-normalized")


def _encode_partition(rows, *, model_path, version, device, batch_size, encoder_factory):
    encoder = None
    batch = []
    os.environ["HF_HUB_OFFLINE"] = "1"
    for row in rows:
        if encoder is None:
            encoder = encoder_factory(model_path, device)
        batch.append(row)
        if len(batch) == batch_size:
            yield from _encode_batch(batch, encoder, version, batch_size)
            batch.clear()
    if batch:
        yield from _encode_batch(batch, encoder, version, batch_size)


def _encode_batch(rows, encoder, version, batch_size):
    # Only anonymized post_text enters inference; labels/annotations stay in storage.
    vectors = encoder.encode([row.post_text for row in rows], batch_size=batch_size)
    if len(vectors) != len(rows):
        raise ValueError("BGE-M3 returned a different number of vectors than texts")
    for row, values in zip(rows, vectors):
        vector = [float(value) for value in values]
        validate_vector(vector)
        yield (*row, vector, MODEL, version, DIMENSION, MAX_LENGTH)


def embed_posts(posts, *, model_path, revision, device="cpu", batch_size=4, encoder_factory=Encoder):
    """One model instance in local mode, avoiding concurrent weights on 8 GB RAM."""
    if batch_size < 1:
        raise ValueError("embedding batch size must be positive")
    encode = partial(_encode_partition, model_path=model_path, version=model_version(revision),
                     device=device, batch_size=batch_size, encoder_factory=encoder_factory)
    schema = T.StructType([*posts.schema.fields, *EMBEDDING_FIELDS])
    return posts.sparkSession.createDataFrame(posts.coalesce(1).rdd.mapPartitions(encode), schema)
