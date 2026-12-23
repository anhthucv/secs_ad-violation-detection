"""Resumable embedding parts for Colab, also used on the Mac to read the result.

Needs only numpy: the Colab package ships this file next to an unmodified copy of
ai/rag/index_laws.py, whose Encoder does the actual inference.
"""

import hashlib
import io
import json
import os
import re
import zipfile
from pathlib import Path

import numpy as np

MODEL = "BAAI/bge-m3"
DIMENSION = 1024
MAX_LENGTH = 1024
PART_ROWS = 200
FIELDS = ("source", "post_id", "text", "text_sha256", "dataset_version")
META = ("model", "model_revision", "max_length", "dataset_version", "input_sha256", "runtimes")
PART_NAME = re.compile(r"part-\d{5}\.npz")


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(row):
    return row["source"], row["post_id"], row["text_sha256"]


def load_input(path):
    """Read the upload file and refuse a damaged or mixed one."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line]
    if not rows or any(tuple(row) != FIELDS or text_hash(row["text"]) != row["text_sha256"] for row in rows):
        raise ValueError("input file is empty or damaged")
    if len({key(row) for row in rows}) != len(rows) or len({row["dataset_version"] for row in rows}) != 1:
        raise ValueError("input file has repeated posts or several dataset versions")
    return rows


def check_vectors(vectors):
    if vectors.ndim != 2 or vectors.shape[1] != DIMENSION:
        raise ValueError(f"vectors must have {DIMENSION} dimensions")
    if vectors.dtype != np.float32 or not np.isfinite(vectors).all():
        raise ValueError("vectors must be finite float32 values")
    if (np.abs(np.linalg.norm(vectors.astype(np.float64), axis=1) - 1.0) > 1e-3).any():
        raise ValueError("vectors are not L2-normalized")


def save(path, rows, token_counts, vectors, meta):
    """Atomic write, so an interrupted session never leaves half a file."""
    check_vectors(vectors)
    if not len(rows) == len(token_counts) == len(vectors):
        raise ValueError("vectors do not match the number of posts")
    temporary = Path(path).with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, source=np.array([r["source"] for r in rows]), post_id=np.array([r["post_id"] for r in rows]),
                 text_sha256=np.array([r["text_sha256"] for r in rows]),
                 token_count=np.array(token_counts, dtype=np.int32), vectors=vectors,
                 meta=np.array(json.dumps(meta, sort_keys=True)))
    os.replace(temporary, path)


def load(path):
    """Return keys, token counts, vectors and metadata after checking all of them."""
    try:
        with np.load(path, allow_pickle=False) as data:
            columns = [data[name] for name in ("source", "post_id", "text_sha256", "token_count", "vectors")]
            meta = json.loads(str(data["meta"]))
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        raise ValueError(f"{Path(path).name} is not a readable T29 vector file") from exc
    *names, token_counts, vectors = columns
    if not isinstance(meta, dict) or any(not meta.get(name) for name in META):
        raise ValueError("vector metadata is incomplete: model version, dataset version or runtime is missing")
    if meta["model"] != MODEL or not re.fullmatch(r"[0-9a-f]{40}", str(meta["model_revision"])):
        raise ValueError("vector metadata needs BAAI/bge-m3 with a 40-character model version")
    if meta["max_length"] != MAX_LENGTH:
        raise ValueError(f"vectors were not created with max length {MAX_LENGTH}")
    check_vectors(vectors)
    if any(len(column) != len(vectors) for column in (*names, token_counts)):
        raise ValueError("vector file columns have different lengths")
    return list(zip(*(column.tolist() for column in names))), token_counts, vectors, meta


def add_parts(content, folder):
    """Restore parts from an uploaded progress zip; ignore anything that is not a part."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    added = 0
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        for name in archive.namelist():
            if PART_NAME.fullmatch(name) and not (folder / name).exists():
                (folder / name).write_bytes(archive.read(name))
                added += 1
    return added


def zip_parts(folder, destination):
    with zipfile.ZipFile(destination, "w") as archive:
        for path in sorted(Path(folder).glob("part-*.npz")):
            archive.write(path, path.name)
    return str(destination)


def saved_parts(folder, rows, input_sha256):
    """Map start row to a verified part. Parts of another input or model are refused."""
    result, revisions = {}, set()
    for path in sorted(Path(folder).glob("part-*.npz")):
        start = int(path.stem.removeprefix("part-"))
        keys, counts, vectors, meta = load(path)
        if (meta["input_sha256"] != input_sha256 or start % PART_ROWS
                or keys != [key(row) for row in rows[start:start + PART_ROWS]]):
            raise ValueError(f"{path.name} belongs to another input file")
        revisions.add(meta["model_revision"])
        result[start] = counts, vectors, meta
    if len(revisions) > 1:
        raise ValueError("saved parts use different model versions")
    return result, revisions.pop() if revisions else None


def encode(encoder, rows, batch_size):
    texts = [row["text"] for row in rows]
    counts = [len(ids) for ids in encoder.tokenizer(texts, truncation=False)["input_ids"]]
    return counts, np.asarray(encoder.encode(texts, batch_size=batch_size), dtype=np.float32)


def embed(encoder, rows, folder, *, revision, input_sha256, runtime, batch_size=16, on_part=None):
    """Encode only the parts that are not saved yet."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    done, saved_revision = saved_parts(folder, rows, input_sha256)
    if saved_revision not in (None, revision):
        raise ValueError("saved parts use a different model version")
    meta = {"model": MODEL, "model_revision": revision, "max_length": MAX_LENGTH, "input_sha256": input_sha256,
            "dataset_version": rows[0]["dataset_version"], "runtimes": [runtime]}
    for start in range(0, len(rows), PART_ROWS):
        if start in done:
            continue
        part = rows[start:start + PART_ROWS]
        save(folder / f"part-{start:05d}.npz", part, *encode(encoder, part, batch_size), meta)
        if on_part:
            on_part(start + len(part))


def combine(rows, folder, destination, *, input_sha256):
    """Join every part into the single file to download; return the truncated-post count."""
    done, _ = saved_parts(folder, rows, input_sha256)
    missing = [start for start in range(0, len(rows), PART_ROWS) if start not in done]
    if missing:
        raise ValueError(f"{len(missing)} parts are not finished; run the embedding cell again")
    parts = [done[start] for start in sorted(done)]
    counts = np.concatenate([part[0] for part in parts])
    runtimes = sorted({json.dumps(item, sort_keys=True) for part in parts for item in part[2]["runtimes"]})
    save(destination, rows, counts, np.concatenate([part[1] for part in parts]),
         {**parts[0][2], "runtimes": [json.loads(item) for item in runtimes]})
    return int((counts > MAX_LENGTH).sum())
