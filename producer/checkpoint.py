import fcntl
import hashlib
import json
import os
from contextlib import contextmanager


class CheckpointError(Exception):
    pass


def checkpoint_for(path):
    return path.with_name(path.name + ".kafka-checkpoint.json")


@contextmanager
def lock_checkpoint(checkpoint, path):
    with checkpoint.with_suffix(".json.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise CheckpointError(f"another Producer is reading {path}") from exc
        yield


def restore_progress(source, checkpoint, identity, destination, snapshot_size, *, resume):
    digest = hashlib.sha256()
    offset = _resume_offset(source, checkpoint, identity, destination, snapshot_size, digest) if resume else 0
    return offset, digest


def _resume_offset(source, checkpoint, identity, destination, snapshot_size, digest):
    try:
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return 0
    except ValueError as exc:
        raise CheckpointError(f"invalid checkpoint {checkpoint}; inspect it before using --replay") from exc

    if not isinstance(saved, dict) or saved.get("version") != 1:
        raise CheckpointError(f"invalid checkpoint {checkpoint}; inspect it before using --replay")
    if saved.get("destination") != destination:
        raise CheckpointError("checkpoint belongs to a different Kafka destination; use --replay to publish from byte 0")
    if saved.get("identity") != identity:
        raise CheckpointError("input was replaced since the last publish; inspect it before using --replay")
    offset = saved.get("offset")
    if type(offset) is not int or offset < 1:
        raise CheckpointError(f"invalid offset in {checkpoint}; inspect it before using --replay")
    if offset > snapshot_size:
        raise CheckpointError("input was truncated since the last publish; inspect it before using --replay")

    # Verify the published prefix even if the file was truncated and regrew on the same inode.
    remaining = offset
    while remaining:
        chunk = source.read(min(remaining, 1024 * 1024))
        if not chunk:
            break
        digest.update(chunk)
        remaining -= len(chunk)
    if remaining or chunk[-1:] != b"\n" or digest.hexdigest() != saved.get("sha256"):
        raise CheckpointError("published prefix changed; inspect the input before using --replay")
    return offset


def save_checkpoint(checkpoint, identity, destination, offset, digest):
    temporary = checkpoint.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as state:
        json.dump({
            "version": 1,
            "identity": identity,
            "destination": destination,
            "offset": offset,
            "sha256": digest.hexdigest(),
        }, state)
        state.write("\n")
        state.flush()
        os.fsync(state.fileno())
    os.replace(temporary, checkpoint)
    directory = os.open(checkpoint.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def check_input(path, identity, snapshot_size):
    current = path.stat()
    if [current.st_dev, current.st_ino] != identity or current.st_size < snapshot_size:
        raise CheckpointError("input was replaced or truncated during this run")
