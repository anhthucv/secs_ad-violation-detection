"""Metadata-only media check and legacy CSV manifest reconciliation."""

import csv
from pathlib import Path

from pyspark.sql import functions as F, types as T

from dataset.t29.rules import media_refs

MANIFEST_SCHEMA = "input_index int, media_path string, size long, media_status string"
CHECK_SCHEMA = (
    "input_index int, source_file string, input_rows long, valid_rows long, invalid_rows long, "
    "duplicate_post_ids long, referenced_media long, missing_media long, empty_media long, "
    "orphan_media long, compared_manifest boolean, manifest_rows_match boolean, "
    "manifest_missing long, manifest_size_mismatch long, passed boolean"
)


def _s3_uri(path):
    return "s3a://" + path[5:] if path.startswith("s3://") else path


def resolve_media(base, path):
    path = _s3_uri(path.replace("\\", "/"))
    base = _s3_uri(base)
    if path.startswith("s3a://"):
        return path
    if base.startswith("s3a://"):
        return f"{base.rstrip('/')}/{path.lstrip('/')}"
    return str(Path(base) / path)


def _file_size(spark, path):
    if not path.startswith("s3a://"):
        local = Path(path)
        return local.stat().st_size if local.is_file() else None
    context = spark.sparkContext
    hadoop_path = context._jvm.org.apache.hadoop.fs.Path(path)
    fs = hadoop_path.getFileSystem(context._jsc.hadoopConfiguration())
    if not fs.exists(hadoop_path):
        return None
    status = fs.getFileStatus(hadoop_path)
    return status.getLen() if status.isFile() else None


def _media_on_disk(spark, base):
    if not base.startswith(("s3a://", "s3://")):
        base = Path(base)
        return {path.relative_to(base).as_posix(): path.stat().st_size
                for path in (base / "data/media").rglob("*") if path.is_file()}
    base = _s3_uri(base).rstrip("/")
    context = spark.sparkContext
    root = context._jvm.org.apache.hadoop.fs.Path(base + "/data/media")
    fs = root.getFileSystem(context._jsc.hadoopConfiguration())
    if not fs.exists(root):
        return {}
    files = fs.listFiles(root, True)
    result = {}
    while files.hasNext():
        status = files.next()
        path = status.getPath().toUri().getPath()
        base_path = context._jvm.org.apache.hadoop.fs.Path(base).toUri().getPath().rstrip("/")
        result[path.removeprefix(base_path + "/")] = status.getLen()
    return result


def inspect_media(parsed, inputs, bases, references, *, allow_missing=False):
    """Check unique referenced files, row counts, orphan files and optional original manifests.

    Script 1 reports missing media without dropping posts. allow_missing keeps that
    report but lets the batch continue while the media files are not available yet.
    Web URLs in a media list are reported as external: they are not local files.
    """
    spark = parsed.sparkSession
    totals = {row.input_index: row for row in parsed.groupBy("input_index").agg(
        F.count("*").alias("input_rows"),
        F.count(F.when(F.col("check_error").isNull(), 1)).alias("valid_rows"),
        F.countDistinct(F.when(F.col("check_error").isNull(), F.col("post_id"))).alias("unique_ids"),
    ).collect()}
    wanted = {index: {} for index in range(len(inputs))}
    external = {index: set() for index in range(len(inputs))}
    paths = parsed.where(
        F.col("check_error").isNull() & F.col("media_path").isNotNull()
        & ~F.col("media_path").isin("", "None")
    ).select("input_index", "media_path").distinct()
    for row in paths.toLocalIterator():
        referenced = wanted[row.input_index]
        for path, is_url in media_refs(row.media_path):
            if is_url:
                referenced[path] = None
                external[row.input_index].add(path)
                continue
            path = path.replace("\\", "/")
            if path not in referenced:
                referenced[path] = _file_size(spark, resolve_media(bases[row.input_index], path))

    manifest_rows, check_rows = [], []
    for index, source in enumerate(inputs):
        total = totals.get(index)
        input_rows, valid, unique = (total.input_rows, total.valid_rows, total.unique_ids) if total else (0, 0, 0)
        referenced = wanted[index]
        on_disk = _media_on_disk(spark, bases[index])
        missing = sum(size is None and path not in external[index] for path, size in referenced.items())
        empty = sum(size == 0 for size in referenced.values())
        for path, size in sorted(referenced.items()):
            status = ("external" if path in external[index] else "missing" if size is None
                      else "empty" if size == 0 else "present")
            manifest_rows.append((index, path, size, status))

        compared = references[index] is not None
        rows_match, gone, changed = None, 0, 0
        if compared:
            with open(references[index], encoding="utf-8-sig", newline="") as source_csv:
                reference = {row["path"]: int(row["size"]) for row in csv.DictReader(source_csv)}
            ref_count = reference.pop("__rows__", None)
            rows_match = ref_count is None or ref_count == valid
            gone = sum(path not in on_disk for path in reference)
            changed = sum(path in on_disk and on_disk[path] != size for path, size in reference.items())
        passed = not (input_rows - valid or (missing and not allow_missing) or empty or rows_match is False or gone or changed)
        check_rows.append((index, source, input_rows, valid, input_rows - valid, valid - unique,
                           len(referenced), missing, empty, len(set(on_disk) - set(referenced)),
                           compared, rows_match, gone, changed, passed))
    return (
        spark.createDataFrame(manifest_rows, MANIFEST_SCHEMA),
        spark.createDataFrame(check_rows, CHECK_SCHEMA),
    )
