"""T29 Spark Batch: check, scope, MinHash deduplication, masking and embedding."""

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

from pyspark import StorageLevel
from pyspark.ml.feature import HashingTF, MinHashLSH
from pyspark.sql import Window, functions as F, types as T

from dataset.t29.embedding import check_model, embed_posts, model_version
from dataset.t29.media import inspect_media
from dataset.t29.rules import (
    COUNT_FIELDS, ECOMMERCE_SOURCES, TEXT_FIELDS, UNKNOWN_SOURCE, anonymized_record, content_key, media_refs,
    parse_line, scope_result,
)
from streaming.job import local_session
from streaming.s3a import configure_s3a, minio_settings, validate_output

IDENTITY = ["input_index", "line_number"]
MEDIA_BUCKET = "posts-media"  # owned by dataset/scripts/5_upload_media.py
ROW_SCHEMA = T.StructType([
    T.StructField("input_index", T.IntegerType(), False),
    T.StructField("source_file", T.StringType(), False),
    T.StructField("line_number", T.LongType(), False),
    *[T.StructField(field, T.StringType()) for field in TEXT_FIELDS],
    *[T.StructField(field, T.LongType()) for field in COUNT_FIELDS],
    *[T.StructField(field, T.StringType()) for field in (
        "product_category", "label", "label_json", "source", "record_json", "check_error",
    )],
])
SCOPE_SCHEMA = "reject_reason string, scoped_category string"
ANON_SCHEMA = (
    "record_json string, phone_masks int, email_masks int, zalo_masks int, "
    + ", ".join(f"{field} string" for field in TEXT_FIELDS)
)
DECISION_COLUMNS = [
    *IDENTITY, "source_file", "post_id", "platform", "source", "label", "label_json",
    "product_category", "status", "reject_reason", "dup_of",
    "dup_of_input_index", "dup_of_line_number",
]


def _path(spark, value):
    context = spark.sparkContext
    path = context._jvm.org.apache.hadoop.fs.Path(value)
    return path, path.getFileSystem(context._jsc.hadoopConfiguration())


def read_inputs(spark, inputs):
    """Explicit input order and per-file line numbers preserve the first occurrence."""
    partitions = []
    for index, source in enumerate(inputs):
        path, fs = _path(spark, source)
        if not fs.isFile(path):
            raise ValueError("each --input must be an existing JSONL file")
        parse = partial(_parse_numbered, index=index, source=source)
        partitions.append(spark.sparkContext.textFile(source).zipWithIndex().map(parse))
    return spark.createDataFrame(spark.sparkContext.union(partitions), ROW_SCHEMA)


def _parse_numbered(pair, *, index, source):
    line, number = pair
    return parse_line(line, index, source, number + 1)


def scope_posts(parsed):
    classify = F.udf(scope_result, SCOPE_SCHEMA, useArrow=False)
    valid = parsed.where(F.col("check_error").isNull())
    return (valid.withColumn("_scope", classify("post_text", "media_path"))
            .withColumn("reject_reason", F.col("_scope.reject_reason"))
            .withColumn("product_category", F.coalesce("_scope.scoped_category", "product_category"))
            .drop("_scope"))


def deduplicate(scoped):
    """Hash candidates with MLlib; exact text guards against hash collisions.

    Script 3 intentionally preserves punctuation and obfuscated Unicode variants.
    Identical normalized strings always share the MinHash signature. Only posts of
    the same source are compared, so a Facebook/Tiki pair keeps both rows.
    """
    candidates = scoped.where(F.col("reject_reason").isNull())
    normalizer = F.udf(content_key, T.StringType(), useArrow=False)
    tokens = candidates.withColumn("_content_key", normalizer("post_text")).withColumn(
        "_tokens", F.split("_content_key", " ")
    )
    features = HashingTF(inputCol="_tokens", outputCol="_features", binary=True, numFeatures=262144).transform(tokens)
    hashed = MinHashLSH(inputCol="_features", outputCol="_minhash", numHashTables=3, seed=29).fit(features).transform(features)
    signature = F.udf(lambda vectors: [int(vector[0]) for vector in vectors], T.ArrayType(T.LongType()), useArrow=False)
    hashes = hashed.withColumn("_signature", signature("_minhash"))
    order = Window.partitionBy("source", "_signature", "_content_key").orderBy(*IDENTITY)
    first = F.first(F.struct("post_id", *IDENTITY)).over(order)
    ranked = hashes.withColumn("_first", first).withColumn("_rank", F.row_number().over(order))
    return (ranked.withColumn("status", F.when(F.col("_rank") == 1, "kept").otherwise("duplicate"))
            .withColumn("dup_of", F.when(F.col("_rank") > 1, F.col("_first.post_id")))
            .withColumn("dup_of_input_index", F.when(F.col("_rank") > 1, F.col("_first.input_index")))
            .withColumn("dup_of_line_number", F.when(F.col("_rank") > 1, F.col("_first.line_number")))
            .drop("_tokens", "_features", "_minhash", "_signature", "_first", "_rank"))


def cross_source_duplicates(ranked):
    """Count identical content kept in several sources; nothing is removed."""
    shared = (ranked.where(F.col("status") == "kept").groupBy("_content_key")
              .agg(F.countDistinct("source").alias("sources"), F.count("*").alias("rows"))
              .where(F.col("sources") > 1))
    row = shared.agg(F.count("*").alias("groups"), F.coalesce(F.sum("rows"), F.lit(0)).alias("rows")).first()
    return row.groups, row.rows


def id_conflicts(scoped):
    """Same (source, post_id) with different content: every row stays, for a later decision."""
    normalizer = F.udf(content_key, T.StringType(), useArrow=False)
    return (scoped.withColumn("_content_key", normalizer(F.coalesce("post_text", F.lit(""))))
            .groupBy("source", "post_id")
            .agg(F.count("*").alias("row_count"), F.countDistinct("_content_key").alias("distinct_contents"))
            .where(F.col("distinct_contents") > 1))


def source_statistics(parsed, decisions=None):
    """Rows after each step per source, per platform and for e-commerce as a whole.

    Only level=source rows add up to the input. Null means the step did not run.
    """
    rows = parsed.select("source", F.coalesce("platform", F.lit(UNKNOWN_SOURCE)).alias("platform"),
                         F.col("check_error").isNull().alias("checked"), *IDENTITY)
    if decisions is None:
        rows = rows.withColumn("status", F.lit(None).cast("string"))
    else:
        rows = rows.join(decisions.select(*IDENTITY, "status"), IDENTITY, "left")
    levels = F.array(
        F.struct(F.lit("source").alias("level"), F.col("source").alias("name")),
        F.struct(F.lit("platform").alias("level"), F.col("platform").alias("name")),
        F.when(F.col("source").isin(*ECOMMERCE_SOURCES),
               F.struct(F.lit("group").alias("level"), F.lit("ecommerce").alias("name"))),
    )
    ran = decisions is not None
    return (rows.withColumn("_level", F.explode(levels)).where(F.col("_level").isNotNull())
            .groupBy(F.col("_level.level").alias("level"), F.col("_level.name").alias("name")).agg(
                F.count("*").alias("input_rows"),
                F.count(F.when(F.col("checked"), 1)).alias("checked_rows"),
                *[(F.count(F.when(F.col("status").isin(*statuses), 1)) if ran else F.max(F.lit(None).cast("long")))
                  .alias(name) for name, statuses in (
                      ("scoped_rows", ("kept", "duplicate")), ("deduplicated_rows", ("kept",)))],
            ))


def removal_reasons(decisions):
    return (decisions.where(F.col("status") != "kept")
            .withColumn("reason", F.coalesce("reject_reason", "status"))
            .groupBy("source", "platform", "reason").agg(F.count("*").alias("row_count")))


def decisions_for(scoped, ranked):
    rejected = (scoped.where(F.col("reject_reason").isNotNull())
                .withColumn("status", F.lit("rejected"))
                .withColumn("dup_of", F.lit(None).cast("string"))
                .withColumn("dup_of_input_index", F.lit(None).cast("int"))
                .withColumn("dup_of_line_number", F.lit(None).cast("long")))
    return rejected.select(*DECISION_COLUMNS).unionByName(ranked.select(*DECISION_COLUMNS))


def anonymize_posts(ranked):
    mask = F.udf(anonymized_record, ANON_SCHEMA, useArrow=False)
    kept = ranked.where(F.col("status") == "kept").drop(
        "status", "reject_reason", "check_error", "dup_of", "dup_of_input_index", "dup_of_line_number",
        "_content_key",
    )
    return (kept.withColumn("_masked", mask("record_json", "product_category"))
            .drop("record_json", *TEXT_FIELDS).select("*", "_masked.*").drop("_masked"))


def statistics(decisions, posts, embedded):
    stages = {
        "input_valid": F.lit(True),
        "scoped": F.col("status").isin("kept", "duplicate"),
        "kept": F.col("status") == "kept",
        "rejected": F.col("status") == "rejected",
        "duplicates": F.col("status") == "duplicate",
    }
    dimensions = ["platform", "source", "label", "label_json", "post_id"]
    expanded = decisions.withColumn("stage", F.explode(F.array(*(
        F.when(condition, F.lit(stage)) for stage, condition in stages.items()
    )))).where(F.col("stage").isNotNull()).select("stage", *dimensions)
    finalized = posts.withColumn("stage", F.explode(F.array(*[
        F.lit(stage) for stage in (["anonymized", "embedded"] if embedded else ["anonymized"])
    ]))).select("stage", *dimensions)
    return expanded.unionByName(finalized).groupBy("stage", *dimensions[:-1]).agg(
        F.count("*").alias("row_count"), F.countDistinct("post_id").alias("distinct_post_ids"),
    )


def _counts(data):
    return {row.status: row["count"] for row in data.groupBy("status").count().collect()}


def duplicate_only_media(ranked):
    split = F.udf(lambda value: [path for path, _ in media_refs(value)], T.ArrayType(T.StringType()), useArrow=False)
    with_media = (ranked.where(F.col("media_path").isNotNull() & (F.col("media_path") != ""))
                  .select("source", "status", F.explode(split("media_path")).alias("media_path")))
    duplicates = with_media.where(F.col("status") == "duplicate").select("source", "media_path")
    kept = with_media.where(F.col("status") == "kept").select("source", "media_path")
    return duplicates.subtract(kept).count()


def write_verified(data, root, name):
    """Write to a fresh immutable run path and compare the full Parquet multiset."""
    destination = f"{root}/{name}"
    data.write.mode("errorifexists").parquet(destination)
    readback = data.sparkSession.read.parquet(destination)
    expected = [(field.name, field.dataType.simpleString()) for field in data.schema]
    actual = [(field.name, field.dataType.simpleString()) for field in readback.schema]
    if expected != actual:
        raise ValueError(f"{name}: Parquet schema differs")
    count = data.count()
    if readback.count() != count or data.exceptAll(readback).limit(1).count() or readback.exceptAll(data).limit(1).count():
        raise ValueError(f"{name}: Parquet readback differs from the original rows")
    return count


def run(spark, *, inputs, bases, references, output, dataset_version, preprocess_only=False, check_only=False,
        model_path=None, revision=None, device="cpu", batch_size=4, encoder_factory=None,
        allow_missing_media=False):
    """Persist diagnostics and verified outputs; publish a summary only after success."""
    if not dataset_version.strip():
        raise ValueError("dataset version must be non-empty")
    path, fs = _path(spark, output)
    if fs.exists(path):
        raise ValueError("output already exists; select a fresh run prefix")
    if not (preprocess_only or check_only) and (not model_path or not revision):
        raise ValueError("embedding requires a local BGE-M3 model and revision")
    if not (preprocess_only or check_only):
        model_version(revision)

    cached = []
    counts = {}
    summary = {"dataset_version": dataset_version, "decisions": "{}", "duplicate_only_media": 0}

    def cache(data):
        data = data.persist(StorageLevel.MEMORY_AND_DISK)
        cached.append(data)
        return data

    try:
        parsed = cache(read_inputs(spark, inputs))
        manifest, checks = inspect_media(parsed, inputs, bases, references, allow_missing=allow_missing_media)
        counts["media_manifest"] = write_verified(manifest, output, "media_manifest")
        counts["input_checks"] = write_verified(checks, output, "input_checks")
        valid = checks.where(~F.col("passed")).limit(1).count() == 0
        if not valid or check_only:
            if not valid:
                errors = parsed.where(F.col("check_error").isNotNull()).select(
                    *IDENTITY, "source_file", "post_id", "platform", "check_error"
                )
                counts["invalid_records"] = write_verified(errors, output, "invalid_records")
            counts["source_statistics"] = write_verified(source_statistics(parsed), output, "source_statistics")
            mode = "check_only" if valid else "check_failed"
            summary["status"] = mode
        else:
            scoped = cache(scope_posts(parsed))
            ranked = cache(deduplicate(scoped))
            decisions = cache(decisions_for(scoped, ranked))
            status_counts = _counts(decisions)
            if sum(status_counts.values()) != parsed.count():
                raise ValueError("preprocessing decisions do not reconcile with input")
            counts["decisions"] = write_verified(decisions, output, "decisions")
            posts = anonymize_posts(ranked).withColumn("dataset_version", F.lit(dataset_version))
            if not preprocess_only:
                options = {"encoder_factory": encoder_factory} if encoder_factory else {}
                posts = embed_posts(posts, model_path=model_path, revision=revision,
                                    device=device, batch_size=batch_size, **options)
            posts = cache(posts)
            counts["posts"] = write_verified(posts, output, "posts")
            if counts["posts"] != status_counts.get("kept", 0):
                raise ValueError("stored post count differs from kept decisions")
            counts["statistics"] = write_verified(statistics(decisions, posts, not preprocess_only), output, "statistics")
            for name, table in (
                ("source_statistics", source_statistics(parsed, decisions)),
                ("removal_reasons", removal_reasons(decisions)),
                ("id_conflicts", id_conflicts(scoped)),
            ):
                counts[name] = write_verified(table, output, name)
            groups, rows = cross_source_duplicates(ranked)
            summary.update({
                "status": "preprocessed" if preprocess_only else "embedded",
                "decisions": json.dumps(status_counts, sort_keys=True),
                "duplicate_only_media": duplicate_only_media(ranked),
                "cross_source_duplicate_groups": groups,
                "cross_source_duplicate_rows": rows,
                "id_conflicts": counts["id_conflicts"],
            })
        summary["tables"] = json.dumps(counts, sort_keys=True)
        spark.createDataFrame([summary]).write.mode("errorifexists").parquet(f"{output}/run_summary")
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
        return summary
    finally:
        for data in reversed(cached):
            data.unpersist()


def normalize_path(path):
    if path.startswith("s3://"):
        path = "s3a://" + path[5:]
    if path.startswith("s3a://"):
        return validate_output(path)
    if "://" in path:
        raise ValueError("only local paths and s3a:// are supported")
    return str(Path(path).resolve())


def s3a_settings():
    """Name every missing variable, then let streaming/s3a.py validate the values."""
    missing = [name for name in ("VIETREGGUARD_MINIO_ENDPOINT", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
               if not os.environ.get(name)]
    if missing:
        raise ValueError(f"missing MinIO environment variables: {', '.join(missing)}")
    return minio_settings()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="JSONL file; repeat in desired input order")
    parser.add_argument("--base", action="append", help="media base; one for all inputs or repeat per input")
    parser.add_argument("--compare-manifest", action="append", help="legacy CSV; repeat for each input")
    parser.add_argument("--output", required=True, help="new local directory or s3a://bucket/run-prefix")
    parser.add_argument("--dataset-version", required=True, help="version of the input dataset/snapshot")
    parser.add_argument("--minio-media", action="store_true", help="enable S3A for media_path URIs within local inputs")
    parser.add_argument("--allow-missing-media", action="store_true",
                        help="report absent media files without stopping; no post is dropped either way")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preprocess-only", action="store_true")
    modes.add_argument("--check-only", action="store_true")
    parser.add_argument("--model-path", type=Path, help="already downloaded BAAI/bge-m3 snapshot (no download)")
    parser.add_argument("--model-revision", help="40-character commit hash of that snapshot")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not args.dataset_version.strip():
        parser.error("--dataset-version must be non-empty")
    if not (args.check_only or args.preprocess_only):
        if not args.model_path or not args.model_path.is_dir() or not args.model_revision:
            parser.error("full T29 requires a local BGE-M3 --model-path and --model-revision")
        try:
            if not check_model(args.model_path.resolve(), args.model_revision):
                print("warning: the model folder has no Hugging Face metadata; "
                      "--model-revision was not cross-checked", file=sys.stderr)
        except ValueError as exc:
            parser.error(str(exc))
    try:
        inputs = [normalize_path(value) for value in args.input]
        output = normalize_path(args.output)
        bases = [normalize_path(value) for value in (args.base or ["."])]
    except ValueError as exc:
        parser.error(str(exc))
    if output.startswith(f"s3a://{MEDIA_BUCKET}/"):
        parser.error(f"--output must not be in the {MEDIA_BUCKET} bucket")
    if len(bases) == 1:
        bases *= len(inputs)
    if len(bases) != len(inputs):
        parser.error("supply one --base or one per --input")
    references = args.compare_manifest or [None] * len(inputs)
    if len(references) != len(inputs):
        parser.error("supply one --compare-manifest per --input")
    remote = args.minio_media or any(value.startswith("s3a://") for value in [*inputs, *bases, output])
    try:
        settings = s3a_settings() if remote else None
    except ValueError as exc:
        parser.error(str(exc))
    spark = local_session(s3a=remote)
    try:
        if settings:
            configure_s3a(spark, settings)
        summary = run(spark, inputs=inputs, bases=bases, references=references, output=output,
                      dataset_version=args.dataset_version,
                      preprocess_only=args.preprocess_only, check_only=args.check_only,
                      model_path=str(args.model_path.resolve()) if args.model_path else None,
                      revision=args.model_revision, device=args.device, batch_size=args.batch_size,
                      allow_missing_media=args.allow_missing_media)
        return int(summary["status"] == "check_failed")
    finally:
        spark.stop()


if __name__ == "__main__":
    sys.exit(main())
