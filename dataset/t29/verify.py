"""Read and verify a completed T29 Parquet run without writing to storage."""

import argparse
import json

from pyspark.sql import functions as F, types as T

from dataset.t29.embedding import DIMENSION, MAX_LENGTH, MODEL
from dataset.t29.job import IDENTITY, normalize_path, s3a_settings
from streaming.job import local_session
from streaming.s3a import configure_s3a


def verify(spark, output, *, preprocess_only=False):
    def read(table):
        return spark.read.parquet(f"{output}/{table}")

    expected_status = "preprocessed" if preprocess_only else "embedded"
    summary = read("run_summary").take(2)
    if len(summary) != 1 or summary[0].status != expected_status:
        raise ValueError(f"run_summary must contain one {expected_status} result")
    summary = summary[0]
    tables = {"input_checks", "media_manifest", "decisions", "posts", "statistics",
              "source_statistics", "removal_reasons", "id_conflicts"}
    counts = json.loads(summary.tables)
    if counts.keys() != tables or any(read(table).count() != counts[table] for table in sorted(tables)):
        raise ValueError("Parquet table counts differ from run_summary")
    if read("input_checks").where(~F.col("passed")).limit(1).count():
        raise ValueError("input checks failed")

    posts = read("posts")
    decisions = read("decisions")
    keys = [*IDENTITY, "post_id", "platform", "source", "label_json"]
    kept = decisions.where(F.col("status") == "kept").select(*keys)
    actual = posts.select(*keys)
    if actual.exceptAll(kept).limit(1).count() or kept.exceptAll(actual).limit(1).count():
        raise ValueError("stored IDs or source/label provenance differ from kept decisions")
    if posts.where(~F.col("dataset_version").eqNullSafe(summary.dataset_version)).limit(1).count():
        raise ValueError("stored dataset version differs from run_summary")

    actual = {row.source: row["count"] for row in posts.groupBy("source").count().collect()}
    reported = {row.name: row.deduplicated_rows for row in
                read("source_statistics").where("level = 'source'").collect()}
    if actual != {source: count for source, count in reported.items() if count}:
        raise ValueError("source_statistics differs from stored posts")

    if not preprocess_only:
        if not counts["posts"]:
            raise ValueError("no retained posts to verify embedding")
        shape = posts.schema["embedding"].dataType
        if not isinstance(shape, T.ArrayType) or not isinstance(shape.elementType, T.FloatType):
            raise ValueError("embedding column must be array<float>")
        vector = F.col("embedding")
        norm = F.sqrt(F.aggregate(vector, F.lit(0.0), lambda total, n: total + n.cast("double") ** 2))
        valid = (
            (F.size(vector) == DIMENSION)
            & ~F.exists(vector, lambda value: value.isNull() | F.isnan(value))
            & (F.abs(norm - 1.0) <= 1e-3)
            & (F.col("embedding_dimension") == DIMENSION)
            & (F.col("embedding_model") == MODEL)
            & (F.col("model_version").rlike(f"^{MODEL}@[0-9a-f]{{40}}$"))
            & (F.col("embedding_max_length") == MAX_LENGTH)
        )
        if posts.where(~F.coalesce(valid, F.lit(False))).limit(1).count():
            raise ValueError("an invalid embedding or model metadata was found")

    print(json.dumps({"status": "verified", "mode": expected_status, "tables": counts}, sort_keys=True))
    read("statistics").orderBy("stage", "source", "platform", "label_json").show(200, truncate=False)
    read("source_statistics").orderBy("level", "name").show(200, truncate=False)
    read("removal_reasons").orderBy("source", "platform", "reason").show(200, truncate=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--preprocess-only", action="store_true")
    args = parser.parse_args()
    output = normalize_path(args.output)
    remote = output.startswith("s3a://")
    settings = s3a_settings() if remote else None
    spark = local_session(s3a=remote)
    try:
        if settings:
            configure_s3a(spark, settings)
        verify(spark, output, preprocess_only=args.preprocess_only)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
