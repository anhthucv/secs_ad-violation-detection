"""Export anonymized posts for Colab and merge the downloaded BGE-M3 vectors into a T29 run."""

import argparse
import json
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

from pyspark.sql import functions as F, types as T

from dataset.t29 import colab_embed
from dataset.t29.embedding import DIMENSION, EMBEDDING_FIELDS, MAX_LENGTH, MODEL, model_version
from dataset.t29.job import statistics, write_verified
from dataset.t29.rules import masking
from dataset.t29.verify import verify
from streaming.job import local_session

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUT_NAME = "t29_input.jsonl"
PACKAGE_NAME = "t29_colab_input.zip"
NOTEBOOK = HERE / "colab_bge_m3.ipynb"
GUIDE = HERE / "COLAB.md"
# index_laws.py imports index_text from law_chunks.py, which needs only the standard library.
CODE = {"ai/rag/index_laws.py": ROOT / "ai/rag/index_laws.py", "ai/rag/law_chunks.py": ROOT / "ai/rag/law_chunks.py",
        "colab_embed.py": HERE / "colab_embed.py"}
KEYS = ["source", "post_id", "text_sha256"]
COPIED = ("input_checks", "media_manifest", "decisions", "source_statistics", "removal_reasons", "id_conflicts")


def _preprocessed(spark, run):
    summary = spark.read.parquet(f"{run}/run_summary").take(2)
    if len(summary) != 1 or summary[0].status != "preprocessed":
        raise ValueError("--run must be a completed --preprocess-only output")
    posts = spark.read.parquet(f"{run}/posts").withColumn("text_sha256", F.sha2("post_text", 256))
    return summary[0], posts


def export(spark, run, package):
    """Write only source, ID, masked text, its hash and the dataset version."""
    package = Path(package)
    if package.exists() and any(package.iterdir()):
        raise ValueError("--package must be a new or empty folder")
    summary, posts = _preprocessed(spark, run)
    records = posts.orderBy("input_index", "line_number").select(
        "source", "post_id", "post_text", "text_sha256", "dataset_version").collect()
    if any(masking.anonymize(row.post_text)[1] for row in records):
        raise ValueError("a post still contains a phone number, email or Zalo link")
    content = "".join(json.dumps(dict(zip(colab_embed.FIELDS, row)), ensure_ascii=False) + "\n" for row in records)
    package.mkdir(parents=True, exist_ok=True)
    source = package / INPUT_NAME
    source.write_text(content, encoding="utf-8")
    try:
        rows = colab_embed.load_input(source)
        files = {INPUT_NAME: source, **CODE}
        manifest = {"rows": len(rows), "dataset_version": summary.dataset_version,
                    "sha256": {name: colab_embed.file_hash(path) for name, path in files.items()}}
        with zipfile.ZipFile(package / PACKAGE_NAME, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, path in files.items():
                archive.write(path, name)
            archive.writestr("manifest.json", json.dumps(manifest, indent=1))
    finally:
        source.unlink()  # the zip holds the only copy
    shutil.copyfile(NOTEBOOK, package / NOTEBOOK.name)
    shutil.copyfile(GUIDE, package / GUIDE.name)
    return len(rows)


def check_keys(expected, given):
    """Every post needs exactly one vector created from exactly the stored text."""
    repeated = sum(count - 1 for count in Counter(given).values())
    if repeated:
        raise ValueError(f"{repeated} repeated vector rows")
    expected, given = set(expected), set(given)
    missing, extra = expected - given, given - expected
    changed = {row[:2] for row in missing} & {row[:2] for row in extra}
    if changed:
        raise ValueError(f"text hash differs for {len(changed)} posts")
    if missing or extra:
        raise ValueError(f"vectors do not match the posts: {len(missing)} missing, {len(extra)} extra")


def merge(spark, run, vectors, output):
    """Check everything first, then write a complete new run; the source run is only read."""
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("output already exists; select a new folder")
    summary, posts = _preprocessed(spark, run)
    given, token_counts, values, meta = colab_embed.load(vectors)
    if meta["dataset_version"] != summary.dataset_version:
        raise ValueError("vectors belong to another dataset version")
    expected = [tuple(row) for row in posts.select(*KEYS).collect()]
    if len(set(expected)) != len(expected):
        raise ValueError("the run has several posts with the same source, ID and text")
    check_keys(expected, given)

    version = model_version(meta["model_revision"])
    schema = T.StructType([*[T.StructField(name, T.StringType(), False) for name in KEYS], *EMBEDDING_FIELDS])
    embedded = spark.createDataFrame(
        [(*row, vector.tolist(), MODEL, version, DIMENSION, MAX_LENGTH) for row, vector in zip(given, values)], schema)
    merged = posts.join(embedded, KEYS).select(
        *[name for name in posts.columns if name != "text_sha256"], *[field.name for field in EMBEDDING_FIELDS]).persist()
    try:
        counts = {name: write_verified(spark.read.parquet(f"{run}/{name}"), output, name) for name in COPIED}
        counts["posts"] = write_verified(merged, output, "posts")
        if counts["posts"] != len(expected):
            raise ValueError("merged post count differs from the preprocessed run")
        decisions = spark.read.parquet(f"{run}/decisions")
        counts["statistics"] = write_verified(statistics(decisions, merged, True), output, "statistics")
        final = {**summary.asDict(), "status": "embedded", "tables": json.dumps(counts, sort_keys=True),
                 "embedding_runtimes": json.dumps(meta["runtimes"], sort_keys=True),
                 "truncated_posts": int((token_counts > MAX_LENGTH).sum())}
        spark.createDataFrame([final]).write.mode("errorifexists").parquet(f"{output}/run_summary")
    finally:
        merged.unpersist()
    verify(spark, str(output))
    return final


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    exporting = commands.add_parser("export", help="create the Colab package")
    exporting.add_argument("--package", type=Path, required=True, help="new folder outside the repository")
    merging = commands.add_parser("merge", help="combine downloaded vectors with the preprocessed run")
    merging.add_argument("--vectors", type=Path, required=True)
    merging.add_argument("--output", type=Path, required=True, help="new local folder")
    for command in (exporting, merging):
        command.add_argument("--run", type=Path, required=True, help="completed --preprocess-only output")
    args = parser.parse_args(argv)
    run = str(args.run.resolve())
    if args.command == "export" and args.package.resolve().is_relative_to(ROOT):
        parser.error("--package must be outside the repository")
    if args.command == "merge" and not args.vectors.is_file():
        parser.error("--vectors file not found")
    if not (args.run / "run_summary").is_dir():
        parser.error("--run is not a completed T29 output")
    spark = local_session()
    try:
        if args.command == "export":
            print(f"{export(spark, run, args.package)} posts -> {args.package / PACKAGE_NAME}")
        else:
            final = merge(spark, run, args.vectors, args.output)
            print(f"merged -> {args.output} | posts over {MAX_LENGTH} tokens: {final['truncated_posts']}")
        return 0
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        spark.stop()


if __name__ == "__main__":
    sys.exit(main())
