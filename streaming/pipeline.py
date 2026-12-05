"""Run the enriched VietRegGuard pipeline with its own Parquet and checkpoint."""

import argparse
import fcntl
import json
import os
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path

from streaming.candidates import load_rule, route_candidates
from streaming.dictionary import file_payload, parse_snapshot, redis_snapshot
from streaming.enrichment import enrich_phrases
from streaming.job import local_session, parse_messages, read_kafka, write_parquet
from streaming.ner import verified_bundle
from streaming.s3a import configure_s3a, minio_settings, validate_output
from streaming.spark_ner import enrich_ner


@contextmanager
def exclusive_lock(path, resource):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"{resource} is already in use") from None
        yield


def latest_batch(names):
    batches = (name.removesuffix(".compact") for name in names)
    return max((int(batch) for batch in batches if batch.isascii() and batch.isdecimal()), default=-1)


@contextmanager
def checkpoint_contract(checkpoint, contract, output_exists, sink_batch=None, *, local_output=None):
    checkpoint.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        locks.enter_context(exclusive_lock(checkpoint / "vietregguard.lock", "checkpoint"))
        if local_output is not None:
            local_output.parent.mkdir(parents=True, exist_ok=True)
            output_lock = local_output.with_name(f".{local_output.name}.vietregguard.lock")
            locks.enter_context(exclusive_lock(output_lock, "output"))
        manifest = checkpoint / "vietregguard-pipeline.json"
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != contract:
                raise ValueError("pipeline configuration differs from checkpoint")
            committed = latest_batch(entry.name for entry in (checkpoint / "commits").glob("*"))
            if committed >= 0:
                if not output_exists():
                    raise ValueError("committed checkpoint output is missing")
                if sink_batch is not None and sink_batch() < committed:
                    raise ValueError("output metadata is behind the committed checkpoint")
        else:
            if (checkpoint / "metadata").exists() or output_exists():
                raise ValueError("use a new enriched output and checkpoint pair")
            pending = checkpoint / "vietregguard-pipeline.pending"
            pending.write_text(json.dumps(contract, sort_keys=True) + "\n", encoding="utf-8")
            pending.replace(manifest)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-servers", default=os.environ.get("KAFKA_BOOTSTRAP_SERVERS") or "localhost:9092")
    parser.add_argument("--topic", default="posts.raw")
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--starting-offsets", choices=("earliest", "latest"), default="earliest")
    parser.add_argument("--max-offsets-per-trigger", type=int, default=100)
    parser.add_argument("--available-now", action="store_true")
    dictionaries = parser.add_mutually_exclusive_group(required=True)
    dictionaries.add_argument("--dictionary", type=Path)
    dictionaries.add_argument("--redis-version")
    parser.add_argument("--ner", action="store_true", help="Include NER output even without a model.")
    parser.add_argument("--model-bundle", type=Path)
    parser.add_argument("--candidate-rule", type=Path, help="Enable candidate routing with this versioned JSON rule.")
    args = parser.parse_args()

    if "://" in args.checkpoint:
        parser.error("checkpoint must be on a persistent local filesystem")
    checkpoint = Path(args.checkpoint).resolve()
    remote = args.output.startswith("s3a://")
    if remote:
        output = validate_output(args.output)
        settings = minio_settings()
    else:
        if "://" in args.output:
            parser.error("output must be a local path or s3a:// destination")
        output = Path(args.output).resolve()
        if output.is_relative_to(checkpoint) or checkpoint.is_relative_to(output):
            parser.error("output and checkpoint must be separate")
    snapshot = (parse_snapshot(file_payload(args.dictionary)) if args.dictionary
                else redis_snapshot(args.redis_version))
    contract = {
        "schema": 1, "output": str(output), "bootstrap": args.bootstrap_servers,
        "topic": args.topic, "dictionary_sha256": snapshot.digest,
    }
    try:
        bundle = verified_bundle(args.model_bundle) if args.model_bundle else None
    except (OSError, ValueError) as exc:
        parser.error(f"invalid --model-bundle: {exc}")
    rule = load_rule(args.candidate_rule) if args.candidate_rule else None
    if args.ner or bundle is not None or rule is not None:
        contract["ner_sha256"] = bundle.digest if bundle else None
    if rule is not None:
        if not set(rule.phrase_ids) <= {phrase.id for phrase, _ in snapshot.phrases}:
            parser.error("candidate rule refers to a phrase ID absent from the dictionary")
        contract["candidate_rule"] = json.loads(json.dumps(asdict(rule)))
    if remote:
        contract["endpoint"] = settings["fs.s3a.endpoint"]
        contract["region"] = settings["fs.s3a.endpoint.region"]

    spark = local_session(kafka=True, s3a=remote)
    try:
        if remote:
            jvm = spark.sparkContext._jvm
            hadoop = configure_s3a(spark, settings)
            destination = jvm.org.apache.hadoop.fs.Path(output)
            filesystem = destination.getFileSystem(hadoop)
            log_path = jvm.org.apache.hadoop.fs.Path(destination, "_spark_metadata")

            def output_exists():
                return filesystem.exists(destination)

            def sink_batch():
                if not filesystem.exists(log_path):
                    return -1
                return latest_batch(entry.getPath().getName() for entry in filesystem.listStatus(log_path))
        else:
            output_exists = output.exists

            def sink_batch():
                return latest_batch(entry.name for entry in (output / "_spark_metadata").glob("*"))
        with checkpoint_contract(checkpoint, contract, output_exists, sink_batch,
                                 local_output=None if remote else output):
            print(f"Loaded dictionary version={snapshot.version}", flush=True)
            messages = read_kafka(spark, args.bootstrap_servers, args.topic,
                                  args.starting_offsets, args.max_offsets_per_trigger)
            enriched = enrich_phrases(parse_messages(messages), snapshot)
            if "ner_sha256" in contract:
                enriched = enrich_ner(enriched, bundle)
            partition = "status"
            if rule is not None:
                enriched = route_candidates(enriched, rule)
                partition = "route"
            query = write_parquet(enriched, output, checkpoint, args.available_now, partition)
            try:
                query.awaitTermination()
                for batch in query.recentProgress:
                    print(f"batch={batch['batchId']} rows={batch['numInputRows']}", flush=True)
            except KeyboardInterrupt:
                query.stop()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
