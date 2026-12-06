import argparse
import logging
import os
from pathlib import Path

from .checkpoint import CheckpointError
from .ingestion import Counts, IngestionError, ingest


LOGGER = logging.getLogger(__name__)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Publish raw JSONL objects to Kafka.")
    parser.add_argument("--input", required=True, type=Path, help="path to an append-only UTF-8 JSONL file")
    parser.add_argument("--topic", default="posts.raw")
    parser.add_argument("--bootstrap-servers", default=os.environ.get("KAFKA_BOOTSTRAP_SERVERS") or "localhost:9092")
    parser.add_argument("--dry-run", action="store_true", help="validate from byte 0 without Kafka or checkpoint writes")
    parser.add_argument("--replay", action="store_true", help="publish from byte 0 and replace progress as records are acknowledged")
    parser.add_argument("--adapt", action="store_true", help="convert crawler rows to Post Event v0.2.0 via adapter")
    parser.add_argument("--replay-run-id", default=None, help="replay_run_id assigned when --adapt is enabled")
    parser.add_argument("--media-uri-prefix", default=None, help="optional URI prefix for media_items when --adapt is enabled")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    counts = Counts()
    error = None
    try:
        ingest(
            args.input,
            args.topic,
            args.bootstrap_servers,
            dry_run=args.dry_run,
            replay=args.replay,
            counts=counts,
            adapt=args.adapt,
            replay_run_id=args.replay_run_id,
            media_uri_prefix=args.media_uri_prefix,
        )
    except (OSError, IngestionError, CheckpointError) as exc:
        error = exc
        LOGGER.error("%s", exc)
    print(" ".join(f"{name}={value}" for name, value in vars(counts).items()))
    if error:
        return 1
    if counts.skipped:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
