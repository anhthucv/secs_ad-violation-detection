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
