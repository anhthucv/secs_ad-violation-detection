"""Read crawler events from Kafka and persist classified records locally."""

import argparse
import json
import os
import sys
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, functions as F, types as T

from streaming.schema import InvalidRecord, OPTIONAL_FIELD_TYPES, parse_record


KAFKA_CONNECTOR = "org.apache.spark:spark-sql-kafka-0-10_2.13:4.3.0"
KAFKA_METADATA = ("topic", "partition", "offset", "timestamp", "timestampType", "key")
CRAWLER_FIELDS = {"post_id": str, "post_text": str, **OPTIONAL_FIELD_TYPES}
PARSED_SCHEMA = T.StructType([
    T.StructField("status", T.StringType(), False),
    T.StructField("error_reason", T.StringType()),
    T.StructField("error_field", T.StringType()),
    T.StructField("crawler", T.StructType([
        T.StructField(name, T.LongType() if kind is int else T.StringType())
        for name, kind in CRAWLER_FIELDS.items()
    ])),
])


def _parse_value(value):
    if value is None:
        return "invalid", "null_kafka_value", None, None

    record = parse_record(bytes(value))
    if isinstance(record, InvalidRecord):
        return "invalid", record.reason, record.field, None

    fields = []
    for name, kind in CRAWLER_FIELDS.items():
        field_value = record.data.get(name)
        if field_value is not None:
            if kind is int and not -(2**63) <= field_value < 2**63:
                return "invalid", "integer_out_of_range", name, None
            if kind is object:
                field_value = json.dumps(field_value, separators=(",", ":"))
        fields.append(field_value)
    return "valid", None, None, tuple(fields)


def parse_messages(messages: DataFrame) -> DataFrame:
    """Keep Kafka metadata and raw bytes alongside typed data or a parse error."""
    parse_value = F.udf(_parse_value, PARSED_SCHEMA, useArrow=False)
    parsed = messages.select(
        *KAFKA_METADATA,
        F.col("value").alias("raw_value"),
        parse_value("value").alias("parsed"),
    )
    return parsed.select(*KAFKA_METADATA, "raw_value", "parsed.*")


def local_session(*, kafka: bool = False) -> SparkSession:
    os.environ["PYSPARK_PYTHON"] = sys.executable
    builder = (
        SparkSession.builder.appName("VietRegGuard SPARK-01")
        .master("local[2]")
        .config("spark.driver.memory", "1g")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.session.timeZone", "UTC")
    )
    if kafka:
        # Optional pre-resolved jars for offline runs. Match the connector above.
        jars = os.environ.get("SPARK_KAFKA_JARS")
        if jars:
            builder = builder.config("spark.jars", jars)
        else:
            builder = builder.config("spark.jars.packages", KAFKA_CONNECTOR)
    return builder.getOrCreate()


def start_query(
    spark: SparkSession,
    *,
    bootstrap_servers: str,
    topic: str,
    output: Path,
    checkpoint: Path,
    starting_offsets: str = "earliest",
    max_offsets_per_trigger: int = 1_000,
    available_now: bool = False,
):
    output = output.resolve()
    checkpoint = checkpoint.resolve()
    if output.is_relative_to(checkpoint) or checkpoint.is_relative_to(output):
        raise ValueError("output and checkpoint must be separate directories")
    if max_offsets_per_trigger < 1:
        raise ValueError("max_offsets_per_trigger must be positive")

    messages = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", bootstrap_servers)
        .option("subscribe", topic)
        .option("startingOffsets", starting_offsets)
        .option("maxOffsetsPerTrigger", max_offsets_per_trigger)
        .load()
    )
    # One file sink commits both outcomes in the same micro-batch.
    writer = (
        parse_messages(messages).writeStream.format("parquet")
        .outputMode("append")
        .partitionBy("status")
        .option("checkpointLocation", str(checkpoint))
    )
    if available_now:
        writer = writer.trigger(availableNow=True)
    else:
        writer = writer.trigger(processingTime="5 seconds")
    return writer.start(str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-servers", default=os.environ.get("KAFKA_BOOTSTRAP_SERVERS") or "localhost:9092")
    parser.add_argument("--topic", default="posts.raw")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--starting-offsets", choices=("earliest", "latest"), default="earliest")
    parser.add_argument("--max-offsets-per-trigger", type=int, default=1_000)
    parser.add_argument("--available-now", action="store_true")
    args = parser.parse_args()
    spark = local_session(kafka=True)
    try:
        query = start_query(spark, **vars(args))
        try:
            query.awaitTermination()
        except KeyboardInterrupt:
            query.stop()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
