"""S3A configuration for MinIO with credentials provided only through environment."""

import os
import re
from contextlib import closing
from urllib.parse import unquote, urlsplit

HADOOP_VERSION = "3.5.0"
HADOOP_AWS = f"org.apache.hadoop:hadoop-aws:{HADOOP_VERSION}"


def validate_output(destination: str) -> str:
    url = urlsplit(destination)
    if (url.scheme != "s3a" or not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", url.netloc)
            or not url.path.strip("/") or url.query or url.fragment
            or any(piece in (".", "..") for piece in unquote(url.path).split("/"))):
        raise ValueError("MinIO output must be s3a://bucket/non-empty-prefix")
    return destination.rstrip("/")


def minio_settings() -> dict[str, str]:
    url = os.environ.get("VIETREGGUARD_MINIO_ENDPOINT", "")
    endpoint = urlsplit(url)
    try:
        port = endpoint.port
    except ValueError:
        raise ValueError("VIETREGGUARD_MINIO_ENDPOINT has an invalid port") from None
    if (endpoint.scheme not in ("http", "https") or not endpoint.hostname
            or port == 0 or endpoint.username is not None or endpoint.path not in ("", "/")
            or endpoint.query or endpoint.fragment):
        raise ValueError("VIETREGGUARD_MINIO_ENDPOINT must be an HTTP(S) endpoint without credentials")
    if not all(os.environ.get(name) for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")):
        raise ValueError("AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY are required for MinIO")
    return {
        "fs.s3a.endpoint": url.rstrip("/"),
        "fs.s3a.endpoint.region": os.environ.get("AWS_REGION") or "us-east-1",
        "fs.s3a.path.style.access": "true",
        "fs.s3a.connection.ssl.enabled": str(endpoint.scheme == "https").lower(),
        "fs.s3a.aws.credentials.provider": "software.amazon.awssdk.auth.credentials.EnvironmentVariableCredentialsProvider",
        "fs.s3a.create.conditional.enabled": "false",
        "fs.s3a.change.detection.mode": "none",
        "fs.s3a.connection.establish.timeout": "15s",
        "fs.s3a.connection.timeout": "10s",
        "fs.s3a.connection.request.timeout": "30s",
        "fs.s3a.attempts.maximum": "3",
        "fs.s3a.retry.limit": "2",
    }


def configure_s3a(spark, settings):
    context = spark.sparkContext
    if context._jvm.org.apache.hadoop.util.VersionInfo.getVersion() != HADOOP_VERSION:
        raise ValueError("Spark Hadoop runtime does not match the pinned S3A connector")
    hadoop = context._jsc.hadoopConfiguration()
    for key, value in settings.items():
        hadoop.set(key, value)
    return hadoop


def test_bucket(bucket: str) -> None:
    """Provision only an explicitly named test bucket."""
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError

    validate_output(f"s3a://{bucket}/probe")
    if not bucket.startswith("vietregguard-test-"):
        raise ValueError("test bucket must start with vietregguard-test-")
    settings = minio_settings()
    with closing(boto3.client("s3", endpoint_url=settings["fs.s3a.endpoint"],
                              region_name=settings["fs.s3a.endpoint.region"],
                              config=Config(s3={"addressing_style": "path"}, connect_timeout=5,
                                            read_timeout=10, retries={"mode": "standard", "total_max_attempts": 3}))) as client:
        try:
            client.head_bucket(Bucket=bucket)
        except ClientError as exc:
            if exc.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
                raise
            region = settings["fs.s3a.endpoint.region"]
            location = {} if region == "us-east-1" else {"CreateBucketConfiguration": {"LocationConstraint": region}}
            client.create_bucket(Bucket=bucket, **location)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Provision an isolated VietRegGuard MinIO test bucket.")
    parser.add_argument("bucket")
    args = parser.parse_args()
    test_bucket(args.bucket)
    print(f"Test bucket ready: {args.bucket}")
