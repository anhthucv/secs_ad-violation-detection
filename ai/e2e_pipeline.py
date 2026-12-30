"""End-to-End Pipeline Bridge connecting Spark Parquet/MinIO -> Stage 3 -> Stage 5+6 -> Spring Boot Backend.

Subcommands:
  export-candidates  Khớp nối 1: Read Spark Parquet/MinIO output, filter `route=candidate`, write Stage 3 JSONL.
  score-and-push     Khớp nối 2: Read Stage 3 claims JSONL, run Tier-A/Tier-B+Guardrail per post, build
                     Prediction Event v0.1.0, and POST `/api/v1/predictions` to Spring Boot Backend.
  run                Run the full E2E chain (`export-candidates` -> Stage 3 -> `score-and-push`) and write
                     `e2e_trace_summary.json` tracking `post_id` across every stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import ProxyHandler, Request, build_opener, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.stage6.guardrail import build_prediction_event_v010, verify_and_guardrail  # noqa: E402

_OPTIONAL_EVENT_FIELDS: tuple[str, ...] = (
    "platform",
    "source_post_id",
    "post_date",
    "post_url",
    "publisher_id",
    "publisher_name",
    "publisher_url",
    "landing_page_url",
    "crawled_at",
    "ingested_at",
    "ocr_text",
    "transcript_text",
)
_HIVE_PART_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.+)$")
_HTTP_MAX_RETRIES = 2
_HTTP_RETRY_DELAY_SECONDS = 1.0


def _parse_csv_set(raw: str | None) -> set[str] | None:
    if raw is None:
        return None
    items = {part.strip() for part in raw.split(",") if part.strip()}
    return items or None


def _parse_routes(raw: str | None) -> set[str] | None:
    """Return lowercase route filter set, or `None` when all routes are accepted."""
    if not raw or raw.strip().lower() == "all":
        return None
    items = {part.strip().lower() for part in raw.split(",") if part.strip()}
    return items or None


def make_event_id(replay_run_id: str, post_id: str, max_len: int = 120) -> str:
    """Create a deterministic, idempotent Prediction Event ID (`<= 120` chars, no whitespace)."""
    run_clean = re.sub(r"\s+", "_", (replay_run_id or "run-e2e").strip())
    post_clean = re.sub(r"\s+", "_", (post_id or "unknown").strip())
    candidate = f"pred-{run_clean}-{post_clean}"
    if len(candidate) <= max_len:
        return candidate
    digest = hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:12]
    prefix_budget = max(1, max_len - len(digest) - 1)
    return f"{candidate[:prefix_budget]}-{digest}"


def compute_overall_triage_status(prediction_event: dict[str, Any]) -> str:
    """Match Spring Boot `PredictionHitlService` triage rollup across checks."""
    statuses = {str(chk.get("status") or "") for chk in (prediction_event.get("checks") or [])}
    if "FLAGGED" in statuses:
        return "FLAGGED"
    if "INDETERMINATE" in statuses:
        return "INDETERMINATE"
    if "ERROR" in statuses:
        return "ERROR"
    return "NOT_FLAGGED"


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as fin:
        for line in fin:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _read_done_ids(out_jsonl: Path) -> set[str]:
    """Return already-written `post_id`s from `out_jsonl`, repairing an interrupted trailing line."""
    if not out_jsonl.is_file():
        return set()
    data = out_jsonl.read_bytes()
    if not data:
        return set()
    *lines, tail = data.split(b"\n")
    done: set[str] = set()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            done.add(str(json.loads(line)["post_id"]))
        except (ValueError, KeyError, TypeError):
            raise ValueError(f"{out_jsonl}: line {number} is not valid JSON with post_id") from None
    if tail:
        try:
            done.add(str(json.loads(tail)["post_id"]))
        except (ValueError, KeyError, TypeError):
            with out_jsonl.open("r+b") as fout:
                fout.truncate(len(data) - len(tail))
        else:
            with out_jsonl.open("ab") as fout:
                fout.write(b"\n")
    return done


def _normalize_media_items(raw_items: Any) -> list[dict[str, str]]:
    if not isinstance(raw_items, list):
        return []
    out: list[dict[str, str]] = []
    for item in raw_items:
        if isinstance(item, dict):
            mtype = str(item.get("type") or "").strip()
            mpath = str(item.get("path") or "").strip()
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            mtype = str(item[0] or "").strip()
            mpath = str(item[1] or "").strip()
        else:
            continue
        if mtype and mpath:
            out.append({"type": mtype, "path": mpath})
    return out


def _decode_raw_value(raw_value: Any) -> dict[str, Any] | None:
    if raw_value is None:
        return None
    if isinstance(raw_value, (bytes, bytearray, memoryview)):
        try:
            raw_text = bytes(raw_value).decode("utf-8")
        except UnicodeDecodeError:
            return None
    elif isinstance(raw_value, str):
        raw_text = raw_value
    else:
        return None
    try:
        parsed = json.loads(raw_text)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _hive_partitions_from_path(file_path: Path, root_dir: Path) -> dict[str, str]:
    partitions: dict[str, str] = {}
    try:
        rel_parts = file_path.relative_to(root_dir).parts[:-1]
    except ValueError:
        rel_parts = file_path.parent.parts
    for part in rel_parts:
        match = _HIVE_PART_RE.match(part)
        if match:
            partitions[match.group(1)] = match.group(2)
    return partitions


def _parse_s3_prefix(uri: str) -> tuple[str, str]:
    for scheme in ("s3a://", "s3://"):
        if uri.startswith(scheme):
            rest = uri[len(scheme):]
            bucket, _, prefix = rest.partition("/")
            if not bucket:
                raise ValueError(f"Invalid S3/MinIO URI (missing bucket): {uri}")
            return bucket, prefix.lstrip("/")
    raise ValueError(f"Unsupported remote URI scheme: {uri}")


def _s3_client(endpoint: str | None, access_key: str | None, secret_key: str | None) -> Any:
    import boto3  # type: ignore[import-not-found]

    ep = (endpoint or os.environ.get("VIETREGGUARD_MINIO_ENDPOINT") or os.environ.get("MINIO_ENDPOINT") or "").strip()
    ak = (access_key or os.environ.get("AWS_ACCESS_KEY_ID") or os.environ.get("MINIO_ACCESS_KEY") or "").strip()
    sk = (secret_key or os.environ.get("AWS_SECRET_ACCESS_KEY") or os.environ.get("MINIO_SECRET_KEY") or "").strip()
    kwargs: dict[str, Any] = {}
    if ep:
        kwargs["endpoint_url"] = ep
    if ak:
        kwargs["aws_access_key_id"] = ak
    if sk:
        kwargs["aws_secret_access_key"] = sk
    return boto3.client("s3", **kwargs)


def _download_s3_parquet_prefix(
    uri: str,
    dest_dir: Path,
    *,
    endpoint: str | None = None,
    access_key: str | None = None,
    secret_key: str | None = None,
) -> int:
    bucket, prefix = _parse_s3_prefix(uri)
    client = _s3_client(endpoint, access_key, secret_key)
    paginator = client.get_paginator("list_objects_v2")
    downloaded = 0
    prefix_norm = prefix.rstrip("/") + "/" if prefix and not prefix.endswith(".parquet") else prefix
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents") or []:
            key = str(obj.get("Key") or "")
            if not key.endswith(".parquet"):
                continue
            if prefix and not prefix.endswith(".parquet") and key.startswith(prefix_norm):
                rel_key = key[len(prefix_norm):]
            else:
                rel_key = Path(key).name
            local_file = dest_dir / rel_key
            local_file.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(bucket, key, str(local_file))
            downloaded += 1
    return downloaded


def _read_parquet_rows_from_local(parquet_path: Path) -> list[dict[str, Any]]:
    """Read Parquet rows lazily via PyArrow (preferred) or PySpark fallback."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet path not found: {parquet_path}")

    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError:
        pq = None

    if pq is not None:
        files = [parquet_path] if parquet_path.is_file() else sorted(parquet_path.rglob("*.parquet"))
        root_dir = parquet_path.parent if parquet_path.is_file() else parquet_path
        rows: list[dict[str, Any]] = []
        for fpath in files:
            part_cols = _hive_partitions_from_path(fpath, root_dir)
            table = pq.read_table(fpath)
            for rec in table.to_pylist():
                for col_name, col_val in part_cols.items():
                    if col_name not in rec or rec[col_name] is None:
                        rec[col_name] = col_val
                rows.append(rec)
        return rows

    try:
        from pyspark.sql import SparkSession  # type: ignore[import-not-found]
    except ImportError:
        raise RuntimeError(
            "Reading Parquet requires 'pyarrow' (pip install pyarrow) or 'pyspark'."
        ) from None

    spark = (
        SparkSession.builder.appName("VietRegGuard E2E Parquet Reader")
        .master("local[1]")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    try:
        df = spark.read.parquet(str(parquet_path))
        return [row.asDict(recursive=True) for row in df.toLocalIterator()]
    finally:
        spark.stop()


def load_spark_parquet_rows(
    parquet_input: str,
    *,
    minio_endpoint: str | None = None,
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
) -> list[dict[str, Any]]:
    """Load Spark Parquet rows from a local path or `s3://` / `s3a://` MinIO prefix."""
    if parquet_input.startswith(("s3://", "s3a://")):
        with tempfile.TemporaryDirectory(prefix="vietregguard_pq_") as tmp:
            tmp_dir = Path(tmp)
            count = _download_s3_parquet_prefix(
                parquet_input,
                tmp_dir,
                endpoint=minio_endpoint,
                access_key=aws_access_key_id,
                secret_key=aws_secret_access_key,
            )
            if count == 0:
                return []
            return _read_parquet_rows_from_local(tmp_dir)
    return _read_parquet_rows_from_local(Path(parquet_input))


def extract_stage3_post_from_spark_row(
    row: dict[str, Any],
    *,
    default_route: str | None = None,
) -> dict[str, Any] | None:
    """Flatten one Spark Streaming Parquet row into a Stage 3-ready post dict."""
    event: dict[str, Any] | None = None
    raw_event = row.get("event")
    if isinstance(raw_event, dict):
        event = raw_event
    elif raw_event is not None and hasattr(raw_event, "asDict"):
        event = raw_event.asDict(recursive=True)
    if not event:
        event = _decode_raw_value(row.get("raw_value"))
    if not isinstance(event, dict):
        return None

    post_id = str(event.get("post_id") or row.get("post_id") or "").strip()
    if not post_id:
        return None

    media_items = _normalize_media_items(event.get("media_items"))
    content_type = str(event.get("content_type") or "").strip()
    if not content_type:
        kinds = {item["type"] for item in media_items}
        content_type = "_".join(["text", *(k for k in ("image", "video") if k in kinds)])

    out: dict[str, Any] = {
        "post_id": post_id,
        "post_text": str(event.get("post_text") or ""),
        "content_type": content_type,
        "media_items": media_items,
    }
    source_event_id = str(event.get("event_id") or event.get("source_event_id") or row.get("event_id") or "").strip()
    if source_event_id:
        out["source_event_id"] = source_event_id
    replay_run_id = str(event.get("replay_run_id") or row.get("replay_run_id") or "").strip()
    if replay_run_id:
        out["replay_run_id"] = replay_run_id

    for field in _OPTIONAL_EVENT_FIELDS:
        val = event.get(field)
        if val is not None and val != "":
            out[field] = val

    spark_route = row.get("route")
    if spark_route is None or str(spark_route).strip() == "":
        spark_route = default_route
    if spark_route is not None and str(spark_route).strip():
        out["spark_route"] = str(spark_route).strip()

    for src_col, dst_col in (
        ("candidate_reason", "candidate_reason"),
        ("candidate_rule_version", "candidate_rule_version"),
        ("topic", "kafka_topic"),
        ("partition", "kafka_partition"),
        ("offset", "kafka_offset"),
    ):
        val = row.get(src_col)
        if val is not None:
            out[dst_col] = val
    return out


def _kafka_sort_key(post: dict[str, Any], seq_idx: int) -> tuple[int, int, int]:
    partition = post.get("kafka_partition")
    offset = post.get("kafka_offset")
    has_kafka = 1 if (isinstance(partition, int) and isinstance(offset, int)) else 0
    return (has_kafka, int(offset) if isinstance(offset, int) else -1, seq_idx)


def export_candidates_from_parquet(
    *,
    parquet_input: str,
    out_jsonl: Path,
    routes: str | None = "candidate",
    post_ids: set[str] | None = None,
    limit: int | None = None,
    include_invalid: bool = False,
    minio_endpoint: str | None = None,
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
    rows_override: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Khớp nối 1: filter Spark Parquet rows and write Stage 3-ready JSONL."""
    raw_rows = (
        rows_override
        if rows_override is not None
        else load_spark_parquet_rows(
            parquet_input,
            minio_endpoint=minio_endpoint,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
        )
    )
    allowed_routes = _parse_routes(routes)
    by_route: Counter[str] = Counter()
    skipped_status = 0
    skipped_route = 0
    skipped_post_filter = 0
    skipped_unparseable = 0

    dedup: dict[str, tuple[tuple[int, int, int], dict[str, Any]]] = {}
    for idx, row in enumerate(raw_rows):
        status = str(row.get("status") or "").strip().lower()
        if not include_invalid and status and status != "valid":
            skipped_status += 1
            continue
        row_route = str(row.get("route") or "").strip().lower()
        if allowed_routes is not None and row_route not in allowed_routes:
            skipped_route += 1
            continue
        post = extract_stage3_post_from_spark_row(row)
        if post is None:
            skipped_unparseable += 1
            continue
        pid = post["post_id"]
        if post_ids is not None and pid not in post_ids:
            skipped_post_filter += 1
            continue
        key = _kafka_sort_key(post, idx)
        prev = dedup.get(pid)
        if prev is None or key >= prev[0]:
            dedup[pid] = (key, post)

    selected = [entry[1] for entry in dedup.values()]
    selected.sort(key=lambda p: str(p["post_id"]))
    if limit is not None:
        selected = selected[: max(0, limit)]

    for post in selected:
        by_route[str(post.get("spark_route") or "unknown")] += 1

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8", newline="\n") as fout:
        for post in selected:
            fout.write(json.dumps(post, ensure_ascii=False) + "\n")

    return {
        "parquet_input": parquet_input,
        "out_jsonl": str(out_jsonl),
        "rows_read": len(raw_rows),
        "posts_exported": len(selected),
        "exported_post_ids": [p["post_id"] for p in selected],
        "duplicates_collapsed": max(0, len(raw_rows) - skipped_status - skipped_route - skipped_post_filter - skipped_unparseable - len(dedup)),
        "skipped_status": skipped_status,
        "skipped_route": skipped_route,
        "skipped_post_filter": skipped_post_filter,
        "skipped_unparseable": skipped_unparseable,
        "by_route": dict(by_route),
    }


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_NO_PROXY_OPENER = build_opener(ProxyHandler({}))


def _open_url(req: Request, timeout: float) -> Any:
    if (urlsplit(req.full_url).hostname or "").lower() in _LOOPBACK_HOSTS:
        return _NO_PROXY_OPENER.open(req, timeout=timeout)
    return urlopen(req, timeout=timeout)


def _http_json_request(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> tuple[int | None, Any, str | None]:
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with _open_url(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(raw) if raw.strip() else None
            except ValueError:
                body = raw
            return int(resp.getcode()), body, None
    except HTTPError as exc:
        raw = ""
        try:
            raw = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        return int(exc.code), None, f"HTTPError {exc.code}: {raw}".strip()
    except (URLError, TimeoutError, OSError) as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def push_prediction_to_backend(
    backend_url: str,
    prediction_event: dict[str, Any],
    *,
    timeout: float = 30.0,
    verify_db: bool = False,
    max_retries: int = _HTTP_MAX_RETRIES,
    retry_delay: float = _HTTP_RETRY_DELAY_SECONDS,
) -> dict[str, Any]:
    """POST `prediction_event` to Spring Boot `/api/v1/predictions` with transient retry."""
    base = backend_url.rstrip("/")
    post_url = f"{base}/api/v1/predictions"

    status: int | None = None
    err: str | None = None
    for attempt in range(max_retries + 1):
        status, _, err = _http_json_request(post_url, method="POST", payload=prediction_event, timeout=timeout)
        if status is not None:
            # Server responded (2xx, 4xx, or 5xx): only retry network/timeout failures.
            break
        if attempt < max_retries:
            time.sleep(retry_delay)

    pushed = status in (200, 201)
    verified: bool | None = None
    verify_status: int | None = None
    verify_error: str | None = None
    if verify_db and pushed:
        event_id = quote(str(prediction_event["event_id"]), safe="")
        get_url = f"{base}/api/v1/predictions/{event_id}"
        verify_status, _, verify_error = _http_json_request(get_url, method="GET", timeout=timeout)
        verified = verify_status == 200

    return {
        "pushed": pushed,
        "backend_http_status": status,
        "backend_error": None if pushed else err,
        "backend_verified": verified,
        "backend_verify_status": verify_status,
        "backend_verify_error": None if verified in (True, None) else verify_error,
    }


def _evaluate_claim_in_process(
    row: dict[str, Any],
    *,
    tier_a_classifier: Any = None,
    tier_b_agent: Any = None,
    skip_tier_b: bool = False,
) -> dict[str, Any]:
    if tier_a_classifier is not None:
        ta = tier_a_classifier.predict_batch([row])[0]
        if ta["decision"] == "COMPLIANT":
            return {
                **row,
                "pred_label": "COMPLIANT",
                "reason": f"Tier-A CPU ONNX cleared (p_flag={ta['p_flag']:.4f})",
                "citations": [],
                "retrieved_contexts": [],
                "verified_citations": [],
                "guardrail_passed": True,
                "guardrail_reason": None,
                "total_tokens": 0,
                "escalated_to_tier_b": False,
                "tier_a_p_flag": ta["p_flag"],
            }
        row = {**row, "tier_a_p_flag": ta["p_flag"]}

    if skip_tier_b or tier_b_agent is None:
        return {
            **row,
            "pred_label": "NEI",
            "reason": "Tier-A flagged; Tier-B skipped (--skip-tier-b)",
            "citations": [],
            "retrieved_contexts": [],
            "verified_citations": [],
            "guardrail_passed": True,
            "guardrail_reason": None,
            "total_tokens": 0,
            "escalated_to_tier_b": False,
        }

    raw_b = tier_b_agent.evaluate_claim(row)
    guarded = verify_and_guardrail(raw_b)
    guarded["escalated_to_tier_b"] = True
    return guarded


def score_post_claims(
    post_record: dict[str, Any],
    *,
    replay_run_id: str = "run-e2e",
    tier_a_classifier: Any = None,
    tier_b_agent: Any = None,
    skip_tier_b: bool = False,
    stage6_url: str | None = None,
    model_version: str = "cascade-tier-a-b-v0.1.0",
    http_timeout: float = 30.0,
) -> dict[str, Any]:
    """Evaluate all claims of one Stage 3 post record and build ONE Prediction Event v0.1.0."""
    post_id = str(post_record.get("post_id") or "").strip()
    if not post_id:
        raise ValueError("Stage 3 record is missing post_id")
    source_event_id = str(
        post_record.get("source_event_id") or post_record.get("event_id") or f"evt-{post_id}"
    ).strip()
    effective_replay = str(post_record.get("replay_run_id") or replay_run_id or "run-e2e").strip()
    event_id = make_event_id(effective_replay, post_id)

    raw_claims = post_record.get("claims") or []
    t0 = time.perf_counter()

    if stage6_url:
        payload_claims = [
            {
                "claim_id": str(c.get("claim_id") or f"C{idx}"),
                "claim_text": str(c.get("claim_text") or "").strip(),
                "claim_source": str(c.get("claim_source") or "post_text"),
            }
            for idx, c in enumerate(raw_claims, start=1)
            if isinstance(c, dict) and str(c.get("claim_text") or "").strip()
        ]
        url = f"{stage6_url.rstrip('/')}/predict-post"
        status, body, err = _http_json_request(
            url,
            method="POST",
            payload={
                "post_id": post_id,
                "claims": payload_claims,
                "platform": post_record.get("platform"),
                "product_category": post_record.get("product_category"),
                "domain": post_record.get("domain"),
                "source_event_id": source_event_id,
                "replay_run_id": effective_replay,
                "event_id": event_id,
            },
            timeout=http_timeout,
        )
        if status != 200 or not isinstance(body, dict) or "prediction_event" not in body:
            raise RuntimeError(f"Stage 6 /predict-post failed for {post_id}: status={status} err={err}")
        prediction_event = body["prediction_event"]
        claim_results = body.get("claim_results") or []
    else:
        claim_results = []
        for idx, claim in enumerate(raw_claims, start=1):
            if not isinstance(claim, dict):
                continue
            text = str(claim.get("claim_text") or "").strip()
            if not text:
                continue
            row = {
                "post_id": post_id,
                "claim_id": str(claim.get("claim_id") or f"C{idx}"),
                "claim_text": text,
                "claim_source": str(claim.get("claim_source") or "post_text"),
                "platform": post_record.get("platform"),
                "product_category": post_record.get("product_category"),
                "domain": post_record.get("domain"),
                "source_event_id": source_event_id,
                "replay_run_id": effective_replay,
            }
            claim_results.append(
                _evaluate_claim_in_process(
                    row,
                    tier_a_classifier=tier_a_classifier,
                    tier_b_agent=tier_b_agent,
                    skip_tier_b=skip_tier_b,
                )
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        prediction_event = build_prediction_event_v010(
            post_id=post_id,
            source_event_id=source_event_id,
            replay_run_id=effective_replay,
            guarded_results=claim_results,
            model_version=model_version,
            processing_time_ms=elapsed_ms,
            event_id=event_id,
        )

    escalated = sum(1 for r in claim_results if r.get("escalated_to_tier_b"))
    cleared_a = sum(1 for r in claim_results if r.get("escalated_to_tier_b") is False and r.get("pred_label") == "COMPLIANT")
    downgraded = sum(1 for r in claim_results if r.get("guardrail_passed") is False)
    return {
        "post_id": post_id,
        "event_id": prediction_event["event_id"],
        "source_event_id": source_event_id,
        "replay_run_id": effective_replay,
        "overall_triage_status": compute_overall_triage_status(prediction_event),
        "claim_count": len(claim_results),
        "tier_a_cleared_count": cleared_a,
        "tier_b_escalated_count": escalated,
        "guardrail_downgraded_count": downgraded,
        "claim_results": claim_results,
        "prediction_event": prediction_event,
    }


def _build_default_tier_a(bundle_dir: str | None) -> Any:
    if not bundle_dir:
        return None
    from ai.stage5.inference import TierAClassifier

    return TierAClassifier(Path(bundle_dir))


def _build_default_tier_b(
    *,
    llm_backend: str,
    vllm_base_url: str,
    vllm_model: str,
    vllm_api_key: str,
    gemini_model: str,
    gemini_api_key: str,
    rag_url: str | None,
    qdrant_url: str | None,
    qdrant_path: str | None,
    embed_device: str,
) -> Any:
    from ai.rag.hybrid_retriever import HybridLegalRetriever
    from ai.stage5.tier_b_agent import TierBAgent

    clean_rag_url = (rag_url or "").strip() or None
    retriever = (
        None
        if clean_rag_url
        else HybridLegalRetriever(
            qdrant_url=qdrant_url or None,
            qdrant_path=qdrant_path or None,
            embed_device=embed_device,
        )
    )
    return TierBAgent(
        retriever=retriever,
        rag_url=clean_rag_url,
        llm_backend=llm_backend,
        vllm_base_url=vllm_base_url,
        vllm_model=vllm_model,
        vllm_api_key=vllm_api_key,
        gemini_model=gemini_model,
        gemini_api_key=gemini_api_key,
    )


def score_and_push_claims(
    *,
    claims_jsonl: Path,
    out_jsonl: Path,
    summary_json: Path | None = None,
    post_ids: set[str] | None = None,
    limit: int | None = None,
    resume: bool = False,
    replay_run_id: str = "run-e2e",
    tier_a_bundle: str | None = None,
    tier_a_classifier: Any = None,
    tier_b_agent: Any = None,
    skip_tier_b: bool = False,
    llm_backend: str = "vllm",
    vllm_base_url: str = "http://127.0.0.1:8000/v1",
    vllm_model: str = "Qwen/Qwen2.5-7B-Instruct-AWQ",
    vllm_api_key: str = "EMPTY",
    gemini_model: str = "gemini-2.5-flash",
    gemini_api_key: str = "",
    rag_url: str | None = None,
    qdrant_url: str | None = None,
    qdrant_path: str | None = None,
    embed_device: str = "cpu",
    stage6_url: str | None = None,
    model_version: str = "cascade-tier-a-b-v0.1.0",
    backend_url: str | None = None,
    dry_run: bool = False,
    verify_db: bool = False,
    http_timeout: float = 30.0,
) -> dict[str, Any]:
    """Khớp nối 2: score Stage 3 claims per post and optionally push v0.1.0 events to Backend."""
    if not claims_jsonl.is_file():
        raise FileNotFoundError(f"Claims JSONL not found: {claims_jsonl}")
    if not resume and out_jsonl.exists() and out_jsonl.stat().st_size > 0:
        raise FileExistsError(f"{out_jsonl} already has data. Use --resume or another --out-jsonl")

    all_records = _load_jsonl(claims_jsonl)
    if post_ids is not None:
        all_records = [r for r in all_records if str(r.get("post_id") or "") in post_ids]
    if limit is not None:
        all_records = all_records[: max(0, limit)]

    done = _read_done_ids(out_jsonl) if resume else set()
    todo = [r for r in all_records if str(r.get("post_id") or "") not in done]

    active_tier_a = tier_a_classifier
    active_tier_b = tier_b_agent
    if not stage6_url:
        if active_tier_a is None and tier_a_bundle:
            active_tier_a = _build_default_tier_a(tier_a_bundle)
        if active_tier_b is None and not skip_tier_b and todo:
            active_tier_b = _build_default_tier_b(
                llm_backend=llm_backend,
                vllm_base_url=vllm_base_url,
                vllm_model=vllm_model,
                vllm_api_key=vllm_api_key,
                gemini_model=gemini_model,
                gemini_api_key=gemini_api_key,
                rag_url=rag_url,
                qdrant_url=qdrant_url,
                qdrant_path=qdrant_path,
                embed_device=embed_device,
            )

    effective_backend_url = "" if dry_run else (backend_url or "").strip()
    by_triage: Counter[str] = Counter()
    pushed_count = 0
    verified_count = 0
    backend_failed_count = 0
    score_errors: list[dict[str, str]] = []
    processed_ids: list[str] = []
    pushed_ids: list[str] = []
    verified_ids: list[str] = []
    total_claims = 0
    total_escalated = 0
    total_cleared_a = 0
    total_downgraded = 0

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("a", encoding="utf-8", newline="\n") as fout:
        for rec in todo:
            pid = str(rec.get("post_id") or "")
            try:
                scored = score_post_claims(
                    rec,
                    replay_run_id=replay_run_id,
                    tier_a_classifier=active_tier_a,
                    tier_b_agent=active_tier_b,
                    skip_tier_b=skip_tier_b,
                    stage6_url=stage6_url,
                    model_version=model_version,
                    http_timeout=http_timeout,
                )
            except Exception as exc:
                score_errors.append({"post_id": pid, "error": f"{type(exc).__name__}: {exc}"})
                continue

            if effective_backend_url:
                push_res = push_prediction_to_backend(
                    effective_backend_url,
                    scored["prediction_event"],
                    timeout=http_timeout,
                    verify_db=verify_db,
                )
                scored.update(push_res)
                if push_res["pushed"]:
                    pushed_count += 1
                    pushed_ids.append(pid)
                    if push_res["backend_verified"] is True:
                        verified_count += 1
                        verified_ids.append(pid)
                else:
                    backend_failed_count += 1
            else:
                scored.update(
                    {
                        "pushed": False,
                        "backend_http_status": None,
                        "backend_error": None,
                        "backend_verified": None,
                    }
                )

            fout.write(json.dumps(scored, ensure_ascii=False) + "\n")
            fout.flush()

            processed_ids.append(pid)
            by_triage[scored["overall_triage_status"]] += 1
            total_claims += int(scored["claim_count"])
            total_escalated += int(scored["tier_b_escalated_count"])
            total_cleared_a += int(scored["tier_a_cleared_count"])
            total_downgraded += int(scored["guardrail_downgraded_count"])

    summary: dict[str, Any] = {
        "claims_jsonl": str(claims_jsonl),
        "out_jsonl": str(out_jsonl),
        "backend_url": effective_backend_url or None,
        "dry_run": bool(dry_run or not effective_backend_url),
        "posts_total": len(all_records),
        "posts_skipped_resume": len(all_records) - len(todo),
        "posts_processed": len(processed_ids),
        "processed_post_ids": processed_ids,
        "score_error_count": len(score_errors),
        "score_errors": score_errors,
        "total_claims": total_claims,
        "tier_a_cleared_count": total_cleared_a,
        "tier_b_escalated_count": total_escalated,
        "guardrail_downgraded_count": total_downgraded,
        "by_triage_status": dict(by_triage),
        "backend_pushed_count": pushed_count,
        "backend_pushed_post_ids": pushed_ids,
        "backend_verified_count": verified_count,
        "backend_verified_post_ids": verified_ids,
        "backend_failed_count": backend_failed_count,
    }
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def run_e2e_pipeline(
    *,
    work_dir: Path,
    parquet_input: str | None = None,
    posts_jsonl: Path | None = None,
    routes: str | None = "candidate",
    post_ids: set[str] | None = None,
    limit: int | None = None,
    resume: bool = False,
    include_invalid: bool = False,
    minio_endpoint: str | None = None,
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
    # Stage 3 options
    stage3_backend: str = "vllm",
    dictionary_path: Path = Path("streaming/dictionaries/dictionary-v1.json"),
    max_claims: int = 8,
    fallback_rule: bool = False,
    whisper_model_dir: str = "",
    whisper_device: str = "cuda",
    whisper_compute_type: str = "float16",
    media_base_dir: str = "",
    enable_live_ocr: bool = False,
    ocr_gpu: bool = False,
    vllm_base_url: str = "http://127.0.0.1:8000/v1",
    vllm_model: str = "Qwen/Qwen2.5-7B-Instruct-AWQ",
    vllm_api_key: str = "EMPTY",
    vllm_timeout: float = 60.0,
    max_consecutive_errors: int = 5,
    # Stage 5+6 & Backend options
    replay_run_id: str = "run-e2e",
    tier_a_bundle: str | None = None,
    tier_a_classifier: Any = None,
    tier_b_agent: Any = None,
    skip_tier_b: bool = False,
    llm_backend: str = "vllm",
    gemini_model: str = "gemini-2.5-flash",
    gemini_api_key: str = "",
    rag_url: str | None = None,
    qdrant_url: str | None = None,
    qdrant_path: str | None = None,
    embed_device: str = "cpu",
    stage6_url: str | None = None,
    model_version: str = "cascade-tier-a-b-v0.1.0",
    backend_url: str | None = None,
    dry_run: bool = False,
    verify_db: bool = False,
    http_timeout: float = 30.0,
    stage3_runner: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run all 3 E2E steps and persist `e2e_trace_summary.json` in `work_dir`."""
    if bool(parquet_input) == bool(posts_jsonl):
        raise ValueError("Provide exactly one of --parquet-input or --posts-jsonl")

    work_dir.mkdir(parents=True, exist_ok=True)
    candidates_path = work_dir / "01_candidates.jsonl"
    claims_path = work_dir / "02_stage3_claims.jsonl"
    predictions_path = work_dir / "03_predictions.jsonl"
    trace_path = work_dir / "e2e_trace_summary.json"

    step1_summary: dict[str, Any]
    if parquet_input:
        step1_summary = export_candidates_from_parquet(
            parquet_input=parquet_input,
            out_jsonl=candidates_path,
            routes=routes,
            post_ids=post_ids,
            limit=limit,
            include_invalid=include_invalid,
            minio_endpoint=minio_endpoint,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
        )
        stage3_input = candidates_path
    else:
        assert posts_jsonl is not None
        if not posts_jsonl.is_file():
            raise FileNotFoundError(f"Posts JSONL not found: {posts_jsonl}")
        if post_ids is not None:
            filtered = [r for r in _load_jsonl(posts_jsonl) if str(r.get("post_id") or "") in post_ids]
            if limit is not None:
                filtered = filtered[: max(0, limit)]
            with candidates_path.open("w", encoding="utf-8", newline="\n") as fout:
                for row in filtered:
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            stage3_input = candidates_path
            step1_summary = {
                "source": str(posts_jsonl),
                "out_jsonl": str(candidates_path),
                "posts_exported": len(filtered),
                "exported_post_ids": [str(r.get("post_id") or "") for r in filtered],
            }
        else:
            stage3_input = posts_jsonl
            direct_rows = _load_jsonl(posts_jsonl, limit=limit)
            step1_summary = {
                "source": str(posts_jsonl),
                "posts_exported": len(direct_rows),
                "exported_post_ids": [str(r.get("post_id") or "") for r in direct_rows],
            }

    from ai.stage3.run_stage3 import run_pipeline as default_stage3_runner

    s3_fn = stage3_runner or default_stage3_runner
    s3_options: dict[str, Any] = {
        "dictionary_path": str(dictionary_path),
        "backend": stage3_backend,
        "fallback_rule": fallback_rule,
        "max_claims": max_claims,
        "vllm_base_url": vllm_base_url,
        "vllm_model": vllm_model,
        "vllm_api_key": vllm_api_key,
        "vllm_timeout": vllm_timeout,
        "enable_live_ocr": enable_live_ocr,
        "ocr_gpu": ocr_gpu,
    }
    if whisper_model_dir:
        s3_options["whisper_model_dir"] = whisper_model_dir
        s3_options["whisper_device"] = whisper_device
        s3_options["whisper_compute_type"] = whisper_compute_type
    if media_base_dir:
        s3_options["media_base_dir"] = media_base_dir
    if minio_endpoint:
        s3_options["minio_endpoint"] = minio_endpoint
    if aws_access_key_id:
        s3_options["aws_access_key_id"] = aws_access_key_id
    if aws_secret_access_key:
        s3_options["aws_secret_access_key"] = aws_secret_access_key

    step2_summary = s3_fn(
        input_jsonl=stage3_input,
        out_jsonl=claims_path,
        mode="local",
        limit=None if (parquet_input or post_ids is not None) else limit,
        options=s3_options,
        resume=resume,
        max_consecutive_errors=max_consecutive_errors,
    )

    step3_summary = score_and_push_claims(
        claims_jsonl=claims_path,
        out_jsonl=predictions_path,
        post_ids=post_ids,
        limit=limit,
        resume=resume,
        replay_run_id=replay_run_id,
        tier_a_bundle=tier_a_bundle,
        tier_a_classifier=tier_a_classifier,
        tier_b_agent=tier_b_agent,
        skip_tier_b=skip_tier_b,
        llm_backend=llm_backend,
        vllm_base_url=vllm_base_url,
        vllm_model=vllm_model,
        vllm_api_key=vllm_api_key,
        gemini_model=gemini_model,
        gemini_api_key=gemini_api_key,
        rag_url=rag_url,
        qdrant_url=qdrant_url,
        qdrant_path=qdrant_path,
        embed_device=embed_device,
        stage6_url=stage6_url,
        model_version=model_version,
        backend_url=backend_url,
        dry_run=dry_run,
        verify_db=verify_db,
        http_timeout=http_timeout,
    )

    trace_summary: dict[str, Any] = {
        "work_dir": str(work_dir),
        "artifacts": {
            "candidates_jsonl": str(stage3_input),
            "stage3_claims_jsonl": str(claims_path),
            "predictions_jsonl": str(predictions_path),
            "trace_summary_json": str(trace_path),
        },
        "counts": {
            "spark_candidates": step1_summary.get("posts_exported", 0),
            "stage3_processed": step2_summary.get("posts_processed", 0),
            "stage3_failed": step2_summary.get("posts_failed", 0),
            "predictions_built": step3_summary.get("posts_processed", 0),
            "backend_pushed": step3_summary.get("backend_pushed_count", 0),
            "backend_verified": step3_summary.get("backend_verified_count", 0),
            "backend_failed": step3_summary.get("backend_failed_count", 0),
        },
        "post_ids": {
            "spark_candidates": step1_summary.get("exported_post_ids", []),
            "predictions_built": step3_summary.get("processed_post_ids", []),
            "backend_pushed": step3_summary.get("backend_pushed_post_ids", []),
            "backend_verified": step3_summary.get("backend_verified_post_ids", []),
        },
        "step1_export_candidates": step1_summary,
        "step2_stage3": step2_summary,
        "step3_score_and_push": step3_summary,
    }
    trace_path.write_text(json.dumps(trace_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return trace_summary


def _add_inference_flags(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--replay-run-id", default=os.environ.get("REPLAY_RUN_ID", "run-e2e"))
    ap.add_argument("--tier-a-bundle", default=os.environ.get("TIER_A_BUNDLE_DIR"))
    ap.add_argument("--skip-tier-b", action="store_true", help="Only run Tier-A (leave flagged claims as NEI).")
    ap.add_argument("--llm-backend", choices=["vllm", "gemini"], default=os.environ.get("TIER_B_LLM_BACKEND", "vllm"))
    ap.add_argument("--vllm-base-url", default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--vllm-model", default=os.environ.get("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct-AWQ"))
    ap.add_argument("--vllm-api-key", default=os.environ.get("VLLM_API_KEY", "EMPTY"))
    ap.add_argument("--gemini-model", default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"))
    ap.add_argument("--gemini-api-key", default=os.environ.get("GEMINI_API_KEY", ""))
    ap.add_argument("--rag-url", default=os.environ.get("RAG_URL", ""))
    ap.add_argument("--qdrant-url", default=os.environ.get("VIETREGGUARD_QDRANT_URL") or os.environ.get("QDRANT_URL"))
    ap.add_argument("--qdrant-path", default=os.environ.get("VIETREGGUARD_QDRANT_PATH") or os.environ.get("QDRANT_PATH"))
    ap.add_argument("--embed-device", default=os.environ.get("RAG_EMBED_DEVICE", "cpu"))
    ap.add_argument("--stage6-url", default=os.environ.get("STAGE6_URL", ""), help="Call remote Stage 6 /predict-post instead of in-process.")
    ap.add_argument("--model-version", default="cascade-tier-a-b-v0.1.0")
    ap.add_argument("--backend-url", default=os.environ.get("BACKEND_URL", ""), help="Spring Boot base URL, e.g. http://127.0.0.1:8080")
    ap.add_argument("--dry-run", action="store_true", help="Do not POST to Backend even if --backend-url is set.")
    ap.add_argument("--verify-db", action="store_true", help="After POST, call GET /api/v1/predictions/{event_id} to verify DB persistence.")
    ap.add_argument("--http-timeout", type=float, default=30.0)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="VietRegGuard E2E Pipeline Bridge.")
    sub = ap.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export-candidates", help="Khớp nối 1: Spark Parquet/MinIO -> Stage 3 JSONL.")
    p_exp.add_argument("--parquet-input", required=True, help="Local Parquet dir/file or s3:// / s3a:// prefix.")
    p_exp.add_argument("--out-jsonl", type=Path, required=True)
    p_exp.add_argument("--routes", default="candidate", help="Comma-separated Spark routes or 'all'.")
    p_exp.add_argument("--post-id", default=None, help="Optional single or comma-separated post_id filter.")
    p_exp.add_argument("--limit", type=int, default=None)
    p_exp.add_argument("--include-invalid", action="store_true")
    p_exp.add_argument("--minio-endpoint", default=None)
    p_exp.add_argument("--aws-access-key-id", default=None)
    p_exp.add_argument("--aws-secret-access-key", default=None)

    p_score = sub.add_parser("score-and-push", help="Khớp nối 2: Stage 3 claims JSONL -> S5+S6 -> Backend.")
    p_score.add_argument("--claims-jsonl", type=Path, required=True)
    p_score.add_argument("--out-jsonl", type=Path, required=True)
    p_score.add_argument("--summary-json", type=Path, default=None)
    p_score.add_argument("--post-id", default=None, help="Optional single or comma-separated post_id filter.")
    p_score.add_argument("--limit", type=int, default=None)
    p_score.add_argument("--resume", action="store_true")
    _add_inference_flags(p_score)

    p_run = sub.add_parser("run", help="Run full E2E chain and save e2e_trace_summary.json.")
    src_grp = p_run.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--parquet-input", default=None, help="Spark Parquet dir/file or s3:// / s3a:// prefix.")
    src_grp.add_argument("--posts-jsonl", type=Path, default=None, help="Direct Stage 3-ready posts JSONL.")
    p_run.add_argument("--work-dir", type=Path, default=Path("ai/outputs/e2e_run"))
    p_run.add_argument("--routes", default="candidate")
    p_run.add_argument("--post-id", default=None)
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--resume", action="store_true")
    p_run.add_argument("--include-invalid", action="store_true")
    p_run.add_argument("--minio-endpoint", default=None)
    p_run.add_argument("--aws-access-key-id", default=None)
    p_run.add_argument("--aws-secret-access-key", default=None)
    p_run.add_argument("--stage3-backend", choices=["vllm", "rule"], default="vllm")
    p_run.add_argument("--dictionary", type=Path, default=Path("streaming/dictionaries/dictionary-v1.json"))
    p_run.add_argument("--max-claims", type=int, default=8)
    p_run.add_argument("--fallback-rule", action="store_true")
    p_run.add_argument("--whisper-model-dir", default="")
    p_run.add_argument("--whisper-device", default="cuda")
    p_run.add_argument("--whisper-compute-type", default="float16")
    p_run.add_argument("--media-base-dir", default="")
    p_run.add_argument("--enable-live-ocr", action="store_true")
    p_run.add_argument("--ocr-gpu", action="store_true")
    p_run.add_argument("--vllm-timeout", type=float, default=60.0)
    p_run.add_argument("--max-consecutive-errors", type=int, default=5)
    _add_inference_flags(p_run)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    try:
        if args.command == "export-candidates":
            summary = export_candidates_from_parquet(
                parquet_input=args.parquet_input,
                out_jsonl=args.out_jsonl,
                routes=args.routes,
                post_ids=_parse_csv_set(args.post_id),
                limit=args.limit,
                include_invalid=args.include_invalid,
                minio_endpoint=args.minio_endpoint,
                aws_access_key_id=args.aws_access_key_id,
                aws_secret_access_key=args.aws_secret_access_key,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0

        if args.command == "score-and-push":
            summary = score_and_push_claims(
                claims_jsonl=args.claims_jsonl,
                out_jsonl=args.out_jsonl,
                summary_json=args.summary_json,
                post_ids=_parse_csv_set(args.post_id),
                limit=args.limit,
                resume=args.resume,
                replay_run_id=args.replay_run_id,
                tier_a_bundle=args.tier_a_bundle,
                skip_tier_b=args.skip_tier_b,
                llm_backend=args.llm_backend,
                vllm_base_url=args.vllm_base_url,
                vllm_model=args.vllm_model,
                vllm_api_key=args.vllm_api_key,
                gemini_model=args.gemini_model,
                gemini_api_key=args.gemini_api_key,
                rag_url=args.rag_url or None,
                qdrant_url=args.qdrant_url,
                qdrant_path=args.qdrant_path,
                embed_device=args.embed_device,
                stage6_url=args.stage6_url or None,
                model_version=args.model_version,
                backend_url=args.backend_url or None,
                dry_run=args.dry_run,
                verify_db=args.verify_db,
                http_timeout=args.http_timeout,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            has_err = summary["score_error_count"] > 0 or summary["backend_failed_count"] > 0
            return 1 if has_err else 0

        if args.command == "run":
            summary = run_e2e_pipeline(
                work_dir=args.work_dir,
                parquet_input=args.parquet_input,
                posts_jsonl=args.posts_jsonl,
                routes=args.routes,
                post_ids=_parse_csv_set(args.post_id),
                limit=args.limit,
                resume=args.resume,
                include_invalid=args.include_invalid,
                minio_endpoint=args.minio_endpoint,
                aws_access_key_id=args.aws_access_key_id,
                aws_secret_access_key=args.aws_secret_access_key,
                stage3_backend=args.stage3_backend,
                dictionary_path=args.dictionary,
                max_claims=args.max_claims,
                fallback_rule=args.fallback_rule,
                whisper_model_dir=args.whisper_model_dir,
                whisper_device=args.whisper_device,
                whisper_compute_type=args.whisper_compute_type,
                media_base_dir=args.media_base_dir,
                enable_live_ocr=args.enable_live_ocr,
                ocr_gpu=args.ocr_gpu,
                vllm_base_url=args.vllm_base_url,
                vllm_model=args.vllm_model,
                vllm_api_key=args.vllm_api_key,
                vllm_timeout=args.vllm_timeout,
                max_consecutive_errors=args.max_consecutive_errors,
                replay_run_id=args.replay_run_id,
                tier_a_bundle=args.tier_a_bundle,
                skip_tier_b=args.skip_tier_b,
                llm_backend=args.llm_backend,
                gemini_model=args.gemini_model,
                gemini_api_key=args.gemini_api_key,
                rag_url=args.rag_url or None,
                qdrant_url=args.qdrant_url,
                qdrant_path=args.qdrant_path,
                embed_device=args.embed_device,
                stage6_url=args.stage6_url or None,
                model_version=args.model_version,
                backend_url=args.backend_url or None,
                dry_run=args.dry_run,
                verify_db=args.verify_db,
                http_timeout=args.http_timeout,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            has_err = (
                summary["counts"]["stage3_failed"] > 0
                or summary["counts"]["backend_failed"] > 0
                or summary["step3_score_and_push"]["score_error_count"] > 0
            )
            return 1 if has_err else 0
    except (FileExistsError, FileNotFoundError, ValueError, RuntimeError) as exc:
        ap.exit(2, f"error: {exc}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
