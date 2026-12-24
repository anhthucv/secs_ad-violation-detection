"""Stage 3 tasks (`T13` multimodal OCR/ASR enrichment + `T14` vLLM Atomic Claim Decomposition)."""

from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from ai.stage3.celery_app import app
from ai.stage3.claim_decomposer import decompose_claims
from ai.stage3.enrichment import run_asr_for_post, run_ocr_for_post
from streaming.dictionary import file_payload, parse_snapshot

DEFAULT_DICTIONARY_PATH = Path("streaming/dictionaries/dictionary-v1.json")


@lru_cache(maxsize=4)
def _load_snapshot(dictionary_path: str) -> Any:
    return parse_snapshot(file_payload(Path(dictionary_path)))


def _resolve_dictionary_path(dictionary_path: str | Path | None) -> str:
    if dictionary_path:
        return str(dictionary_path)
    return (os.environ.get("STAGE3_DICTIONARY_PATH") or str(DEFAULT_DICTIONARY_PATH)).strip()


def enrich_media_sync(
    post: dict[str, Any],
    *,
    whisper_model_dir: str | None = None,
    whisper_device: str | None = None,
    whisper_compute_type: str | None = None,
    enable_live_ocr: bool = False,
    ocr_gpu: bool = False,
    media_base_dir: str | Path | None = None,
    minio_endpoint: str | None = None,
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
) -> dict[str, Any]:
    """Run OCR reuse/extraction + PhoWhisper ASR for a single post dict."""
    base = Path(media_base_dir) if media_base_dir else None
    ocr_res = run_ocr_for_post(
        post,
        enable_live_ocr=enable_live_ocr,
        gpu=ocr_gpu,
        base_dir=base,
        minio_endpoint=minio_endpoint,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
    )
    asr_res = run_asr_for_post(
        post,
        model_dir=whisper_model_dir,
        device=whisper_device,
        compute_type=whisper_compute_type,
        base_dir=base,
        minio_endpoint=minio_endpoint,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
    )
    return {
        "post_id": post.get("post_id"),
        **ocr_res,
        **asr_res,
    }


def decompose_claims_sync(
    post: dict[str, Any],
    *,
    ocr_text: str | None = None,
    asr_text: str | None = None,
    dictionary_path: str | Path | None = None,
    backend: str | None = None,
    max_claims: int = 8,
    vllm_base_url: str | None = None,
    vllm_model: str | None = None,
    vllm_api_key: str | None = None,
    vllm_timeout: float = 60.0,
    fallback_rule: bool = False,
) -> dict[str, Any]:
    """Decompose `(post_text, ocr_text, asr_text)` into atomic claims `C1..Cn` (T14)."""
    snapshot = _load_snapshot(_resolve_dictionary_path(dictionary_path))
    resolved_backend = (backend or os.environ.get("STAGE3_CLAIM_BACKEND") or "vllm").strip()
    resolved_url = (vllm_base_url or os.environ.get("VLLM_BASE_URL") or "http://127.0.0.1:8000/v1").strip()
    resolved_model = (vllm_model or os.environ.get("VLLM_MODEL") or "Qwen/Qwen2.5-7B-Instruct-AWQ").strip()
    resolved_key = (vllm_api_key or os.environ.get("VLLM_API_KEY") or "EMPTY").strip()

    eff_post = post.get("post_text") or ""
    eff_ocr = ocr_text if ocr_text is not None else (post.get("ocr_text") or "")
    eff_asr = asr_text if asr_text is not None else (post.get("transcript_text") or post.get("asr_text") or "")

    started = time.perf_counter()
    claim_status = "ok"
    used_backend = resolved_backend
    vllm_error: str | None = None

    try:
        claims = decompose_claims(
            eff_post,
            eff_ocr,
            eff_asr,
            snapshot=snapshot,
            backend=resolved_backend,
            max_claims=max_claims,
            vllm_base_url=resolved_url,
            vllm_model=resolved_model,
            vllm_api_key=resolved_key,
            timeout=vllm_timeout,
        )
    except Exception as exc:
        if resolved_backend == "vllm" and fallback_rule:
            vllm_error = f"{type(exc).__name__}: {exc}"
            claim_status = "fallback_rule"
            used_backend = "rule"
            claims = decompose_claims(
                eff_post,
                eff_ocr,
                eff_asr,
                snapshot=snapshot,
                backend="rule",
                max_claims=max_claims,
            )
        else:
            raise

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    out: dict[str, Any] = {
        "post_id": post.get("post_id"),
        "platform": post.get("platform"),
        "product_category": post.get("product_category"),
        "domain": post.get("domain"),
        "backend": used_backend,
        "claim_status": claim_status,
        "claim_count": len(claims),
        "claims": claims,
        "claim_latency_ms": elapsed_ms,
    }
    if vllm_error:
        out["vllm_error"] = vllm_error
    return out


def process_post_sync(
    post: dict[str, Any],
    *,
    dictionary_path: str | Path | None = None,
    backend: str | None = None,
    max_claims: int = 8,
    vllm_base_url: str | None = None,
    vllm_model: str | None = None,
    vllm_api_key: str | None = None,
    vllm_timeout: float = 60.0,
    fallback_rule: bool = False,
    whisper_model_dir: str | None = None,
    whisper_device: str | None = None,
    whisper_compute_type: str | None = None,
    enable_live_ocr: bool = False,
    ocr_gpu: bool = False,
    media_base_dir: str | Path | None = None,
    minio_endpoint: str | None = None,
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
) -> dict[str, Any]:
    """Run full Stage 3 pipeline for 1 post: OCR/ASR enrichment -> Atomic Claim Decomposition."""
    started = time.perf_counter()
    enriched = enrich_media_sync(
        post,
        whisper_model_dir=whisper_model_dir,
        whisper_device=whisper_device,
        whisper_compute_type=whisper_compute_type,
        enable_live_ocr=enable_live_ocr,
        ocr_gpu=ocr_gpu,
        media_base_dir=media_base_dir,
        minio_endpoint=minio_endpoint,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
    )
    decomposed = decompose_claims_sync(
        post,
        ocr_text=enriched["ocr_text"],
        asr_text=enriched["asr_text"],
        dictionary_path=dictionary_path,
        backend=backend,
        max_claims=max_claims,
        vllm_base_url=vllm_base_url,
        vllm_model=vllm_model,
        vllm_api_key=vllm_api_key,
        vllm_timeout=vllm_timeout,
        fallback_rule=fallback_rule,
    )
    return {
        **decomposed,
        "ocr_status": enriched["ocr_status"],
        "ocr_text": enriched["ocr_text"],
        "asr_status": enriched["asr_status"],
        "asr_text": enriched["asr_text"],
        "audio_seconds": enriched["audio_seconds"],
        "total_stage3_ms": round((time.perf_counter() - started) * 1000, 2),
        **({"ocr_error": enriched["ocr_error"]} if "ocr_error" in enriched else {}),
        **({"asr_error": enriched["asr_error"]} if "asr_error" in enriched else {}),
    }


@app.task(name="stage3.enrich_media", bind=True, autoretry_for=(ConnectionError, TimeoutError), retry_kwargs={"max_retries": 2, "countdown": 3})
def enrich_media_task(self: Any, post: dict[str, Any], options: dict[str, Any] | None = None) -> dict[str, Any]:
    return enrich_media_sync(post, **(options or {}))


@app.task(name="stage3.decompose_claims", bind=True, autoretry_for=(ConnectionError, TimeoutError), retry_kwargs={"max_retries": 2, "countdown": 3})
def decompose_claims_task(self: Any, post: dict[str, Any], options: dict[str, Any] | None = None) -> dict[str, Any]:
    return decompose_claims_sync(post, **(options or {}))


@app.task(name="stage3.process_post", bind=True, autoretry_for=(ConnectionError, TimeoutError), retry_kwargs={"max_retries": 2, "countdown": 3})
def process_post_task(self: Any, post: dict[str, Any], options: dict[str, Any] | None = None) -> dict[str, Any]:
    return process_post_sync(post, **(options or {}))
