"""Multimodal Stage 3 media enrichment (ASR via `ai.asr.transcribe` + OCR reuse/optional EasyOCR)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from ai.stage3.media_io import extract_media_items, fetch_media_file


@lru_cache(maxsize=2)
def _cached_whisper_model(model_dir: str, device: str, compute_type: str) -> Any:
    from ai.asr.transcribe import load

    return load(model_dir, device=device, compute_type=compute_type)


@lru_cache(maxsize=2)
def _cached_easyocr_reader(gpu: bool) -> Any:
    import easyocr  # type: ignore[import-not-found]

    return easyocr.Reader(["vi", "en"], gpu=gpu)


def run_asr_for_post(
    post: dict[str, Any],
    *,
    model_dir: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
    base_dir: Path | None = None,
    minio_endpoint: str | None = None,
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
) -> dict[str, Any]:
    """Return `asr_text`, `audio_seconds`, and `asr_status` for a post."""
    existing = str(post.get("transcript_text") or post.get("asr_text") or "").strip()
    if existing:
        return {"asr_text": existing, "audio_seconds": float(post.get("audio_seconds") or 0.0), "asr_status": "reused"}

    videos = [item for item in extract_media_items(post) if item["type"] == "video"]
    if not videos:
        return {"asr_text": "", "audio_seconds": 0.0, "asr_status": "skipped_no_video"}

    resolved_model = (model_dir or os.environ.get("PHOWHISPER_MODEL_DIR") or "").strip()
    if not resolved_model:
        return {"asr_text": "", "audio_seconds": 0.0, "asr_status": "skipped_no_model"}

    resolved_device = (device or os.environ.get("PHOWHISPER_DEVICE") or "cuda").strip()
    resolved_compute = (compute_type or os.environ.get("PHOWHISPER_COMPUTE_TYPE") or "float16").strip()

    try:
        from ai.asr.transcribe import transcribe

        model = _cached_whisper_model(resolved_model, resolved_device, resolved_compute)
        transcripts: list[str] = []
        total_audio = 0.0
        for item in videos:
            with fetch_media_file(
                item["path"],
                base_dir=base_dir,
                endpoint=minio_endpoint,
                access_key=aws_access_key_id,
                secret_key=aws_secret_access_key,
            ) as local_path:
                text, duration = transcribe(model, local_path)
            if text:
                transcripts.append(text)
            total_audio += float(duration or 0.0)
        return {
            "asr_text": " ".join(transcripts).strip(),
            "audio_seconds": round(total_audio, 2),
            "asr_status": "ok",
        }
    except Exception as exc:
        return {
            "asr_text": "",
            "audio_seconds": 0.0,
            "asr_status": "error",
            "asr_error": f"{type(exc).__name__}: {exc}",
        }


def run_ocr_for_post(
    post: dict[str, Any],
    *,
    enable_live_ocr: bool = False,
    gpu: bool = False,
    base_dir: Path | None = None,
    minio_endpoint: str | None = None,
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
) -> dict[str, Any]:
    """Return `ocr_text` and `ocr_status`, reusing pre-extracted `ocr_text` (T31) when present."""
    existing = str(post.get("ocr_text") or "").strip()
    if existing:
        return {"ocr_text": existing, "ocr_status": "reused"}

    images = [item for item in extract_media_items(post) if item["type"] == "image"]
    if not images:
        return {"ocr_text": "", "ocr_status": "skipped_no_image"}
    if not enable_live_ocr:
        return {"ocr_text": "", "ocr_status": "skipped_no_precomputed_ocr"}

    try:
        reader = _cached_easyocr_reader(gpu)
        parts: list[str] = []
        for item in images:
            with fetch_media_file(
                item["path"],
                base_dir=base_dir,
                endpoint=minio_endpoint,
                access_key=aws_access_key_id,
                secret_key=aws_secret_access_key,
            ) as local_path:
                lines = reader.readtext(str(local_path), detail=0, paragraph=True)
                joined = " ".join(str(x).strip() for x in lines if str(x).strip())
                if joined:
                    parts.append(joined)
        return {"ocr_text": "\n".join(parts).strip(), "ocr_status": "ok"}
    except Exception as exc:
        return {
            "ocr_text": "",
            "ocr_status": "error",
            "ocr_error": f"{type(exc).__name__}: {exc}",
        }
