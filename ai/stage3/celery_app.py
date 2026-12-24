"""Celery application factory for Stage 3 GPU workers (`T13` OCR/ASR + `T14` vLLM Claim Decomposition)."""

from __future__ import annotations

import os
from typing import Any, Callable


def _broker_url() -> str:
    return (os.environ.get("CELERY_BROKER_URL") or os.environ.get("VIETREGGUARD_REDIS_URL") or "redis://127.0.0.1:6379/1").strip()


def _result_backend() -> str:
    return (os.environ.get("CELERY_RESULT_BACKEND") or os.environ.get("VIETREGGUARD_REDIS_URL") or "redis://127.0.0.1:6379/2").strip()


def create_celery_app() -> Any:
    """Create and configure the Stage 3 Celery instance (requires `celery` installed)."""
    try:
        from celery import Celery
    except ImportError as exc:  # pragma: no cover - runtime dependency on server
        raise RuntimeError(
            "Celery is not installed in this environment. Install Stage 3 deps with: pip install -r ai/stage3/requirements.txt"
        ) from exc

    celery = Celery(
        "vietregguard.stage3",
        broker=_broker_url(),
        backend=_result_backend(),
        include=["ai.stage3.tasks"],
    )
    celery.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        timezone="UTC",
        enable_utc=True,
        worker_concurrency=1,  # Keep GPU models single-process inside worker
        worker_prefetch_multiplier=1,
        task_acks_late=True,
        broker_connection_retry_on_startup=True,
        task_routes={
            "stage3.enrich_media": {"queue": "stage3.gpu"},
            "stage3.process_post": {"queue": "stage3.gpu"},
            "stage3.decompose_claims": {"queue": "stage3.claims"},
        },
        task_default_queue="stage3.gpu",
    )
    return celery


class _UninstalledCeleryStub:
    """Allows importing `ai.stage3.tasks` pure-Python helpers without requiring `celery` locally."""

    def task(self, *args: Any, **kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return decorator


try:
    app = create_celery_app()
except RuntimeError:  # pragma: no cover - Windows test env without celery installed
    app = _UninstalledCeleryStub()
