"""FastAPI Cascade + Guardrail S6 service (T20 + T21 / N4), supporting vLLM or Gemini API."""

from __future__ import annotations

import argparse
import json
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener, urlopen

from ai.rag.hybrid_retriever import HybridLegalRetriever
from ai.stage5.tier_b_agent import TierBAgent
from ai.stage6.guardrail import build_prediction_event_v010, verify_and_guardrail

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    class PredictClaimRequest(BaseModel):
        post_id: str = "unknown"
        claim_id: str = "C1"
        claim_text: str
        claim_source: str = "post_text"
        platform: str | None = None
        product_category: str | None = None
        domain: str | None = None
        source_event_id: str = "evt-manual"
        replay_run_id: str = "run-manual"

    class ClaimItem(BaseModel):
        claim_id: str = "C1"
        claim_text: str
        claim_source: str = "post_text"

    class PredictPostRequest(BaseModel):
        post_id: str
        claims: list[ClaimItem] = Field(default_factory=list)
        platform: str | None = None
        product_category: str | None = None
        domain: str | None = None
        source_event_id: str = "evt-manual"
        replay_run_id: str = "run-manual"
        event_id: str | None = None
        backend_url: str | None = None

except ImportError:  # pragma: no cover - optional FastAPI runtime
    FastAPI = None  # type: ignore[assignment,misc]
    HTTPException = None  # type: ignore[assignment,misc]
    BaseModel = None  # type: ignore[assignment,misc]
    Field = None  # type: ignore[assignment,misc]
    PredictClaimRequest = None  # type: ignore[assignment,misc]
    ClaimItem = None  # type: ignore[assignment,misc]
    PredictPostRequest = None  # type: ignore[assignment,misc]


@lru_cache(maxsize=1)
def _cached_tier_a(bundle_dir: str) -> Any:
    from ai.stage5.inference import TierAClassifier

    return TierAClassifier(Path(bundle_dir))


@lru_cache(maxsize=1)
def _cached_tier_b(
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
) -> TierBAgent:
    retriever = (
        None
        if rag_url
        else HybridLegalRetriever(
            qdrant_url=qdrant_url or None,
            qdrant_path=qdrant_path or None,
            embed_device=embed_device,
        )
    )
    return TierBAgent(
        retriever=retriever,
        rag_url=rag_url or None,
        llm_backend=llm_backend,
        vllm_base_url=vllm_base_url,
        vllm_model=vllm_model,
        vllm_api_key=vllm_api_key,
        gemini_model=gemini_model,
        gemini_api_key=gemini_api_key,
    )


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_NO_PROXY_OPENER = build_opener(ProxyHandler({}))


def _post_event_to_backend(backend_url: str, event: dict[str, Any], timeout: float = 30.0) -> tuple[int | None, str | None]:
    endpoint = f"{backend_url.rstrip('/')}/api/v1/predictions"
    body = json.dumps(event, ensure_ascii=False).encode("utf-8")
    req = Request(
        endpoint,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        opener = (
            _NO_PROXY_OPENER.open
            if (urlsplit(endpoint).hostname or "").lower() in _LOOPBACK_HOSTS
            else urlopen
        )
        with opener(req, timeout=timeout) as resp:
            return int(resp.getcode()), None
    except HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        return int(exc.code), f"HTTPError {exc.code}: {detail}".strip()
    except (URLError, TimeoutError, OSError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def create_app(
    *,
    tier_a_bundle: str | None = None,
    tier_a_classifier: Any = None,
    tier_b_agent: TierBAgent | None = None,
    llm_backend: str | None = None,
    vllm_base_url: str = "http://127.0.0.1:8000/v1",
    vllm_model: str = "Qwen/Qwen2.5-7B-Instruct-AWQ",
    vllm_api_key: str = "EMPTY",
    gemini_model: str | None = None,
    gemini_api_key: str | None = None,
    rag_url: str | None = None,
    qdrant_url: str | None = None,
    qdrant_path: str | None = None,
    embed_device: str = "cpu",
) -> Any:
    if FastAPI is None or PredictClaimRequest is None or PredictPostRequest is None or HTTPException is None:
        raise ImportError("FastAPI and Pydantic are required to run ai.stage6.service.")

    app = FastAPI(title="VietRegGuard Cascade S5+S6 Guardrail (T20/T21/N4)", version="0.2.0")
    resolved_bundle = tier_a_bundle or os.environ.get("TIER_A_BUNDLE_DIR")
    resolved_backend = (llm_backend or os.environ.get("TIER_B_LLM_BACKEND") or "vllm").strip().lower()
    resolved_gemini_model = gemini_model or os.environ.get("GEMINI_MODEL") or "gemini-2.5-flash"
    resolved_gemini_key = (
        gemini_api_key if gemini_api_key is not None else os.environ.get("GEMINI_API_KEY", "")
    )
    resolved_rag_url = (rag_url if rag_url is not None else os.environ.get("RAG_URL", "")).strip() or None
    resolved_qdrant_url = qdrant_url or os.environ.get("VIETREGGUARD_QDRANT_URL") or os.environ.get("QDRANT_URL")
    resolved_qdrant_path = qdrant_path or os.environ.get("VIETREGGUARD_QDRANT_PATH") or os.environ.get("QDRANT_PATH")

    def _get_tier_a() -> Any:
        if tier_a_classifier is not None:
            return tier_a_classifier
        if resolved_bundle:
            return _cached_tier_a(resolved_bundle)
        return None

    def _get_tier_b() -> TierBAgent:
        if tier_b_agent is not None:
            return tier_b_agent
        return _cached_tier_b(
            resolved_backend,
            vllm_base_url,
            vllm_model,
            vllm_api_key,
            resolved_gemini_model,
            resolved_gemini_key,
            resolved_rag_url,
            resolved_qdrant_url,
            resolved_qdrant_path,
            embed_device,
        )

    def _evaluate_claim_row(row: dict[str, Any]) -> dict[str, Any]:
        tier_a = _get_tier_a()
        if tier_a is not None:
            tier_a_res = tier_a.predict_batch([row])[0]
            if tier_a_res["decision"] == "COMPLIANT":
                return {
                    **row,
                    "pred_label": "COMPLIANT",
                    "reason": f"Tier-A CPU ONNX cleared (p_flag={tier_a_res['p_flag']:.4f})",
                    "citations": [],
                    "retrieved_contexts": [],
                    "verified_citations": [],
                    "guardrail_passed": True,
                    "guardrail_reason": None,
                    "total_tokens": 0,
                    "escalated_to_tier_b": False,
                    "tier_a_p_flag": tier_a_res["p_flag"],
                }
        agent = _get_tier_b()
        raw_b = agent.evaluate_claim(row)
        guarded = verify_and_guardrail(raw_b)
        guarded["escalated_to_tier_b"] = True
        return guarded

    @app.get("/health")
    def health() -> dict[str, Any]:
        rag_info: dict[str, Any] | None = None
        if resolved_rag_url:
            rag_info = {"rag_url": resolved_rag_url}
        elif tier_b_agent is not None and getattr(tier_b_agent, "retriever", None) is not None:
            rag_info = tier_b_agent.retriever.health_status()
        elif resolved_qdrant_url or resolved_qdrant_path:
            rag_info = {
                "qdrant_configured": True,
                "qdrant_url": resolved_qdrant_url,
                "qdrant_path": resolved_qdrant_path,
            }
        active_backend = tier_b_agent.llm_backend if tier_b_agent is not None else resolved_backend
        active_model = (
            tier_b_agent.active_model_name
            if tier_b_agent is not None
            else (resolved_gemini_model if resolved_backend == "gemini" else vllm_model)
        )
        return {
            "ok": True,
            "tier_a_bundle": resolved_bundle,
            "tier_a_loaded": tier_a_classifier is not None or bool(resolved_bundle),
            "llm_backend": active_backend,
            "llm_model": active_model,
            "vllm_model": vllm_model,
            "rag_url": resolved_rag_url,
            "rag": rag_info,
        }

    @app.post("/predict")
    def predict(req: PredictClaimRequest) -> dict[str, Any]:
        text = req.claim_text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="claim_text must be non-empty")

        t0 = time.perf_counter()
        row = req.model_dump()
        row["claim_text"] = text

        guarded = _evaluate_claim_row(row)
        event = build_prediction_event_v010(
            post_id=req.post_id,
            source_event_id=req.source_event_id,
            replay_run_id=req.replay_run_id,
            guarded_results=[guarded],
            processing_time_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return {**guarded, "prediction_event": event}

    @app.post("/predict-post")
    def predict_post(req: PredictPostRequest) -> dict[str, Any]:
        post_id = req.post_id.strip()
        if not post_id:
            raise HTTPException(status_code=400, detail="post_id must be non-empty")

        t0 = time.perf_counter()
        guarded_results: list[dict[str, Any]] = []
        for idx, claim in enumerate(req.claims, start=1):
            text = claim.claim_text.strip()
            if not text:
                continue
            row = {
                "post_id": post_id,
                "claim_id": claim.claim_id.strip() or f"C{idx}",
                "claim_text": text,
                "claim_source": claim.claim_source or "post_text",
                "platform": req.platform,
                "product_category": req.product_category,
                "domain": req.domain,
                "source_event_id": req.source_event_id,
                "replay_run_id": req.replay_run_id,
            }
            guarded_results.append(_evaluate_claim_row(row))

        event = build_prediction_event_v010(
            post_id=post_id,
            source_event_id=req.source_event_id,
            replay_run_id=req.replay_run_id,
            guarded_results=guarded_results,
            processing_time_ms=(time.perf_counter() - t0) * 1000.0,
            event_id=req.event_id,
        )
        out: dict[str, Any] = {
            "post_id": post_id,
            "source_event_id": req.source_event_id,
            "replay_run_id": req.replay_run_id,
            "claim_count": len(guarded_results),
            "claim_results": guarded_results,
            "prediction_event": event,
        }
        if req.backend_url and req.backend_url.strip():
            status_code, err = _post_event_to_backend(req.backend_url.strip(), event)
            out["backend_http_status"] = status_code
            out["backend_error"] = err
        return out

    return app


app = create_app() if FastAPI is not None else None


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    ap = argparse.ArgumentParser(description="Run Stage 5+6 Cascade Guardrail server (T20/T21/N4).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8020)
    ap.add_argument("--tier-a-bundle", default=None)
    ap.add_argument("--llm-backend", choices=["vllm", "gemini"], default=os.environ.get("TIER_B_LLM_BACKEND", "vllm"))
    ap.add_argument("--vllm-base-url", default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--vllm-model", default=os.environ.get("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct-AWQ"))
    ap.add_argument("--vllm-api-key", default=os.environ.get("VLLM_API_KEY", "EMPTY"))
    ap.add_argument("--gemini-model", default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"))
    ap.add_argument("--gemini-api-key", default=os.environ.get("GEMINI_API_KEY", ""))
    ap.add_argument("--rag-url", default=os.environ.get("RAG_URL", ""))
    ap.add_argument("--qdrant-url", default=os.environ.get("VIETREGGUARD_QDRANT_URL") or os.environ.get("QDRANT_URL"))
    ap.add_argument("--qdrant-path", default=None)
    ap.add_argument("--embed-device", default=os.environ.get("RAG_EMBED_DEVICE") or "cpu")
    args = ap.parse_args(argv)
    uvicorn.run(
        create_app(
            tier_a_bundle=args.tier_a_bundle,
            llm_backend=args.llm_backend,
            vllm_base_url=args.vllm_base_url,
            vllm_model=args.vllm_model,
            vllm_api_key=args.vllm_api_key,
            gemini_model=args.gemini_model,
            gemini_api_key=args.gemini_api_key,
            rag_url=args.rag_url,
            qdrant_url=args.qdrant_url,
            qdrant_path=args.qdrant_path,
            embed_device=args.embed_device,
        ),
        host=args.host,
        port=args.port,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
