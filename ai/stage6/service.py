"""FastAPI Cascade + Guardrail S6 service (T20 + T21), optionally forwarding events to T23 backend."""

from __future__ import annotations

import argparse
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from ai.stage5.tier_b_agent import TierBAgent
from ai.stage6.guardrail import build_prediction_event_v010, verify_and_guardrail


@lru_cache(maxsize=1)
def _cached_tier_a(bundle_dir: str) -> Any:
    from ai.stage5.inference import TierAClassifier

    return TierAClassifier(Path(bundle_dir))


@lru_cache(maxsize=1)
def _cached_tier_b(vllm_base_url: str, vllm_model: str, vllm_api_key: str) -> TierBAgent:
    return TierBAgent(vllm_base_url=vllm_base_url, vllm_model=vllm_model, vllm_api_key=vllm_api_key)


def create_app(
    *,
    tier_a_bundle: str | None = None,
    vllm_base_url: str = "http://127.0.0.1:8000/v1",
    vllm_model: str = "Qwen/Qwen2.5-7B-Instruct-AWQ",
    vllm_api_key: str = "EMPTY",
) -> Any:
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title="VietRegGuard Cascade S5+S6 Guardrail (T20/T21)", version="0.1.0")
    resolved_bundle = tier_a_bundle or os.environ.get("TIER_A_BUNDLE_DIR")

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

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "tier_a_bundle": resolved_bundle, "vllm_model": vllm_model}

    @app.post("/predict")
    def predict(req: PredictClaimRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        row = req.model_dump()
        if resolved_bundle:
            tier_a_res = _cached_tier_a(resolved_bundle).predict_batch([row])[0]
            if tier_a_res["decision"] == "COMPLIANT":
                guarded = {
                    **row,
                    "pred_label": "COMPLIANT",
                    "reason": f"Tier-A CPU ONNX cleared (p_flag={tier_a_res['p_flag']:.4f})",
                    "citations": [],
                    "retrieved_contexts": [],
                    "verified_citations": [],
                    "guardrail_passed": True,
                    "total_tokens": 0,
                    "escalated_to_tier_b": False,
                    "tier_a_p_flag": tier_a_res["p_flag"],
                }
                event = build_prediction_event_v010(
                    post_id=req.post_id,
                    source_event_id=req.source_event_id,
                    replay_run_id=req.replay_run_id,
                    guarded_results=[guarded],
                    processing_time_ms=(time.perf_counter() - t0) * 1000.0,
                )
                return {**guarded, "prediction_event": event}

        agent = _cached_tier_b(vllm_base_url, vllm_model, vllm_api_key)
        raw_b = agent.evaluate_claim(row)
        guarded = verify_and_guardrail(raw_b)
        guarded["escalated_to_tier_b"] = True
        event = build_prediction_event_v010(
            post_id=req.post_id,
            source_event_id=req.source_event_id,
            replay_run_id=req.replay_run_id,
            guarded_results=[guarded],
            processing_time_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return {**guarded, "prediction_event": event}

    return app


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    ap = argparse.ArgumentParser(description="Run Stage 5+6 Cascade Guardrail server (T20/T21).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8020)
    ap.add_argument("--tier-a-bundle", default=None)
    ap.add_argument("--vllm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--vllm-model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    args = ap.parse_args(argv)
    uvicorn.run(
        create_app(tier_a_bundle=args.tier_a_bundle, vllm_base_url=args.vllm_base_url, vllm_model=args.vllm_model),
        host=args.host,
        port=args.port,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
