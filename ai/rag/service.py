"""FastAPI service for Stage 4 Hybrid Legal RAG (T17 / N2: 83 legal chunks + Qdrant BGE-M3 + KG)."""

from __future__ import annotations

import argparse
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from ai.rag.hybrid_retriever import (
    DEFAULT_COLLECTION,
    DEFAULT_EMBED_MODEL,
    VALID_MODES,
    HybridLegalRetriever,
)

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    class QueryRequest(BaseModel):
        claim: str | None = None
        query: str | None = None
        mode: str = "dual_rag"
        product_scope: str | None = None
        product_category: str | None = None
        domain: str | None = None
        top_k: int = 5

except ImportError:  # pragma: no cover - optional FastAPI runtime
    FastAPI = None  # type: ignore[assignment,misc]
    HTTPException = None  # type: ignore[assignment,misc]
    BaseModel = None  # type: ignore[assignment,misc]
    QueryRequest = None  # type: ignore[assignment,misc]


@lru_cache(maxsize=1)
def get_retriever() -> HybridLegalRetriever:
    qdrant_url = os.environ.get("VIETREGGUARD_QDRANT_URL") or os.environ.get("QDRANT_URL") or None
    qdrant_path = os.environ.get("VIETREGGUARD_QDRANT_PATH") or os.environ.get("QDRANT_PATH") or None
    collection = os.environ.get("RAG_QDRANT_COLLECTION") or DEFAULT_COLLECTION
    embed_model = os.environ.get("RAG_EMBED_MODEL") or DEFAULT_EMBED_MODEL
    embed_device = os.environ.get("RAG_EMBED_DEVICE") or "cpu"
    return HybridLegalRetriever(
        qdrant_url=qdrant_url,
        qdrant_path=qdrant_path,
        qdrant_collection=collection,
        embed_model=embed_model,
        embed_device=embed_device,
    )


def infer_product_scope(row_or_text: dict[str, Any]) -> str | None:
    cat = str(
        row_or_text.get("product_scope")
        or row_or_text.get("product_category")
        or row_or_text.get("domain")
        or ""
    ).casefold()
    if any(k in cat for k in ("my_pham", "lam_dep", "cham_soc_da", "cosmetic")):
        return "my_pham"
    if any(
        k in cat
        for k in (
            "thuc_pham",
            "dietary",
            "mien_dich",
            "xuong_khop",
            "tieu_hoa",
            "gan",
            "giam_can",
            "sinh_ly",
            "tim_mach",
            "suc_khoe",
            "tpcn",
        )
    ):
        return "thuc_pham"
    return None


def create_app(*, retriever: HybridLegalRetriever | None = None) -> Any:
    if FastAPI is None or QueryRequest is None or HTTPException is None:
        raise ImportError("FastAPI and Pydantic are required to run ai.rag.service.")

    app = FastAPI(title="VietRegGuard Stage 4 Hybrid Legal RAG (T17 / N2)", version="0.2.0")

    def _ret() -> HybridLegalRetriever:
        return retriever if retriever is not None else get_retriever()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, **_ret().health_status(), "modes": list(VALID_MODES)}

    @app.post("/query")
    def query_rag(req: QueryRequest) -> dict[str, Any]:
        text = (req.claim or req.query or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="claim or query must be non-empty")
        if req.mode not in VALID_MODES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported mode {req.mode!r}; expected one of {list(VALID_MODES)}",
            )
        scope = req.product_scope or infer_product_scope(
            {"product_category": req.product_category, "domain": req.domain}
        )
        return _ret().retrieve(
            text,
            mode=req.mode,
            product_scope=scope,
            top_k=max(1, min(20, req.top_k)),
        )

    return app


app = create_app() if FastAPI is not None else None


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    ap = argparse.ArgumentParser(description="Run Stage 4 Hybrid Legal RAG FastAPI server (T17 / N2).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--qdrant-url", default=os.environ.get("VIETREGGUARD_QDRANT_URL") or os.environ.get("QDRANT_URL"))
    ap.add_argument("--qdrant-path", type=Path, default=None)
    ap.add_argument("--qdrant-collection", default=DEFAULT_COLLECTION)
    ap.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    ap.add_argument("--embed-device", default=os.environ.get("RAG_EMBED_DEVICE") or "cpu")
    args = ap.parse_args(argv)

    ret = HybridLegalRetriever(
        qdrant_url=args.qdrant_url,
        qdrant_path=args.qdrant_path,
        qdrant_collection=args.qdrant_collection,
        embed_model=args.embed_model,
        embed_device=args.embed_device,
    )
    uvicorn.run(create_app(retriever=ret), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
