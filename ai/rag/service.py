"""FastAPI service for Stage 4 Hybrid RAG (T17), exposing `/health` and `/query`."""

from __future__ import annotations

import argparse
from functools import lru_cache
from typing import Any

from ai.rag.hybrid_retriever import HybridLegalRetriever


@lru_cache(maxsize=1)
def get_retriever() -> HybridLegalRetriever:
    return HybridLegalRetriever()


def infer_product_scope(row_or_text: dict[str, Any]) -> str | None:
    cat = str(row_or_text.get("product_scope") or row_or_text.get("product_category") or row_or_text.get("domain") or "").casefold()
    if any(k in cat for k in ("my_pham", "lam_dep", "cham_soc_da", "cosmetic")):
        return "my_pham"
    if any(k in cat for k in ("thuc_pham", "dietary", "mien_dich", "xuong_khop", "tieu_hoa", "gan", "giam_can", "sinh_ly", "tim_mach", "suc_khoe")):
        return "thuc_pham"
    return None


def create_app() -> Any:
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title="VietRegGuard Stage 4 Hybrid RAG (T17)", version="0.1.0")

    class QueryRequest(BaseModel):
        claim: str | None = None
        query: str | None = None
        mode: str = "dual_rag"
        product_scope: str | None = None
        top_k: int = 5

    @app.get("/health")
    def health() -> dict[str, Any]:
        ret = get_retriever()
        return {"ok": True, "chunks": len(ret.chunks), "kg_triples": len(ret.kg.triples)}

    @app.post("/query")
    def query_rag(req: QueryRequest) -> dict[str, Any]:
        text = (req.claim or req.query or "").strip()
        ret = get_retriever()
        return ret.retrieve(text, mode=req.mode, product_scope=req.product_scope, top_k=req.top_k)

    return app


try:
    app = create_app()
except ImportError:  # pragma: no cover - optional FastAPI runtime
    app = None


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    ap = argparse.ArgumentParser(description="Run Stage 4 Hybrid RAG FastAPI server (T17).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8010)
    args = ap.parse_args(argv)
    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
