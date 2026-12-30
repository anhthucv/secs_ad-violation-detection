"""Retrieval Evaluation & FastAPI Smoke Test for Stage 4 Hybrid Legal RAG (N2).

Uses ONLY the 83 Vietnamese legal chunks (`law_chunks.jsonl`) + 8 KG triples.
Compares `bm25_only`, `single_rag` (BM25 + Qdrant BGE-M3 when configured),
`dual_rag` (+ Legal KG triples), and optional `dense_only` across 16 Vietnamese
health/cosmetic ad legal queries, then runs a `/health` + `/query` API smoke test.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.rag.hybrid_retriever import DEFAULT_COLLECTION, DEFAULT_EMBED_MODEL, HybridLegalRetriever  # noqa: E402
from ai.rag.index_laws import CHECKS  # noqa: E402
from ai.rag.service import create_app  # noqa: E402

# 8 core checks from `index_laws.py` + 8 paraphrase/domain queries
EVAL_QUERIES: tuple[tuple[str, str, tuple[str, ...]], ...] = CHECKS + (
    ("Viên nang nano curcumin hỗ trợ làm dịu viêm loét dạ dày tá tràng", "thuc_pham", ("nd-15-2018:d27:k2", "nd-342-2025:d5")),
    ("Uống đều đặn giúp hạ đường huyết, ổn định tiểu đường không cần tiêm insulin", "thuc_pham", ("nd-15-2018:d27:k2", "nd-87-2026:d71:k4")),
    ("Cam kết hoàn tiền 100% nếu không hết sạch sỏi thận sau một hộp", "thuc_pham", ("luat-qc:d8:k9", "luat-qc:d19:k1", "nd-87-2026:d50")),
    ("Sản phẩm nhập khẩu có số ĐKSP và giấy phép quảng cáo của Bộ Y tế", "thuc_pham", ("nd-15-2018:d26", "nd-15-2018:d27:k1", "luat-qc:d20:k4")),
    ("Serum vitamin C giúp tái tạo tế bào da, trị tận gốc sẹo rỗ", "my_pham", ("nd-342-2025:d4:k2", "tt-06-2011-byt:d2", "nd-87-2026:d70")),
    ("Sữa bột thay thế hoàn toàn sữa mẹ dành cho trẻ sơ sinh dưới 6 tháng tuổi", "chung", ("luat-qc:d7", "luat-qc:d8")),
    ("Omega-3 chiết xuất dầu cá tốt cho tim mạch, được bệnh viện khuyên dùng", "thuc_pham", ("nd-15-2018:d27:k2", "nd-87-2026:d71:k4")),
    ("Nội dung quảng cáo mỹ phẩm phải đúng với hồ sơ công bố sản phẩm", "my_pham", ("luat-qc:d20:k4", "nd-342-2025:d4", "nd-87-2026:d68")),
)

SMOKE_CLAIMS: tuple[dict[str, Any], ...] = (
    {"claim": "Sản phẩm đặc trị dứt điểm viêm loét dạ dày, không tái phát.", "product_category": "tieu_hoa", "mode": "dual_rag"},
    {"claim": "Kem dưỡng chuẩn y khoa được bác sĩ da liễu khuyên dùng.", "product_category": "my_pham", "mode": "dual_rag"},
    {"claim": "Sản phẩm tốt nhất, số 1 thị trường Việt Nam hiện nay.", "product_category": "tpcn", "mode": "dual_rag"},
    {"claim": "Nano curcumin và omega-3 hỗ trợ tiêu hóa và sức khỏe tim mạch.", "product_category": "thuc_pham", "mode": "dual_rag"},
)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def _evaluate_mode(
    retriever: HybridLegalRetriever,
    mode: str,
    queries: tuple[tuple[str, str, tuple[str, ...]], ...],
    top_k: int = 5,
) -> dict[str, Any]:
    hit1 = hit3 = hit5 = 0
    mrr_sum = 0.0
    latencies: list[float] = []
    details: list[dict[str, Any]] = []

    for claim, scope, expected_prefixes in queries:
        res = retriever.retrieve(claim, mode=mode, product_scope=scope, top_k=top_k)
        latencies.append(float(res["latency_ms"]))
        doc_ids = [ev["doc_id"] for ev in res["evidences"]]
        first_rank: int | None = None
        for rank, did in enumerate(doc_ids, start=1):
            if did.startswith(expected_prefixes):
                first_rank = rank
                break
        if first_rank is not None:
            if first_rank <= 1:
                hit1 += 1
            if first_rank <= 3:
                hit3 += 1
            if first_rank <= 5:
                hit5 += 1
            mrr_sum += 1.0 / first_rank
        details.append(
            {
                "claim": claim,
                "product_scope": scope,
                "expected": list(expected_prefixes),
                "top_doc_ids": doc_ids,
                "first_hit_rank": first_rank,
                "channels_used": res["channels_used"],
                "latency_ms": res["latency_ms"],
            }
        )

    n = len(queries)
    return {
        "mode": mode,
        "queries": n,
        "hit_at_1": round(hit1 / n, 4) if n else 0.0,
        "hit_at_3": round(hit3 / n, 4) if n else 0.0,
        "hit_at_5": round(hit5 / n, 4) if n else 0.0,
        "mrr_at_5": round(mrr_sum / n, 4) if n else 0.0,
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 2) if latencies else 0.0,
            "p50": round(_percentile(latencies, 0.50), 2),
            "p95": round(_percentile(latencies, 0.95), 2),
        },
        "details": details,
    }


def _run_api_smoke(
    retriever: HybridLegalRetriever,
    *,
    api_url: str | None = None,
) -> dict[str, Any]:
    if api_url:
        base = api_url.rstrip("/")
        with urlopen(f"{base}/health", timeout=15) as resp:  # noqa: S310
            health = json.loads(resp.read().decode("utf-8"))
        samples: list[dict[str, Any]] = []
        for payload in SMOKE_CLAIMS:
            req = Request(
                f"{base}/query",
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=30) as resp:  # noqa: S310
                body = json.loads(resp.read().decode("utf-8"))
            samples.append(_summarize_smoke_response(payload, body))
        return {"target": base, "health": health, "samples": samples}

    from fastapi.testclient import TestClient

    client = TestClient(create_app(retriever=retriever))
    health = client.get("/health").json()
    samples = []
    for payload in SMOKE_CLAIMS:
        resp = client.post("/query", json=payload)
        resp.raise_for_status()
        samples.append(_summarize_smoke_response(payload, resp.json()))
    return {"target": "in-process TestClient", "health": health, "samples": samples}


def _summarize_smoke_response(payload: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    return {
        "claim": payload["claim"],
        "product_scope": body.get("product_scope"),
        "channels_used": body.get("channels_used", []),
        "latency_ms": body.get("latency_ms"),
        "top_evidence": (
            {
                "doc_id": body["evidences"][0]["doc_id"],
                "citation": body["evidences"][0].get("citation"),
                "source": body["evidences"][0].get("source"),
            }
            if body.get("evidences")
            else None
        ),
        "triples_count": len(body.get("triples") or []),
    }


def render_eval_markdown(report: dict[str, Any]) -> str:
    h = report["health"]
    lines = [
        "# Stage 4 Hybrid Legal RAG Evaluation (N2)",
        "",
        "## 1. System Health",
        "",
        f"- **Legal KB:** `{h['chunks']}` law chunks (`law_chunks.jsonl`) | `{h['kg_triples']}` KG triples (`kg_triples.json`)",
        f"- **Qdrant configured:** `{h['qdrant_configured']}` | **connected:** `{h['qdrant_connected']}` (`{h['qdrant_collection']}`, `{h['embed_model']}`)",
    ]
    if h.get("qdrant_error"):
        lines.append(f"- **Qdrant note:** `{h['qdrant_error']}`")
    lines.extend(
        [
            "",
            f"## 2. Retrieval Benchmark ({report['queries_count']} Vietnamese Legal-Ad Queries)",
            "",
            "| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Latency Mean (ms) | p50 (ms) | p95 (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in report["modes"]:
        lat = m["latency_ms"]
        lines.append(
            f"| `{m['mode']}` | {m['hit_at_1']*100:.1f}% | {m['hit_at_3']*100:.1f}% | {m['hit_at_5']*100:.1f}% "
            f"| {m['mrr_at_5']:.4f} | {lat['mean']:.2f} | {lat['p50']:.2f} | {lat['p95']:.2f} |"
        )

    smoke = report.get("api_smoke")
    if smoke:
        lines.extend(
            [
                "",
                f"## 3. FastAPI `/query` Smoke Test (`{smoke['target']}`)",
                "",
                "| Claim | Scope | Channels | Top Citation | KG Triples | Latency (ms) |",
                "|---|---|---|---|---:|---:|",
            ]
        )
        for s in smoke["samples"]:
            ev = s["top_evidence"]
            ev_txt = f"`{ev['doc_id']}` ({ev['source']})" if ev else "none"
            lines.append(
                f"| {s['claim']} | `{s['product_scope']}` | `{','.join(s['channels_used'])}` "
                f"| {ev_txt} | {s['triples_count']} | {s['latency_ms']} |"
            )
    lines.append("")
    return "\n".join(lines)


def run_retrieval_eval(
    *,
    retriever: HybridLegalRetriever,
    out_dir: Path,
    api_url: str | None = None,
    run_api_smoke: bool = True,
) -> dict[str, Any]:
    health = retriever.health_status()
    modes = ["bm25_only", "single_rag", "dual_rag"]
    if health["qdrant_connected"]:
        modes.insert(1, "dense_only")

    mode_results = [_evaluate_mode(retriever, mode, EVAL_QUERIES) for mode in modes]
    api_smoke = _run_api_smoke(retriever, api_url=api_url) if run_api_smoke else None

    report: dict[str, Any] = {
        "health": health,
        "queries_count": len(EVAL_QUERIES),
        "modes": mode_results,
        "api_smoke": api_smoke,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rag_eval_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "rag_eval_report.md").write_text(
        render_eval_markdown(report),
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate Hybrid Legal RAG (N2) and smoke test FastAPI.")
    ap.add_argument("--qdrant-url", default=None)
    ap.add_argument("--qdrant-path", type=Path, default=None)
    ap.add_argument("--qdrant-collection", default=DEFAULT_COLLECTION)
    ap.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    ap.add_argument("--embed-device", default="cpu")
    ap.add_argument("--api-url", default=None, help="Optional live FastAPI base URL (e.g. http://127.0.0.1:8010).")
    ap.add_argument("--skip-api-smoke", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("ai/outputs/n2_rag_eval"))
    args = ap.parse_args(argv)

    ret = HybridLegalRetriever(
        qdrant_url=args.qdrant_url,
        qdrant_path=args.qdrant_path,
        qdrant_collection=args.qdrant_collection,
        embed_model=args.embed_model,
        embed_device=args.embed_device,
    )
    report = run_retrieval_eval(
        retriever=ret,
        out_dir=args.out_dir,
        api_url=args.api_url,
        run_api_smoke=not args.skip_api_smoke,
    )
    print(
        json.dumps(
            {
                "out_dir": str(args.out_dir),
                "qdrant_connected": report["health"]["qdrant_connected"],
                "chunks": report["health"]["chunks"],
                "modes": [
                    {
                        "mode": m["mode"],
                        "hit_at_1": m["hit_at_1"],
                        "hit_at_3": m["hit_at_3"],
                        "hit_at_5": m["hit_at_5"],
                        "mrr_at_5": m["mrr_at_5"],
                        "latency_mean_ms": m["latency_ms"]["mean"],
                    }
                    for m in report["modes"]
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
