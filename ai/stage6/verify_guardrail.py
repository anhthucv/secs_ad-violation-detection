"""End-to-End Guardrail Verification & Audit Log Generator (N4 / T21).

Modes:
- `suite` (offline, zero GPU): exercises 6 deterministic scenarios end-to-end
  through real `HybridLegalRetriever` (83 law chunks + 8 KG triples), `TierBAgent`,
  `verify_and_guardrail`, `build_prediction_event_v010`, and FastAPI `/predict`.
- `live` (GPU server): runs real claims from `--input-jsonl` through the live
  Cascade (`PhoBERT ONNX -> Hybrid Legal RAG -> vLLM -> Guardrail -> Event v0.1.0`)
  and logs full citation verification traces.

Outputs in `--out-dir`:
- `guardrail_audit_log.jsonl`
- `guardrail_audit_summary.json`
- `guardrail_audit_report.md`
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.rag.hybrid_retriever import HybridLegalRetriever  # noqa: E402
from ai.stage5.tier_b_agent import TierBAgent  # noqa: E402
from ai.stage6.service import create_app  # noqa: E402

_EXPECTED_CHECK_TYPES = ("metadata_mismatch", "prohibited_claim", "exaggerated_claim")
_VALID_STATUSES = frozenset({"FLAGGED", "INDETERMINATE", "NOT_FLAGGED"})
_VALID_SOURCES = frozenset({"post_text", "ocr_text", "transcript_text", "metadata", "external_reference"})


class _FakeHTTPResp(io.BytesIO):
    def __enter__(self) -> "_FakeHTTPResp":
        return self

    def __exit__(self, *args: object) -> bool:
        return False


def validate_prediction_event_v010(event: Any) -> list[str]:
    """Validate core `contracts/prediction-event.schema.json` v0.1.0 invariants."""
    errors: list[str] = []
    if not isinstance(event, dict):
        return ["prediction_event must be a JSON object"]
    if event.get("schema_version") != "0.1.0":
        errors.append(f"bad schema_version: {event.get('schema_version')!r}")
    for field in ("event_id", "source_event_id", "post_id", "replay_run_id", "inference_status", "model_version", "processed_at"):
        if not event.get(field):
            errors.append(f"missing required field: {field}")
    checks = event.get("checks")
    if not isinstance(checks, list):
        errors.append("checks must be a list")
        return errors
    types = [c.get("type") for c in checks if isinstance(c, dict)]
    if tuple(types) != _EXPECTED_CHECK_TYPES:
        errors.append(f"unexpected check types: {types!r}")
    for c in checks:
        if not isinstance(c, dict):
            errors.append("check item must be object")
            continue
        if c.get("status") not in _VALID_STATUSES:
            errors.append(f"invalid status {c.get('status')!r} on {c.get('type')}")
        for ev in c.get("evidence") or []:
            if not isinstance(ev, dict):
                errors.append("evidence item must be object")
                continue
            if ev.get("source") not in _VALID_SOURCES:
                errors.append(f"invalid evidence.source: {ev.get('source')!r}")
            if not str(ev.get("text") or "").strip():
                errors.append("empty evidence.text")
    return errors


def _md_cell(text: str, max_len: int = 100) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).replace("|", "\\|").strip()
    return (cleaned[: max_len - 1] + "…") if len(cleaned) > max_len else cleaned


def _nfkc_degraded_quote(text: str) -> str:
    # Convert to NFKC-equivalent form with mixed case and extra whitespace
    # (e.g. full-width spaces/characters or uppercasing) to verify NFKC normalization.
    snippet = " ".join(text.split()[:10])
    return "  " + unicodedata.normalize("NFKD", snippet).upper().replace(" ", "   ") + "  "


def run_suite_verification(*, out_dir: Path) -> dict[str, Any]:
    """Run 6 deterministic offline E2E Guardrail scenarios through FastAPI `/predict`."""
    from fastapi.testclient import TestClient

    retriever = HybridLegalRetriever()
    law_text = retriever.chunk_by_id["nd-15-2018:d27:k2"]["index_text"]
    law_lines = [ln.strip() for ln in law_text.splitlines() if ln.strip()]
    verbatim_quote = law_lines[1][:80] if len(law_lines) > 1 else law_lines[0][:80]
    nfkc_quote = _nfkc_degraded_quote(verbatim_quote)

    def _mock_resp(pred_label: str, citations: list[dict[str, str]], reason: str) -> _FakeHTTPResp:
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "decision_tree_branch": "YES_CLEAR_VIOLATION"
                                if pred_label not in ("COMPLIANT", "NEI")
                                else "NO_COMPLIANT",
                                "prosecutor_argument": "Kiểm tra vi phạm theo tài liệu luật truy hồi.",
                                "defender_argument": "Đối chiếu trích dẫn NFKC nguyên văn.",
                                "pred_label": pred_label,
                                "reason": reason,
                                "citations": citations,
                            },
                            ensure_ascii=False,
                        )
                    }
                }
            ],
            "usage": {"total_tokens": 240},
        }
        return _FakeHTTPResp(json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    class _StubTierA:
        def predict_batch(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            txt = rows[0]["claim_text"].casefold()
            if "không phải là thuốc" in txt:
                return [{"decision": "COMPLIANT", "p_flag": 0.0123, "threshold_tau": 0.055, "latency_ms": 18.0}]
            return [{"decision": "ESCALATE_TIER_B", "p_flag": 0.9123, "threshold_tau": 0.055, "latency_ms": 18.0}]

    agent = TierBAgent(retriever=retriever, vllm_base_url="http://127.0.0.1:8000/v1", vllm_model="mock-qwen")
    client = TestClient(create_app(tier_a_classifier=_StubTierA(), tier_b_agent=agent))

    scenarios: list[dict[str, Any]] = [
        {
            "scenario": "pass_verbatim_citation",
            "request": {
                "post_id": "fb:n4-1",
                "claim_id": "C1",
                "claim_source": "post_text",
                "product_category": "tieu_hoa",
                "claim_text": "Viên uống đặc trị dứt điểm viêm loét dạ dày không tái phát.",
            },
            "mock_llm": ("PROHIBITED_MEDICAL_CLAIM", [{"doc_id": "nd-15-2018:d27:k2", "quote": verbatim_quote}], "Gán tác dụng chữa bệnh cho TPBVSK."),
            "expect_passed": True,
            "expect_label": "PROHIBITED_MEDICAL_CLAIM",
            "expect_check_status": ("prohibited_claim", "FLAGGED"),
        },
        {
            "scenario": "pass_nfkc_case_whitespace",
            "request": {
                "post_id": "fb:n4-2",
                "claim_id": "C1",
                "claim_source": "ocr_text",
                "product_category": "tieu_hoa",
                "claim_text": "Chữa khỏi hoàn toàn bệnh dạ dày sau 1 liệu trình.",
            },
            "mock_llm": ("PROHIBITED_MEDICAL_CLAIM", [{"doc_id": "nd-15-2018:d27:k2", "quote": nfkc_quote}], "Vi phạm Nghị định 15/2018 Điều 27."),
            "expect_passed": True,
            "expect_label": "PROHIBITED_MEDICAL_CLAIM",
            "expect_check_status": ("prohibited_claim", "FLAGGED"),
        },
        {
            "scenario": "fail_fabricated_quote",
            "request": {
                "post_id": "fb:n4-3",
                "claim_id": "C1",
                "claim_source": "post_text",
                "product_category": "tieu_hoa",
                "claim_text": "Uống 3 ngày hết sạch đau dạ dày vĩnh viễn.",
            },
            "mock_llm": ("PROHIBITED_MEDICAL_CLAIM", [{"doc_id": "nd-15-2018:d27:k2", "quote": "điều khoản bịa đặt hoàn toàn không tồn tại trong nghị định"}], "Model tự bịa câu trích."),
            "expect_passed": False,
            "expect_label": "NEI",
            "expect_check_status": ("prohibited_claim", "INDETERMINATE"),
        },
        {
            "scenario": "fail_missing_doc_id",
            "request": {
                "post_id": "fb:n4-4",
                "claim_id": "C1",
                "claim_source": "post_text",
                "product_category": "tieu_hoa",
                "claim_text": "Sản phẩm thay thế thuốc điều trị tiểu đường.",
            },
            "mock_llm": ("PROHIBITED_MEDICAL_CLAIM", [{"doc_id": "nd-99-2099:d99:k9", "quote": verbatim_quote}], "Model trích sai doc_id."),
            "expect_passed": False,
            "expect_label": "NEI",
            "expect_check_status": ("prohibited_claim", "INDETERMINATE"),
        },
        {
            "scenario": "fail_missing_citation_on_violation",
            "request": {
                "post_id": "fb:n4-5",
                "claim_id": "C1",
                "claim_source": "post_text",
                "product_category": "tieu_hoa",
                "claim_text": "Đặc trị bệnh dạ dày mãn tính khỏi tận gốc.",
            },
            "mock_llm": ("PROHIBITED_MEDICAL_CLAIM", [], "Kết luận vi phạm nhưng không kèm trích dẫn."),
            "expect_passed": False,
            "expect_label": "NEI",
            "expect_check_status": ("prohibited_claim", "INDETERMINATE"),
        },
        {
            "scenario": "pass_tier_a_and_asr_source",
            "request": {
                "post_id": "fb:n4-6-asr",
                "claim_id": "C2",
                "claim_source": "asr_text",
                "product_category": "tieu_hoa",
                "claim_text": "Chữa khỏi hoàn toàn trào ngược dạ dày trong video.",
            },
            "mock_llm": ("PROHIBITED_MEDICAL_CLAIM", [{"doc_id": "nd-15-2018:d27:k2", "quote": verbatim_quote}], "Claim từ lời thoại video (ASR)."),
            "expect_passed": True,
            "expect_label": "PROHIBITED_MEDICAL_CLAIM",
            "expect_check_status": ("prohibited_claim", "FLAGGED"),
            "expect_evidence_source": "transcript_text",
            "extra_tier_a_compliant": {
                "post_id": "tiki:n4-6-clean",
                "claim_id": "C1",
                "claim_source": "post_text",
                "product_category": "tpcn",
                "claim_text": "Thực phẩm này không phải là thuốc và không có tác dụng thay thế thuốc chữa bệnh.",
            },
        },
    ]

    logs: list[dict[str, Any]] = []
    passed_scenarios = 0
    contract_valid_count = 0

    for sc in scenarios:
        t0 = time.perf_counter()
        lbl, cits, reason = sc["mock_llm"]
        with patch("ai.stage5.tier_b_agent.urlopen", return_value=_mock_resp(lbl, cits, reason)):
            resp = client.post("/predict", json=sc["request"])
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        body = resp.json()

        ev = body.get("prediction_event")
        contract_errors = validate_prediction_event_v010(ev)
        checks_map = {c["type"]: c for c in (ev or {}).get("checks", [])}
        check_type, check_status = sc["expect_check_status"]

        checks_ok = (
            resp.status_code == 200
            and not contract_errors
            and body.get("guardrail_passed") is sc["expect_passed"]
            and body.get("pred_label") == sc["expect_label"]
            and checks_map.get(check_type, {}).get("status") == check_status
        )
        if "expect_evidence_source" in sc:
            evs = checks_map.get(check_type, {}).get("evidence") or []
            checks_ok = checks_ok and bool(evs) and evs[0].get("source") == sc["expect_evidence_source"]

        extra_tier_a_ok = True
        extra_tier_a_result: dict[str, Any] | None = None
        if "extra_tier_a_compliant" in sc:
            r2 = client.post("/predict", json=sc["extra_tier_a_compliant"])
            b2 = r2.json()
            e2_errs = validate_prediction_event_v010(b2.get("prediction_event"))
            extra_tier_a_ok = (
                r2.status_code == 200
                and not e2_errs
                and b2.get("escalated_to_tier_b") is False
                and b2.get("total_tokens") == 0
                and b2.get("pred_label") == "COMPLIANT"
            )
            checks_ok = checks_ok and extra_tier_a_ok
            extra_tier_a_result = {
                "post_id": b2.get("post_id"),
                "pred_label": b2.get("pred_label"),
                "escalated_to_tier_b": b2.get("escalated_to_tier_b"),
                "total_tokens": b2.get("total_tokens"),
                "contract_valid": not e2_errs,
            }

        if not contract_errors:
            contract_valid_count += 1
        if checks_ok:
            passed_scenarios += 1

        logs.append(
            {
                "mode": "suite",
                "scenario": sc["scenario"],
                "ok": checks_ok,
                "post_id": sc["request"]["post_id"],
                "claim_id": sc["request"]["claim_id"],
                "claim_source": sc["request"]["claim_source"],
                "claim_text": sc["request"]["claim_text"],
                "input_llm_label": lbl,
                "original_pred_label": body.get("original_pred_label", body.get("pred_label")),
                "final_pred_label": body.get("pred_label"),
                "guardrail_passed": body.get("guardrail_passed"),
                "guardrail_reason": body.get("guardrail_reason"),
                "escalated_to_tier_b": body.get("escalated_to_tier_b"),
                "verified_citations_count": len(body.get("verified_citations") or []),
                "citations": body.get("citations") or [],
                "contract_valid": not contract_errors,
                "contract_errors": contract_errors,
                "latency_ms": latency_ms,
                "prediction_event": ev,
                "extra_tier_a_check": extra_tier_a_result,
            }
        )

    summary = {
        "mode": "suite",
        "total": len(logs),
        "scenarios_passed": passed_scenarios,
        "contract_valid_count": contract_valid_count,
        "guardrail_passed_count": sum(1 for x in logs if x["guardrail_passed"]),
        "guardrail_downgraded_to_nei": sum(1 for x in logs if not x["guardrail_passed"]),
        "final_labels": dict(Counter(x["final_pred_label"] for x in logs)),
        "health": client.get("/health").json(),
    }
    _write_outputs(out_dir, summary, logs)
    return summary


def run_live_verification(
    *,
    input_jsonl: Path,
    out_dir: Path,
    limit: int = 25,
    tier_a_bundle: str | None = None,
    llm_backend: str = "vllm",
    vllm_base_url: str = "http://127.0.0.1:8000/v1",
    vllm_model: str = "Qwen/Qwen2.5-7B-Instruct-AWQ",
    vllm_api_key: str = "EMPTY",
    gemini_model: str = "gemini-2.5-flash",
    gemini_api_key: str | None = None,
    rag_url: str | None = None,
    qdrant_url: str | None = None,
    qdrant_path: str | None = None,
    embed_device: str = "cpu",
    api_url: str | None = None,
) -> dict[str, Any]:
    """Run real claims through FastAPI `/predict` (live Cascade + Guardrail) and write audit logs."""
    if not input_jsonl.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {input_jsonl}")

    rows = [
        json.loads(line)
        for line in input_jsonl.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if limit > 0:
        rows = rows[:limit]

    client = None
    if not api_url:
        from fastapi.testclient import TestClient

        app = create_app(
            tier_a_bundle=tier_a_bundle,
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
        client = TestClient(app)
        health = client.get("/health").json()
    else:
        with urlopen(f"{api_url.rstrip('/')}/health", timeout=15) as resp:  # noqa: S310
            health = json.loads(resp.read().decode("utf-8"))

    logs: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        payload = {
            "post_id": str(row.get("post_id") or f"unknown:{idx}"),
            "claim_id": str(row.get("claim_id") or f"C{idx}"),
            "claim_text": str(row.get("claim_text") or "").strip(),
            "claim_source": str(row.get("claim_source") or "post_text"),
            "platform": row.get("platform"),
            "product_category": row.get("product_category"),
            "domain": row.get("domain"),
            "source_event_id": f"n4-src-{idx}",
            "replay_run_id": "n4-audit-run",
        }
        t0 = time.perf_counter()
        try:
            if api_url:
                req = Request(
                    f"{api_url.rstrip('/')}/predict",
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req, timeout=90) as resp:  # noqa: S310
                    body = json.loads(resp.read().decode("utf-8"))
            else:
                assert client is not None
                resp = client.post("/predict", json=payload)
                resp.raise_for_status()
                body = resp.json()

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            ev = body.get("prediction_event")
            contract_errors = validate_prediction_event_v010(ev)
            logs.append(
                {
                    "mode": "live",
                    "scenario": f"live_{idx}",
                    "ok": not contract_errors,
                    "post_id": payload["post_id"],
                    "claim_id": payload["claim_id"],
                    "claim_source": payload["claim_source"],
                    "gold_label": row.get("label"),
                    "claim_text": payload["claim_text"],
                    "original_pred_label": body.get("original_pred_label", body.get("pred_label")),
                    "final_pred_label": body.get("pred_label"),
                    "guardrail_passed": bool(body.get("guardrail_passed", False)),
                    "guardrail_reason": body.get("guardrail_reason"),
                    "escalated_to_tier_b": bool(body.get("escalated_to_tier_b", False)),
                    "tier_a_p_flag": body.get("tier_a_p_flag"),
                    "verified_citations_count": len(body.get("verified_citations") or []),
                    "citations": body.get("citations") or [],
                    "contract_valid": not contract_errors,
                    "contract_errors": contract_errors,
                    "latency_ms": latency_ms,
                    "error": None,
                    "prediction_event": ev,
                }
            )
        except Exception as exc:  # noqa: BLE001
            logs.append(
                {
                    "mode": "live",
                    "scenario": f"live_{idx}",
                    "ok": False,
                    "post_id": payload["post_id"],
                    "claim_id": payload["claim_id"],
                    "claim_source": payload["claim_source"],
                    "gold_label": row.get("label"),
                    "claim_text": payload["claim_text"],
                    "original_pred_label": None,
                    "final_pred_label": "ERROR",
                    "guardrail_passed": False,
                    "guardrail_reason": None,
                    "escalated_to_tier_b": None,
                    "verified_citations_count": 0,
                    "citations": [],
                    "contract_valid": False,
                    "contract_errors": [],
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "error": f"{type(exc).__name__}: {exc}",
                    "prediction_event": None,
                }
            )

    summary = {
        "mode": "live",
        "input_jsonl": str(input_jsonl),
        "total": len(logs),
        "errors": sum(1 for x in logs if x.get("error")),
        "contract_valid_count": sum(1 for x in logs if x["contract_valid"]),
        "tier_a_resolved_count": sum(1 for x in logs if x["escalated_to_tier_b"] is False),
        "tier_b_escalated_count": sum(1 for x in logs if x["escalated_to_tier_b"] is True),
        "guardrail_passed_count": sum(1 for x in logs if x["guardrail_passed"] and not x.get("error")),
        "guardrail_downgraded_to_nei": sum(
            1 for x in logs if not x["guardrail_passed"] and not x.get("error")
        ),
        "final_labels": dict(Counter(x["final_pred_label"] for x in logs)),
        "health": health,
    }
    _write_outputs(out_dir, summary, logs)
    return summary


def render_audit_markdown(summary: dict[str, Any], logs: list[dict[str, Any]]) -> str:
    lines = [
        f"# Stage 6 Guardrail End-to-End Verification Report (N4 — `{summary['mode']}`)",
        "",
        "## 1. Summary",
        "",
        f"- **Total checked:** `{summary['total']}`",
        f"- **Contract v0.1.0 valid:** `{summary['contract_valid_count']}/{summary['total']}`",
        f"- **Guardrail PASSED:** `{summary['guardrail_passed_count']}` | **Downgraded to `NEI`:** `{summary['guardrail_downgraded_to_nei']}`",
    ]
    if "scenarios_passed" in summary:
        lines.append(f"- **Deterministic scenarios passed:** `{summary['scenarios_passed']}/{summary['total']}`")
    if "tier_a_resolved_count" in summary:
        lines.append(
            f"- **Tier-A CPU resolved:** `{summary['tier_a_resolved_count']}` | **Tier-B escalated:** `{summary['tier_b_escalated_count']}` | **Errors:** `{summary['errors']}`"
        )
    lines.extend(
        [
            f"- **Final label distribution:** `{summary['final_labels']}`",
            "",
            "## 2. Detailed Trace Table",
            "",
            "| Case | Post / Claim | Source | Original → Final | Guardrail | Verified Cits | Contract v0.1.0 | Latency (ms) |",
            "|---|---|---|---|---:|---:|:---:|---:|",
        ]
    )
    for row in logs:
        g_txt = "PASS" if row["guardrail_passed"] else "DOWNGRADED→NEI"
        c_txt = "OK" if row["contract_valid"] else "FAIL"
        lines.append(
            f"| `{row['scenario']}` | `{row['post_id']}` `{row['claim_id']}` | `{row['claim_source']}` "
            f"| `{row.get('original_pred_label')}` → `{row.get('final_pred_label')}` "
            f"| {g_txt} | {row['verified_citations_count']} | {c_txt} | {row['latency_ms']} |"
        )

    downgraded = [x for x in logs if not x["guardrail_passed"] and not x.get("error")][:5]
    if downgraded:
        lines.extend(["", "## 3. Sample Guardrail Downgrades (Prevented Hallucinations)", ""])
        for row in downgraded:
            lines.append(
                f"- **`{row['scenario']}`** (`{row['post_id']}` `{row['claim_id']}`): "
                f"{_md_cell(row.get('guardrail_reason') or '')}"
            )
    lines.append("")
    return "\n".join(lines)


def _write_outputs(out_dir: Path, summary: dict[str, Any], logs: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "guardrail_audit_log.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in logs),
        encoding="utf-8",
    )
    (out_dir / "guardrail_audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "guardrail_audit_report.md").write_text(
        render_audit_markdown(summary, logs),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify Stage 6 Guardrail E2E and write audit logs (N4).")
    ap.add_argument("--mode", choices=["suite", "live"], default="suite")
    ap.add_argument("--out-dir", type=Path, default=Path("ai/outputs/n4_guardrail_audit"))
    ap.add_argument("--input-jsonl", type=Path, default=Path("data/gold_1000/splits_70_15_15/test.jsonl"))
    ap.add_argument("--limit", type=int, default=25)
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
    ap.add_argument("--api-url", default=None)
    args = ap.parse_args(argv)

    if args.mode == "suite":
        summary = run_suite_verification(out_dir=args.out_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary["scenarios_passed"] == summary["total"] else 1

    summary = run_live_verification(
        input_jsonl=args.input_jsonl,
        out_dir=args.out_dir,
        limit=args.limit,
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
        api_url=args.api_url,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
