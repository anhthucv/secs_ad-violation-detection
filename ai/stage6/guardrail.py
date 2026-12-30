"""Stage 6 Guardrail (T21): verify RAG doc_id + NFKC quote substring, downgrade hallucinations to NEI, and build Prediction Event v0.1.0."""

from __future__ import annotations

import re
import unicodedata
import uuid
from datetime import datetime, timezone
from typing import Any

from eval.metrics import check_citation_faithfulness

_VALID_EVIDENCE_SOURCES = frozenset({"post_text", "ocr_text", "transcript_text", "metadata", "external_reference"})


def _nfkc_strip(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "")).strip()


def verify_and_guardrail(
    tier_b_result: dict[str, Any],
    *,
    require_citation_for_violation: bool = True,
) -> dict[str, Any]:
    """Enforce S6 non-hallucination rules: invalid citations or missing RAG quotes downgrade to NEI."""
    out = dict(tier_b_result)
    pred_label = str(out.get("pred_label") or "NEI")
    faith = check_citation_faithfulness(out)

    guardrail_passed = True
    guardrail_reason: str | None = None
    verified_citations = []

    contexts = {str(c.get("doc_id") or ""): _nfkc_strip(str(c.get("text") or "")) for c in (out.get("retrieved_contexts") or [])}
    for cit in out.get("citations") or []:
        did = str(cit.get("doc_id") or "")
        quote_norm = _nfkc_strip(str(cit.get("quote") or ""))
        if did in contexts and quote_norm and quote_norm.casefold() in contexts[did].casefold():
            verified_citations.append({"doc_id": did, "quote": str(cit.get("quote") or "")})

    if not faith["all_faithful"]:
        guardrail_passed = False
        guardrail_reason = f"Guardrail downgraded to NEI: ungrounded citations {faith['ungrounded']}"
    elif (
        require_citation_for_violation
        and pred_label not in ("COMPLIANT", "NEI")
        and contexts
        and not verified_citations
    ):
        guardrail_passed = False
        guardrail_reason = "Guardrail downgraded to NEI: violation verdict lacks a verified NFKC RAG citation"

    if not guardrail_passed:
        out["original_pred_label"] = pred_label
        out["pred_label"] = "NEI"
        base_reason = str(out.get("reason") or "").strip()
        out["reason"] = f"{base_reason} [{guardrail_reason}]".strip() if base_reason else guardrail_reason

    out["guardrail_passed"] = guardrail_passed
    out["guardrail_reason"] = guardrail_reason
    out["verified_citations"] = verified_citations
    return out


def _map_label_to_check_type(label: str) -> str:
    if label == "METADATA_MISMATCH_OR_UNVERIFIED_REG":
        return "metadata_mismatch"
    if label == "EXAGGERATED_ABSOLUTE_CLAIM":
        return "exaggerated_claim"
    return "prohibited_claim"


def build_prediction_event_v010(
    *,
    post_id: str,
    source_event_id: str,
    replay_run_id: str,
    guarded_results: list[dict[str, Any]],
    model_version: str = "cascade-tier-a-b-v0.1.0",
    processing_time_ms: float | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    """Build a schema-compliant `contracts/prediction-event.schema.json` v0.1.0 payload."""
    buckets: dict[str, list[dict[str, Any]]] = {
        "metadata_mismatch": [],
        "prohibited_claim": [],
        "exaggerated_claim": [],
    }
    for res in guarded_results:
        lbl = str(res.get("pred_label") or "NEI")
        buckets[_map_label_to_check_type(lbl)].append(res)

    checks: list[dict[str, Any]] = []
    for ctype in ("metadata_mismatch", "prohibited_claim", "exaggerated_claim"):
        items = buckets[ctype]
        flagged = [x for x in items if x.get("pred_label") not in ("COMPLIANT", "NEI")]
        nei = [x for x in items if x.get("pred_label") == "NEI"]

        if flagged:
            status = "FLAGGED"
            active = flagged
        elif nei:
            status = "INDETERMINATE"
            active = nei
        else:
            status = "NOT_FLAGGED"
            active = []

        # Every claim is sent, not only the active ones, so a reviewer can catch what the model missed.
        evidences: list[dict[str, Any]] = []
        for x in [*flagged, *nei, *(x for x in items if x.get("pred_label") == "COMPLIANT")]:
            src = str(x.get("claim_source") or "post_text")
            if src not in _VALID_EVIDENCE_SOURCES:
                src = "post_text"
            txt = _nfkc_strip(str(x.get("claim_text") or ""))
            if txt:
                ev: dict[str, Any] = {"source": src, "text": txt}
                cits = x.get("verified_citations") or x.get("citations") or []
                if cits and isinstance(cits[0], dict) and cits[0].get("doc_id"):
                    ev["regulation_reference"] = str(cits[0]["doc_id"])
                for key, value in (("claim_id", x.get("claim_id")), ("label", x.get("pred_label")),
                                   ("reason", _nfkc_strip(str(x.get("reason") or ""))[:600])):
                    if value:
                        ev[key] = str(value)
                evidences.append(ev)
        reasons = [_nfkc_strip(str(x["reason"])) for x in active if x.get("reason")]

        check_obj: dict[str, Any] = {
            "type": ctype,
            "status": status,
            "evidence": evidences,
        }
        if reasons:
            check_obj["reason"] = " | ".join(reasons)[:600]
        checks.append(check_obj)

    payload: dict[str, Any] = {
        "schema_version": "0.1.0",
        "event_id": event_id or f"pred-{uuid.uuid4().hex[:12]}",
        "source_event_id": source_event_id,
        "post_id": post_id,
        "replay_run_id": replay_run_id,
        "inference_status": "SUCCESS",
        "model_version": model_version,
        "processed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checks": checks,
    }
    if processing_time_ms is not None and processing_time_ms >= 0:
        payload["processing_time_ms"] = round(float(processing_time_ms), 2)
    return payload
