"""Plug-in evaluation runners for Single LLM, Single RAG, Dual-RAG, and Cascade (T19+T20+T21)."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence
from urllib.request import Request, urlopen

from ai.stage3.claim_decomposer import _parse_json_content
from eval.schema import LABELS_6, Citation, EvalPrediction, RetrievedContext, normalize_6class_label

PRED_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["pred_label", "reason", "citations"],
    "properties": {
        "pred_label": {"type": "string", "enum": list(LABELS_6)},
        "reason": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["doc_id", "quote"],
                "properties": {
                    "doc_id": {"type": "string"},
                    "quote": {"type": "string"},
                },
            },
        },
    },
}

_SYSTEM_PROMPT = (
    "Bạn là chuyên gia pháp lý y tế Việt Nam. Hãy phân loại tuyên bố quảng cáo (claim) vào đúng 1 trong 6 nhãn: "
    "COMPLIANT, PROHIBITED_MEDICAL_CLAIM, EXAGGERATED_ABSOLUTE_CLAIM, MISLEADING_AUTHORITY_ENDORSEMENT, "
    "METADATA_MISMATCH_OR_UNVERIFIED_REG, hoặc NEI. "
    "Khi có tài liệu RAG kèm `doc_id`, hãy trích `quote` nguyên văn từ tài liệu (không tự bịa trích dẫn). "
    "Nếu không có tài liệu RAG, để `citations` là mảng rỗng []."
)


def _post_json(url: str, payload: dict[str, Any], *, headers: dict[str, str] | None = None, timeout: float = 60.0) -> dict[str, Any]:
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    with urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def _call_vllm_classify(
    row: dict[str, Any],
    *,
    base_url: str,
    model_name: str,
    api_key: str,
    contexts: list[RetrievedContext] | None = None,
    timeout: float = 60.0,
) -> tuple[str, str, list[Citation], int, float]:
    ctx_block = ""
    if contexts:
        formatted = "\n".join(f"[{c.doc_id}] ({c.source}): {c.text}" for c in contexts)
        ctx_block = f"\n\n[TÀI LIỆU ĐỐI CHIẾU]\n{formatted}"

    user_prompt = (
        f"Nền tảng: {row.get('platform') or 'unknown'} | Nhóm ngành: {row.get('product_category') or row.get('domain') or 'khac'}\n"
        f"Nguồn claim: {row.get('claim_source') or 'post_text'}\n"
        f"Claim: {row['claim_text']}"
        f"{ctx_block}"
    )
    payload = {
        "model": model_name,
        "temperature": 0.0,
        "max_tokens": 512,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "claim_classification", "strict": True, "schema": PRED_JSON_SCHEMA},
        },
    }
    t0 = time.perf_counter()
    body = _post_json(
        f"{base_url.rstrip('/')}/chat/completions",
        payload,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    content = body["choices"][0]["message"]["content"]
    parsed = _parse_json_content(content)

    pred_label = normalize_6class_label(parsed.get("pred_label"))
    reason = str(parsed.get("reason") or "").strip()
    citations = [
        Citation(doc_id=str(c.get("doc_id") or ""), quote=str(c.get("quote") or ""))
        for c in (parsed.get("citations") or [])
        if isinstance(c, dict) and c.get("doc_id")
    ]
    usage = body.get("usage") or {}
    total_tokens = int(usage.get("total_tokens") or (int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)))
    return pred_label, reason, citations, total_tokens, latency_ms


def _query_rag_service(rag_url: str, claim_text: str, *, mode: str, top_k: int = 5, timeout: float = 30.0) -> tuple[list[RetrievedContext], float]:
    t0 = time.perf_counter()
    resp = _post_json(rag_url, {"claim": claim_text, "query": claim_text, "mode": mode, "top_k": top_k}, timeout=timeout)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    raw_items = resp.get("evidences") or resp.get("chunks") or resp.get("results") or []
    contexts: list[RetrievedContext] = []
    for idx, item in enumerate(raw_items, start=1):
        if not isinstance(item, dict):
            continue
        doc_id = str(item.get("doc_id") or item.get("id") or f"doc_{idx}")
        text = str(item.get("text") or item.get("content") or "").strip()
        src = str(item.get("source") or mode)
        if text:
            contexts.append(RetrievedContext(doc_id=doc_id, text=text, source=src))
    return contexts, latency_ms


class BaseSystemRunner:
    name: str = "base"

    def predict_one(self, row: dict[str, Any]) -> EvalPrediction:
        raise NotImplementedError

    def predict_all(self, rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        return [asdict(self.predict_one(row)) for row in rows]


class SingleLLMRunner(BaseSystemRunner):
    name = "single_llm"

    def __init__(self, *, vllm_base_url: str, vllm_model: str, vllm_api_key: str = "EMPTY", timeout: float = 60.0) -> None:
        self.vllm_base_url = vllm_base_url
        self.vllm_model = vllm_model
        self.vllm_api_key = vllm_api_key
        self.timeout = timeout

    def predict_one(self, row: dict[str, Any]) -> EvalPrediction:
        try:
            lbl, reason, citations, tokens, lat_ms = _call_vllm_classify(
                row,
                base_url=self.vllm_base_url,
                model_name=self.vllm_model,
                api_key=self.vllm_api_key,
                contexts=None,
                timeout=self.timeout,
            )
            return EvalPrediction(
                post_id=str(row["post_id"]),
                claim_id=str(row["claim_id"]),
                system_name=self.name,
                pred_label=lbl,
                pred_binary=0 if lbl == "COMPLIANT" else 1,
                reason=reason,
                citations=citations,
                latency_ms=round(lat_ms, 2),
                total_tokens=tokens,
                escalated_to_tier_b=True,
            )
        except Exception as exc:
            return EvalPrediction(
                post_id=str(row["post_id"]),
                claim_id=str(row["claim_id"]),
                system_name=self.name,
                pred_label="NEI",
                pred_binary=1,
                error=f"{type(exc).__name__}: {exc}",
            )


class RagLLMRunner(BaseSystemRunner):
    def __init__(
        self,
        *,
        mode: str,
        rag_url: str | None = None,
        local_retriever: Any | None = None,
        vllm_base_url: str,
        vllm_model: str,
        vllm_api_key: str = "EMPTY",
        top_k: int = 5,
        timeout: float = 60.0,
    ) -> None:
        self.name = mode
        self.mode = mode
        self.rag_url = rag_url
        self.local_retriever = local_retriever
        self.vllm_base_url = vllm_base_url
        self.vllm_model = vllm_model
        self.vllm_api_key = vllm_api_key
        self.top_k = top_k
        self.timeout = timeout

    def predict_one(self, row: dict[str, Any]) -> EvalPrediction:
        try:
            if self.local_retriever is not None:
                from ai.rag.service import infer_product_scope

                t0 = time.perf_counter()
                res = self.local_retriever.retrieve(
                    row["claim_text"],
                    mode=self.mode,
                    product_scope=infer_product_scope(row),
                    top_k=self.top_k,
                )
                rag_ms = (time.perf_counter() - t0) * 1000.0
                contexts = [
                    RetrievedContext(doc_id=ev["doc_id"], text=ev["text"], source=ev["source"])
                    for ev in res["evidences"]
                ]
            elif self.rag_url:
                contexts, rag_ms = _query_rag_service(
                    self.rag_url, row["claim_text"], mode=self.mode, top_k=self.top_k, timeout=self.timeout
                )
            else:
                raise ValueError(f"Provide either rag_url or local_retriever for {self.mode}")

            lbl, reason, citations, tokens, llm_ms = _call_vllm_classify(
                row,
                base_url=self.vllm_base_url,
                model_name=self.vllm_model,
                api_key=self.vllm_api_key,
                contexts=contexts,
                timeout=self.timeout,
            )
            return EvalPrediction(
                post_id=str(row["post_id"]),
                claim_id=str(row["claim_id"]),
                system_name=self.name,
                pred_label=lbl,
                pred_binary=0 if lbl == "COMPLIANT" else 1,
                reason=reason,
                citations=citations,
                retrieved_contexts=contexts,
                latency_ms=round(rag_ms + llm_ms, 2),
                total_tokens=tokens,
                escalated_to_tier_b=True,
            )
        except Exception as exc:
            return EvalPrediction(
                post_id=str(row["post_id"]),
                claim_id=str(row["claim_id"]),
                system_name=self.name,
                pred_label="NEI",
                pred_binary=1,
                error=f"{type(exc).__name__}: {exc}",
            )


class CascadeRunner(BaseSystemRunner):
    """Cascade T19 (CPU ONNX Tier A) -> T20/T21 Guardrail HTTP API or in-process TierBAgent + Guardrail."""

    name = "cascade"

    def __init__(
        self,
        *,
        tier_a_classifier: Any,
        guardrail_url: str | None = None,
        rag_url: str | None = None,
        in_process: bool = False,
        local_retriever: Any | None = None,
        vllm_base_url: str = "http://127.0.0.1:8000/v1",
        vllm_model: str = "Qwen/Qwen2.5-7B-Instruct-AWQ",
        vllm_api_key: str = "EMPTY",
        timeout: float = 60.0,
    ) -> None:
        self.tier_a = tier_a_classifier
        self.guardrail_url = guardrail_url
        self.timeout = timeout
        self.tier_b_agent: Any = None
        self.fallback_runner: BaseSystemRunner | None = None
        if not guardrail_url:
            if in_process or local_retriever is not None:
                from ai.stage5.tier_b_agent import TierBAgent

                self.tier_b_agent = TierBAgent(
                    retriever=local_retriever,
                    vllm_base_url=vllm_base_url,
                    vllm_model=vllm_model,
                    vllm_api_key=vllm_api_key,
                    timeout=timeout,
                )
            elif rag_url:
                self.fallback_runner = RagLLMRunner(
                    mode="dual_rag",
                    rag_url=rag_url,
                    vllm_base_url=vllm_base_url,
                    vllm_model=vllm_model,
                    vllm_api_key=vllm_api_key,
                    timeout=timeout,
                )
            else:
                self.fallback_runner = SingleLLMRunner(
                    vllm_base_url=vllm_base_url,
                    vllm_model=vllm_model,
                    vllm_api_key=vllm_api_key,
                    timeout=timeout,
                )

    def predict_one(self, row: dict[str, Any]) -> EvalPrediction:
        t0 = time.perf_counter()
        tier_a_res = self.tier_a.predict_batch([row])[0]
        p_flag = float(tier_a_res["p_flag"])
        tier_a_ms = float(tier_a_res.get("latency_ms") or ((time.perf_counter() - t0) * 1000.0))

        if tier_a_res["decision"] == "COMPLIANT":
            return EvalPrediction(
                post_id=str(row["post_id"]),
                claim_id=str(row["claim_id"]),
                system_name=self.name,
                pred_label="COMPLIANT",
                pred_binary=0,
                reason=f"Tier-A CPU ONNX cleared (p_flag={p_flag:.4f} < tau={tier_a_res['threshold_tau']})",
                latency_ms=round(tier_a_ms, 2),
                total_tokens=0,
                escalated_to_tier_b=False,
                tier_a_p_flag=p_flag,
            )

        if self.tier_b_agent is not None:
            try:
                from ai.stage6.guardrail import verify_and_guardrail

                raw_b = self.tier_b_agent.evaluate_claim(row)
                guarded = verify_and_guardrail(raw_b)
                return EvalPrediction(
                    post_id=str(row["post_id"]),
                    claim_id=str(row["claim_id"]),
                    system_name=self.name,
                    pred_label=guarded["pred_label"],
                    pred_binary=0 if guarded["pred_label"] == "COMPLIANT" else 1,
                    reason=str(guarded.get("reason") or ""),
                    citations=[
                        Citation(doc_id=str(c["doc_id"]), quote=str(c["quote"]))
                        for c in (guarded.get("verified_citations") or guarded.get("citations") or [])
                    ],
                    retrieved_contexts=[
                        RetrievedContext(doc_id=str(c["doc_id"]), text=str(c["text"]), source=str(c.get("source") or "dual_rag"))
                        for c in (guarded.get("retrieved_contexts") or [])
                    ],
                    latency_ms=round(tier_a_ms + float(guarded.get("latency_ms") or 0.0), 2),
                    total_tokens=int(guarded.get("total_tokens") or 0),
                    escalated_to_tier_b=True,
                    tier_a_p_flag=p_flag,
                )
            except Exception as exc:
                return EvalPrediction(
                    post_id=str(row["post_id"]),
                    claim_id=str(row["claim_id"]),
                    system_name=self.name,
                    pred_label="NEI",
                    pred_binary=1,
                    escalated_to_tier_b=True,
                    tier_a_p_flag=p_flag,
                    error=f"{type(exc).__name__}: {exc}",
                )

        if self.guardrail_url:
            try:
                t1 = time.perf_counter()
                resp = _post_json(self.guardrail_url, row, timeout=self.timeout)
                tier_b_ms = (time.perf_counter() - t1) * 1000.0
                lbl = normalize_6class_label(resp.get("pred_label") or resp.get("decision_label"))
                contexts = [
                    RetrievedContext(doc_id=str(c.get("doc_id") or ""), text=str(c.get("text") or ""))
                    for c in (resp.get("retrieved_contexts") or [])
                    if isinstance(c, dict)
                ]
                citations = [
                    Citation(doc_id=str(c.get("doc_id") or ""), quote=str(c.get("quote") or ""))
                    for c in (resp.get("citations") or [])
                    if isinstance(c, dict) and c.get("doc_id")
                ]
                return EvalPrediction(
                    post_id=str(row["post_id"]),
                    claim_id=str(row["claim_id"]),
                    system_name=self.name,
                    pred_label=lbl,
                    pred_binary=0 if lbl == "COMPLIANT" else 1,
                    reason=str(resp.get("reason") or ""),
                    citations=citations,
                    retrieved_contexts=contexts,
                    latency_ms=round(tier_a_ms + tier_b_ms, 2),
                    total_tokens=int(resp.get("total_tokens") or 0),
                    escalated_to_tier_b=True,
                    tier_a_p_flag=p_flag,
                )
            except Exception as exc:
                return EvalPrediction(
                    post_id=str(row["post_id"]),
                    claim_id=str(row["claim_id"]),
                    system_name=self.name,
                    pred_label="NEI",
                    pred_binary=1,
                    escalated_to_tier_b=True,
                    tier_a_p_flag=p_flag,
                    error=f"{type(exc).__name__}: {exc}",
                )

        assert self.fallback_runner is not None
        sub = self.fallback_runner.predict_one(row)
        sub.system_name = self.name
        sub.latency_ms = round(tier_a_ms + sub.latency_ms, 2)
        sub.escalated_to_tier_b = True
        sub.tier_a_p_flag = p_flag
        return sub
