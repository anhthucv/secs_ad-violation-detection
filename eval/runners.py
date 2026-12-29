"""Plug-in evaluation runners: phrase filter, whole-post PhoBERT, Single LLM, Single RAG, Dual-RAG, and Cascade."""

from __future__ import annotations

import json
import threading
import time
from typing import Any
from urllib.request import Request, urlopen

from ai.stage3.claim_decomposer import _parse_json_content
from eval.schema import (
    ERROR_LABEL,
    FLAGGED_LABEL,
    LABELS_6,
    Citation,
    EvalPrediction,
    RetrievedContext,
    normalize_6class_label,
)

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
) -> dict[str, Any]:
    """Return the `EvalPrediction` fields the LLM call fills in."""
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

    pred_label = normalize_6class_label(parsed.get("pred_label"), strict=True)
    usage = body.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    return {
        "pred_label": pred_label,
        "pred_binary": int(pred_label != "COMPLIANT"),
        "reason": str(parsed.get("reason") or "").strip(),
        "citations": _citations(parsed.get("citations")),
        "total_tokens": int(usage.get("total_tokens") or prompt_tokens + completion_tokens),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_ms": latency_ms,
        "stage_ms": {"llm": latency_ms},
    }


def _citations(items: Any) -> list[Citation]:
    return [
        Citation(doc_id=str(c.get("doc_id") or ""), quote=str(c.get("quote") or ""))
        for c in (items or [])
        if isinstance(c, dict) and c.get("doc_id")
    ]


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

    def _predict(self, row: dict[str, Any]) -> EvalPrediction:
        raise NotImplementedError

    def _result(self, row: dict[str, Any], **fields: Any) -> EvalPrediction:
        return EvalPrediction(
            post_id=str(row["post_id"]), claim_id=str(row["claim_id"]), system_name=self.name, **fields
        )

    def _error(self, row: dict[str, Any], exc: Exception, **fields: Any) -> EvalPrediction:
        return self._result(
            row, pred_label=ERROR_LABEL, pred_binary=None, error=f"{type(exc).__name__}: {exc}", **fields
        )

    def predict_one(self, row: dict[str, Any]) -> EvalPrediction:
        try:
            return self._predict(row)
        except Exception as exc:  # one failed call must not stop the run; metrics exclude it
            return self._error(row, exc)


class PhraseFilterRunner(BaseSystemRunner):
    """B1: Stage 2 phrase dictionary alone. Any phrase outside the `compliance` group flags the text."""

    name = "phrase_filter"

    def __init__(self, phrases: list[dict[str, Any]]) -> None:
        from streaming.phrases import compile_phrases

        self.patterns = compile_phrases([p for p in phrases if p.get("group") != "compliance"])

    def _predict(self, row: dict[str, Any]) -> EvalPrediction:
        from streaming.phrases import match_phrases

        t0 = time.perf_counter()
        hits = sorted({m["phrase_id"] for m in match_phrases(row["claim_text"], self.patterns)})
        return self._result(
            row,
            pred_label=FLAGGED_LABEL if hits else "COMPLIANT",
            pred_binary=int(bool(hits)),
            reason=", ".join(hits),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            escalated_to_tier_b=False,
            binary_only=True,
        )


class PostPhoBERTRunner(BaseSystemRunner):
    """B2: PhoBERT trained on whole posts (`post_train.jsonl`), no claim decomposition and no Tier B."""

    name = "post_phobert"

    def __init__(self, classifier: Any) -> None:
        self.classifier = classifier

    def _predict(self, row: dict[str, Any]) -> EvalPrediction:
        t0 = time.perf_counter()
        res = self.classifier.predict_batch([row])[0]
        flagged = res["decision"] != "COMPLIANT"
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return self._result(
            row,
            pred_label=FLAGGED_LABEL if flagged else "COMPLIANT",
            pred_binary=int(flagged),
            latency_ms=ms,
            stage_ms={"tier_a": ms},
            escalated_to_tier_b=False,
            tier_a_p_flag=float(res["p_flag"]),
            binary_only=True,
        )


class SingleLLMRunner(BaseSystemRunner):
    name = "single_llm"

    def __init__(self, *, vllm_base_url: str, vllm_model: str, vllm_api_key: str = "EMPTY", timeout: float = 60.0) -> None:
        self.vllm_base_url = vllm_base_url
        self.vllm_model = vllm_model
        self.vllm_api_key = vllm_api_key
        self.timeout = timeout

    def _predict(self, row: dict[str, Any]) -> EvalPrediction:
        return self._result(row, **_call_vllm_classify(
            row,
            base_url=self.vllm_base_url,
            model_name=self.vllm_model,
            api_key=self.vllm_api_key,
            timeout=self.timeout,
        ))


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
        if local_retriever is None and not rag_url:
            raise ValueError(f"Provide either rag_url or local_retriever for {mode}")
        self.name = mode
        self.mode = mode
        self.rag_url = rag_url
        self.local_retriever = local_retriever
        self.vllm_base_url = vllm_base_url
        self.vllm_model = vllm_model
        self.vllm_api_key = vllm_api_key
        self.top_k = top_k
        self.timeout = timeout

    def _predict(self, row: dict[str, Any]) -> EvalPrediction:
        if self.local_retriever is not None:
            from ai.rag.service import infer_product_scope

            t0 = time.perf_counter()
            res = self.local_retriever.retrieve(
                row["claim_text"], mode=self.mode, product_scope=infer_product_scope(row), top_k=self.top_k
            )
            rag_ms = (time.perf_counter() - t0) * 1000.0
            contexts = [
                RetrievedContext(doc_id=ev["doc_id"], text=ev["text"], source=ev["source"]) for ev in res["evidences"]
            ]
        else:
            contexts, rag_ms = _query_rag_service(
                self.rag_url, row["claim_text"], mode=self.mode, top_k=self.top_k, timeout=self.timeout
            )
        fields = _call_vllm_classify(
            row,
            base_url=self.vllm_base_url,
            model_name=self.vllm_model,
            api_key=self.vllm_api_key,
            contexts=contexts,
            timeout=self.timeout,
        )
        fields["stage_ms"]["rag"] = rag_ms
        fields["latency_ms"] += rag_ms
        return self._result(row, retrieved_contexts=contexts, **fields)


class _TimedRetriever:
    """Times retrieval inside `TierBAgent`, which only reports its total latency."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.last = threading.local()  # bench_system calls one runner from many threads

    def retrieve(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        res = self.inner.retrieve(*args, **kwargs)
        self.last.ms = (time.perf_counter() - t0) * 1000.0
        return res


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
        self.tier_a_lock = threading.Lock()  # the VnCoreNLP segmenter is one shared JVM object
        self.guardrail_url = guardrail_url
        self.timeout = timeout
        self.tier_b_agent: Any = None
        self.fallback_runner: BaseSystemRunner | None = None
        if not guardrail_url:
            if in_process or local_retriever is not None:
                from ai.rag.hybrid_retriever import HybridLegalRetriever
                from ai.stage5.tier_b_agent import TierBAgent

                self.retriever = _TimedRetriever(local_retriever or HybridLegalRetriever())
                self.tier_b_agent = TierBAgent(
                    retriever=self.retriever,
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

    def _predict(self, row: dict[str, Any]) -> EvalPrediction:
        t0 = time.perf_counter()  # includes the wait for the lock, as a real request would
        with self.tier_a_lock:
            tier_a_res = self.tier_a.predict_batch([row])[0]
        tier_a_ms = (time.perf_counter() - t0) * 1000.0
        p_flag = float(tier_a_res["p_flag"])

        if tier_a_res["decision"] == "COMPLIANT":
            return self._result(
                row,
                pred_label="COMPLIANT",
                pred_binary=0,
                reason=f"Tier-A CPU ONNX cleared (p_flag={p_flag:.4f} < tau={tier_a_res['threshold_tau']})",
                latency_ms=round(tier_a_ms, 2),
                stage_ms={"tier_a": tier_a_ms},
                escalated_to_tier_b=False,
                tier_a_p_flag=p_flag,
            )

        try:
            if self.fallback_runner is not None:
                pred = self.fallback_runner._predict(row)
                pred.system_name = self.name
            else:
                pred = self._tier_b(row)
        except Exception as exc:
            return self._error(row, exc, tier_a_p_flag=p_flag)
        pred.latency_ms = round(tier_a_ms + pred.latency_ms, 2)
        pred.stage_ms["tier_a"] = tier_a_ms
        pred.tier_a_p_flag = p_flag
        return pred

    def _tier_b(self, row: dict[str, Any]) -> EvalPrediction:
        t0 = time.perf_counter()
        if self.tier_b_agent is not None:
            from ai.stage6.guardrail import verify_and_guardrail

            raw = self.tier_b_agent.evaluate_claim(row)
            t1 = time.perf_counter()
            res = verify_and_guardrail(raw)
            t2 = time.perf_counter()
            rag_ms = self.retriever.last.ms
            stage_ms = {"rag": rag_ms, "llm": (t1 - t0) * 1000.0 - rag_ms, "guardrail": (t2 - t1) * 1000.0}
        else:
            res = _post_json(self.guardrail_url, row, timeout=self.timeout)
            stage_ms = {"tier_b_http": (time.perf_counter() - t0) * 1000.0}
        label = normalize_6class_label(res.get("pred_label") or res.get("decision_label"), strict=True)
        raw_citations = _citations(res.get("citations"))
        verified = res.get("verified_citations")
        return self._result(
            row,
            pred_label=label,
            pred_binary=int(label != "COMPLIANT"),
            reason=str(res.get("reason") or ""),
            citations=raw_citations if verified is None else _citations(verified),
            raw_citations=raw_citations,
            original_pred_label=res.get("original_pred_label"),
            retrieved_contexts=[
                RetrievedContext(
                    doc_id=str(c.get("doc_id") or ""), text=str(c.get("text") or ""), source=str(c.get("source") or "dual_rag")
                )
                for c in (res.get("retrieved_contexts") or [])
                if isinstance(c, dict)
            ],
            latency_ms=sum(stage_ms.values()),
            stage_ms=stage_ms,
            total_tokens=int(res.get("total_tokens") or 0),
        )
