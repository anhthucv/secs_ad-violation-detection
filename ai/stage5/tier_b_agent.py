"""Stage 5 Tier-B Agent (T20): Dual-RAG evidence retrieval -> Decision Tree -> P-D-U Debate via vLLM or Gemini API."""

from __future__ import annotations

import json
import os
import time
from typing import Any
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener, urlopen

from ai.rag.hybrid_retriever import HybridLegalRetriever
from ai.rag.service import infer_product_scope
from ai.stage3.claim_decomposer import _parse_json_content
from eval.schema import LABELS_6, normalize_6class_label

PDU_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "decision_tree_branch",
        "prosecutor_argument",
        "defender_argument",
        "pred_label",
        "reason",
        "citations",
    ],
    "properties": {
        "decision_tree_branch": {
            "type": "string",
            "enum": ["YES_CLEAR_VIOLATION", "NO_COMPLIANT", "NEI_DEBATE_REQUIRED"],
        },
        "prosecutor_argument": {"type": "string"},
        "defender_argument": {"type": "string"},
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

GEMINI_PDU_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "required": [
        "decision_tree_branch",
        "prosecutor_argument",
        "defender_argument",
        "pred_label",
        "reason",
        "citations",
    ],
    "properties": {
        "decision_tree_branch": {
            "type": "STRING",
            "enum": ["YES_CLEAR_VIOLATION", "NO_COMPLIANT", "NEI_DEBATE_REQUIRED"],
        },
        "prosecutor_argument": {"type": "STRING"},
        "defender_argument": {"type": "STRING"},
        "pred_label": {"type": "STRING", "enum": list(LABELS_6)},
        "reason": {"type": "STRING"},
        "citations": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "required": ["doc_id", "quote"],
                "properties": {
                    "doc_id": {"type": "STRING"},
                    "quote": {"type": "STRING"},
                },
            },
        },
    },
}

_PDU_SYSTEM_PROMPT = (
    "Bạn là hội đồng trọng tài Tầng B kiểm định quảng cáo y tế Việt Nam theo cây quyết định Yes/No/NEI "
    "và mô hình tranh luận P-D-U (Prosecutor - Defender - Umpire).\n"
    "Quy trình:\n"
    "1) Prosecutor (Bên buộc tội): tìm dấu hiệu gán công dụng chữa bệnh/thuốc (PROHIBITED_MEDICAL_CLAIM), "
    "mượn danh bác sĩ/cơ quan y tế (MISLEADING_AUTHORITY_ENDORSEMENT), phóng đại tuyệt đối (EXAGGERATED_ABSOLUTE_CLAIM), "
    "hoặc sai lệch hồ sơ/ĐKSP (METADATA_MISMATCH_OR_UNVERIFIED_REG).\n"
    "2) Defender (Bên bào chữa): kiểm tra xem câu chỉ dừng ở mức 'hỗ trợ' hợp lệ, khuyến cáo 'không phải là thuốc', "
    "thông số kỹ thuật trung thực hay trích dẫn khoa học hợp pháp (COMPLIANT) hoặc thiếu chứng cứ cần ảnh/hồ sơ gốc (NEI).\n"
    "3) Umpire (Trọng tài): chốt đúng 1 nhãn cuối cùng trong 6 nhãn chuẩn theo thứ tự ưu tiên: "
    "PROHIBITED_MEDICAL_CLAIM > MISLEADING_AUTHORITY_ENDORSEMENT > METADATA_MISMATCH_OR_UNVERIFIED_REG > "
    "EXAGGERATED_ABSOLUTE_CLAIM > COMPLIANT / NEI.\n"
    "BẮT BUỘC: Mọi trích dẫn trong `citations` phải có `doc_id` đúng hệt trong `[TÀI LIỆU LUẬT]` và `quote` phải chép NGUYÊN VĂN từng chữ từ đoạn tài liệu đó."
)


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_NO_PROXY_OPENER = build_opener(ProxyHandler({}))
_STDLIB_URLOPEN = urlopen


def _normalize_rag_url(rag_url: str | None) -> str | None:
    cleaned = (rag_url or "").strip()
    if not cleaned:
        return None
    parsed = urlsplit(cleaned)
    if parsed.path in ("", "/"):
        return f"{cleaned.rstrip('/')}/query"
    return cleaned


def _open_internal_or_default(req: Request, timeout: float) -> Any:
    if urlopen is _STDLIB_URLOPEN and (urlsplit(req.full_url).hostname or "").lower() in _LOOPBACK_HOSTS:
        return _NO_PROXY_OPENER.open(req, timeout=timeout)
    return urlopen(req, timeout=timeout)  # noqa: S310


class TierBAgent:
    """Executes Stage 4 Dual-RAG retrieval + Stage 5 Tier-B P-D-U reasoning using vLLM or Gemini API."""

    def __init__(
        self,
        *,
        retriever: HybridLegalRetriever | None = None,
        rag_url: str | None = None,
        llm_backend: str = "vllm",
        vllm_base_url: str = "http://127.0.0.1:8000/v1",
        vllm_model: str = "Qwen/Qwen2.5-7B-Instruct-AWQ",
        vllm_api_key: str = "EMPTY",
        gemini_model: str = "gemini-2.5-flash",
        gemini_api_key: str | None = None,
        top_k: int = 5,
        timeout: float = 60.0,
    ) -> None:
        backend = (llm_backend or "vllm").strip().lower()
        if backend not in ("vllm", "gemini"):
            raise ValueError(f"Unsupported llm_backend {llm_backend!r}; expected 'vllm' or 'gemini'")
        self.llm_backend = backend
        self.rag_url = _normalize_rag_url(rag_url)
        self.retriever = retriever if (retriever is not None or self.rag_url) else HybridLegalRetriever()
        self.vllm_base_url = vllm_base_url
        self.vllm_model = vllm_model
        self.vllm_api_key = vllm_api_key
        self.gemini_model = gemini_model
        self.gemini_api_key = (
            gemini_api_key if gemini_api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        )
        self.top_k = top_k
        self.timeout = timeout

    @property
    def active_model_name(self) -> str:
        return self.gemini_model if self.llm_backend == "gemini" else self.vllm_model

    def _retrieve_rag(self, claim_text: str, scope: str | None) -> dict[str, Any]:
        if self.rag_url:
            payload = {
                "claim": claim_text,
                "mode": "dual_rag",
                "product_scope": scope,
                "top_k": self.top_k,
            }
            req = Request(
                self.rag_url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with _open_internal_or_default(req, timeout=self.timeout) as resp:  # noqa: S310
                return json.loads(resp.read().decode("utf-8"))
        assert self.retriever is not None
        return self.retriever.retrieve(claim_text, mode="dual_rag", product_scope=scope, top_k=self.top_k)

    def _call_vllm(self, user_prompt: str) -> tuple[dict[str, Any], int]:
        payload = {
            "model": self.vllm_model,
            "temperature": 0.0,
            "max_tokens": 768,
            "messages": [
                {"role": "system", "content": _PDU_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "pdu_verdict", "strict": True, "schema": PDU_JSON_SCHEMA},
            },
        }
        req = Request(
            f"{self.vllm_base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.vllm_api_key}"},
            method="POST",
        )
        with _open_internal_or_default(req, timeout=self.timeout) as resp:  # noqa: S310
            body = json.loads(resp.read().decode("utf-8"))
        parsed = _parse_json_content(body["choices"][0]["message"]["content"])
        usage = body.get("usage") or {}
        tokens = int(
            usage.get("total_tokens")
            or (int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0))
        )
        return parsed, tokens

    def _call_gemini(self, user_prompt: str) -> tuple[dict[str, Any], int]:
        if not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when llm_backend='gemini'")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.gemini_model}:generateContent?key={self.gemini_api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": _PDU_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 1024,
                "responseMimeType": "application/json",
                "responseSchema": GEMINI_PDU_RESPONSE_SCHEMA,
            },
        }
        req = Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
            body = json.loads(resp.read().decode("utf-8"))
        parts = body["candidates"][0]["content"]["parts"]
        raw_text = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
        parsed = _parse_json_content(raw_text)
        usage = body.get("usageMetadata") or {}
        tokens = int(
            usage.get("totalTokenCount")
            or (int(usage.get("promptTokenCount") or 0) + int(usage.get("candidatesTokenCount") or 0))
        )
        return parsed, tokens

    def evaluate_claim(self, row: dict[str, Any]) -> dict[str, Any]:
        """Retrieve Dual-RAG evidence and produce P-D-U judgment for a single claim."""
        t0 = time.perf_counter()
        claim_text = str(row.get("claim_text") or "").strip()
        scope = infer_product_scope(row)
        rag_res = self._retrieve_rag(claim_text, scope)

        evidences = rag_res.get("evidences") or []
        triples = rag_res.get("triples") or []

        law_block = "\n".join(f"[{ev['doc_id']}] ({ev.get('citation')}): {ev['text']}" for ev in evidences)
        kg_block = (
            "\n".join(
                f"- {tr['triple_id']} ({tr['relation']}): {tr['rule_summary']} [chunks: {', '.join(tr['cited_chunk_ids'])}]"
                for tr in triples
            )
            if triples
            else "(Không có bộ ba KG khớp trực tiếp)"
        )
        user_prompt = (
            f"Nền tảng: {row.get('platform') or 'unknown'} | Nhóm ngành: {row.get('product_category') or row.get('domain') or 'khac'}\n"
            f"Nguồn claim: {row.get('claim_source') or 'post_text'}\n"
            f"Claim cần kiểm định: {claim_text}\n\n"
            f"[TRI THỨC ĐỒ THỊ KG]\n{kg_block}\n\n"
            f"[TÀI LIỆU LUẬT]\n{law_block}"
        )

        if self.llm_backend == "gemini":
            parsed, tokens = self._call_gemini(user_prompt)
        else:
            parsed, tokens = self._call_vllm(user_prompt)

        pred_label = normalize_6class_label(parsed.get("pred_label"))
        citations = [
            {"doc_id": str(c.get("doc_id") or ""), "quote": str(c.get("quote") or "")}
            for c in (parsed.get("citations") or [])
            if isinstance(c, dict) and c.get("doc_id")
        ]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "post_id": str(row.get("post_id") or ""),
            "claim_id": str(row.get("claim_id") or "C1"),
            "claim_source": str(row.get("claim_source") or "post_text"),
            "claim_text": claim_text,
            "llm_backend": self.llm_backend,
            "llm_model": self.active_model_name,
            "decision_tree_branch": parsed.get("decision_tree_branch"),
            "prosecutor_argument": parsed.get("prosecutor_argument") or "",
            "defender_argument": parsed.get("defender_argument") or "",
            "pred_label": pred_label,
            "reason": str(parsed.get("reason") or "").strip(),
            "citations": citations,
            "retrieved_contexts": [
                {"doc_id": ev["doc_id"], "text": ev["text"], "source": ev.get("source", "dual_rag")}
                for ev in evidences
            ],
            "kg_triples": triples,
            "total_tokens": tokens,
            "latency_ms": latency_ms,
        }
