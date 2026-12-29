"""Normalized schemas and Gold dataset loader for T26 evaluation."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ai.stage5.data import is_excluded

LABELS_6 = (
    "COMPLIANT",
    "PROHIBITED_MEDICAL_CLAIM",
    "EXAGGERATED_ABSOLUTE_CLAIM",
    "MISLEADING_AUTHORITY_ENDORSEMENT",
    "METADATA_MISMATCH_OR_UNVERIFIED_REG",
    "NEI",
)
VALID_LABELS_SET = frozenset(LABELS_6)
ERROR_LABEL = "ERROR"  # the system gave no answer; never counted as a verdict
FLAGGED_LABEL = "FLAGGED"  # verdict of systems that only answer yes/no (phrase filter, whole-post PhoBERT)
POST_CLAIM_ID = "POST"  # claim_id of rows holding a whole post instead of one claim


@dataclass
class Citation:
    doc_id: str
    quote: str


@dataclass
class RetrievedContext:
    doc_id: str
    text: str
    source: str = "rag"


@dataclass
class EvalPrediction:
    post_id: str
    claim_id: str
    system_name: str
    pred_label: str
    pred_binary: int | None
    reason: str = ""
    citations: list[Citation] = field(default_factory=list)
    retrieved_contexts: list[RetrievedContext] = field(default_factory=list)
    latency_ms: float = 0.0
    total_tokens: int = 0
    escalated_to_tier_b: bool = True
    tier_a_p_flag: float | None = None
    error: str | None = None
    raw_citations: list[Citation] | None = None  # before the guardrail; None when there is no guardrail
    original_pred_label: str | None = None  # label before the guardrail changed it
    stage_ms: dict[str, float] = field(default_factory=dict)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    binary_only: bool = False


def is_violation(label: str) -> bool:
    return label not in ("COMPLIANT", "NEI", ERROR_LABEL)


def normalize_6class_label(raw: Any, *, strict: bool = False) -> str:
    val = str(raw or "").strip().upper()
    if val in VALID_LABELS_SET:
        return val
    if val in ("NOT_FLAGGED", "0"):
        return "COMPLIANT"
    if val in ("INDETERMINATE",):
        return "NEI"
    if strict:
        raise ValueError(f"Unknown label: {raw!r}")
    return "NEI"


def load_gold_claims(path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Load Gold dev/test claims from `.jsonl` or `.csv` preserving 6-class and binary ground truth."""
    if not path.is_file():
        raise FileNotFoundError(f"Gold dataset not found: {path}")

    raw_rows: list[dict[str, Any]]
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as fcsv:
            raw_rows = list(csv.DictReader(fcsv))
    else:
        raw_rows = []
        with path.open("r", encoding="utf-8-sig") as fjl:
            for line in fjl:
                s = line.strip()
                if s:
                    raw_rows.append(json.loads(s))

    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        claim_text = str(row.get("claim_text") or "").strip()
        if not claim_text or is_excluded(row):
            continue
        try:
            gold_label = normalize_6class_label(row.get("label") or row.get("gold_label"), strict=True)
        except ValueError as exc:
            raise ValueError(f"{path}: post_id={row.get('post_id')}, claim_id={row.get('claim_id')}: {exc}") from None
        gold_binary = 0 if gold_label == "COMPLIANT" else 1
        rows.append({
            **row,
            "post_id": str(row.get("post_id") or f"unknown:{idx}"),
            "claim_id": str(row.get("claim_id") or f"C{idx + 1}"),
            "claim_text": claim_text,
            "gold_label": gold_label,
            "gold_binary": gold_binary,
        })
        if limit is not None and len(rows) >= limit:
            break
    return rows
