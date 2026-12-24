"""Normalized schemas and Gold dataset loader for T26 evaluation."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LABELS_6 = (
    "COMPLIANT",
    "PROHIBITED_MEDICAL_CLAIM",
    "EXAGGERATED_ABSOLUTE_CLAIM",
    "MISLEADING_AUTHORITY_ENDORSEMENT",
    "METADATA_MISMATCH_OR_UNVERIFIED_REG",
    "NEI",
)
VALID_LABELS_SET = frozenset(LABELS_6)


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
    pred_binary: int
    reason: str = ""
    citations: list[Citation] = field(default_factory=list)
    retrieved_contexts: list[RetrievedContext] = field(default_factory=list)
    latency_ms: float = 0.0
    total_tokens: int = 0
    escalated_to_tier_b: bool = True
    tier_a_p_flag: float | None = None
    error: str | None = None


def normalize_6class_label(raw: Any) -> str:
    val = str(raw or "").strip().upper()
    if val in VALID_LABELS_SET:
        return val
    if val in ("NOT_FLAGGED", "0"):
        return "COMPLIANT"
    if val in ("INDETERMINATE",):
        return "NEI"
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
        if not claim_text:
            continue
        gold_label = normalize_6class_label(row.get("label") or row.get("gold_label"))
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
