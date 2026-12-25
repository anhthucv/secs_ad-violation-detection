"""T26 Evaluation Harness (`Single LLM vs Single RAG vs Dual-RAG vs Cascade`)."""

from __future__ import annotations

__all__ = ["LABELS_6"]

LABELS_6 = (
    "COMPLIANT",
    "PROHIBITED_MEDICAL_CLAIM",
    "EXAGGERATED_ABSOLUTE_CLAIM",
    "MISLEADING_AUTHORITY_ENDORSEMENT",
    "METADATA_MISMATCH_OR_UNVERIFIED_REG",
    "NEI",
)
