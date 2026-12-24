"""Stage 3 multimodal enrichment modules (OCR/ASR integration & Atomic Claim Decomposition T14)."""

from __future__ import annotations

from typing import Any

__all__ = ["CLAIM_TYPES", "decompose_claims"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from ai.stage3 import claim_decomposer

        return getattr(claim_decomposer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
