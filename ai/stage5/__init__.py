"""Stage 5 Tier-A PhoBERT classifier, threshold calibration, ONNX export, and CPU inference (T19)."""

from __future__ import annotations

from typing import Any

__all__ = ["TierAClassifier", "calibrate_threshold_for_recall"]


def __getattr__(name: str) -> Any:
    if name == "TierAClassifier":
        from ai.stage5.inference import TierAClassifier

        return TierAClassifier
    if name == "calibrate_threshold_for_recall":
        from ai.stage5.calibration import calibrate_threshold_for_recall

        return calibrate_threshold_for_recall
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
