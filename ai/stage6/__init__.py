"""Stage 6 Guardrail & Prediction Event v0.1.0 builder (T21)."""

from __future__ import annotations

__all__ = ["build_prediction_event_v010", "verify_and_guardrail"]


def __getattr__(name: str):
    if name in __all__:
        from ai.stage6 import guardrail

        return getattr(guardrail, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
