"""Shared label schema and model constants compatible with streaming/ner.py."""

LABELS: tuple[str, ...] = (
    "O",
    "B-PRODUCT",
    "I-PRODUCT",
    "B-ACTIVE_INGREDIENT",
    "I-ACTIVE_INGREDIENT",
)

LABEL2ID: dict[str, int] = {label: index for index, label in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {index: label for index, label in enumerate(LABELS)}

DEFAULT_MODEL_NAME = "vinai/phobert-base-v2"
DEFAULT_MAX_TOKENS = 256
PHOBERT_PAD_ID = 1
DEFAULT_LOGITS_NAME = "logits"
DEFAULT_BUNDLE_VERSION = "phobert-ner-v0.1.0"
