"""Dataset loading, leak-free split validation, input formatting, and VnCoreNLP segmentation for T19."""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

COMPLIANT_LABELS = frozenset({"COMPLIANT", "NOT_FLAGGED", "0"})
FLAGGED_LABELS = frozenset({
    "PROHIBITED_MEDICAL_CLAIM",
    "EXAGGERATED_ABSOLUTE_CLAIM",
    "MISLEADING_AUTHORITY_ENDORSEMENT",
    "METADATA_MISMATCH_OR_UNVERIFIED_REG",
    "NEI",
    "FLAGGED_OR_NEI",
    "FLAGGED",
    "INDETERMINATE",
    "1",
})


def is_excluded(row: dict[str, Any]) -> bool:
    """Rows the guideline drops: non-ad or out-of-scope posts, and lines that are not claims."""
    scope = str(row.get("post_scope") or "").strip().upper()
    label = str(row.get("label") or "").strip().upper()
    return scope in ("NOT_AD", "OUT_OF_SCOPE") or label == "INVALID_CLAIM"


def resolve_binary_label(row: dict[str, Any]) -> tuple[int, str]:
    """Map raw claim labels (`binary_label_id`, `label`, or Silver `status`) to `(0/1, name)`."""
    if row.get("binary_label_id") not in (None, ""):
        val = int(row["binary_label_id"])
        if val not in (0, 1):
            raise ValueError(f"Invalid binary_label_id: {val!r}")
        return val, ("COMPLIANT" if val == 0 else "FLAGGED_OR_NEI")

    for field in ("binary_label", "label", "gold_label", "silver_label", "status"):
        raw = row.get(field)
        if not isinstance(raw, str) or not raw.strip():
            continue
        token = raw.strip().upper()
        if token in COMPLIANT_LABELS:
            return 0, "COMPLIANT"
        if token in FLAGGED_LABELS:
            return 1, "FLAGGED_OR_NEI"
        raise ValueError(f"Unrecognized label value in {field!r}: {raw!r}")

    raise ValueError(f"Could not resolve binary label for row post_id={row.get('post_id')!r}")


def format_claim_input(row: dict[str, Any], *, include_context: bool = True) -> str:
    """Format a claim row consistently across training, evaluation, and CPU ONNX inference."""
    claim_text = re.sub(r"\s+", " ", str(row.get("claim_text") or "")).strip()
    if not include_context:
        return claim_text
    platform = str(row.get("platform") or "").strip()
    category = str(row.get("product_category") or row.get("domain") or "").strip()
    prefix_parts = [p for p in (platform, category) if p]
    if prefix_parts:
        return f"[{' | '.join(prefix_parts)}] {claim_text}"
    return claim_text


def load_claim_split(path: Path, *, include_context: bool = True) -> list[dict[str, Any]]:
    """Load a `.jsonl` or `.csv` claim dataset and normalize `label_id` (`0/1`) and `input_text`."""
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")

    raw_rows: list[dict[str, Any]]
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as fcsv:
            reader = csv.DictReader(fcsv)
            if reader.fieldnames:
                reader.fieldnames = [f.strip() for f in reader.fieldnames]
            raw_rows = list(reader)
    else:
        raw_rows = []
        with path.open("r", encoding="utf-8-sig") as fjl:
            for line in fjl:
                stripped = line.strip()
                if stripped:
                    raw_rows.append(json.loads(stripped))

    normalized: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        claim_text = str(row.get("claim_text") or "").strip()
        if not claim_text or is_excluded(row):
            continue
        label_id, binary_name = resolve_binary_label(row)
        item = dict(row)
        item["row_idx"] = idx
        item["post_id"] = str(row.get("post_id") or f"unknown:{idx}")
        item["claim_id"] = str(row.get("claim_id") or f"C{idx + 1}")
        item["label_id"] = label_id
        item["binary_label"] = binary_name
        item["input_text"] = format_claim_input(row, include_context=include_context)
        normalized.append(item)
    return normalized


def assert_no_post_overlap(
    train_rows: Iterable[dict[str, Any]],
    dev_rows: Iterable[dict[str, Any]],
    test_rows: Iterable[dict[str, Any]] = (),
) -> None:
    """Fail loudly if any `post_id` appears in more than one split."""
    tr = {r["post_id"] for r in train_rows if r.get("post_id")}
    dv = {r["post_id"] for r in dev_rows if r.get("post_id")}
    te = {r["post_id"] for r in test_rows if r.get("post_id")}
    if tr & dv:
        raise ValueError(f"Data leakage between train and dev post_ids: {sorted(tr & dv)[:5]}")
    if tr & te:
        raise ValueError(f"Data leakage between train and test post_ids: {sorted(tr & te)[:5]}")
    if dv & te:
        raise ValueError(f"Data leakage between dev and test post_ids: {sorted(dv & te)[:5]}")


def load_tokenizer(model_name_or_path: str | Path, *, local_files_only: bool = False) -> Any:
    """Load HF tokenizer: slow for PhoBERT (no fast tokenizer), fast-with-fallback for other models."""
    from transformers import AutoTokenizer

    target = str(model_name_or_path)
    is_phobert = "phobert" in target.lower()
    cfg_file = Path(target) / "config.json"
    if not is_phobert and cfg_file.is_file():
        try:
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            is_phobert = str(cfg.get("model_type") or "").lower() == "phobert"
        except (OSError, json.JSONDecodeError):
            pass
    if is_phobert:
        return AutoTokenizer.from_pretrained(target, use_fast=False, local_files_only=local_files_only)
    try:
        return AutoTokenizer.from_pretrained(target, use_fast=True, local_files_only=local_files_only)
    except Exception:
        return AutoTokenizer.from_pretrained(target, use_fast=False, local_files_only=local_files_only)


class TextSegmenter:
    """Word segmentation wrapper for PhoBERT (`vncorenlp`) or identity pass-through."""

    def __init__(self, mode: str = "vncorenlp", segmenter_dir: str | Path | None = None) -> None:
        self.mode = mode.strip().lower()
        self.segmenter_dir = Path(segmenter_dir).resolve() if segmenter_dir else None
        self._vncorenlp: Any = None

        if self.mode == "identity":
            return
        if self.mode != "vncorenlp":
            raise ValueError(f"Unsupported segmentation mode: {mode!r}")

        if self.segmenter_dir is None:
            raise ValueError("segmenter_dir is required when segmentation='vncorenlp'")

        import py_vncorenlp  # type: ignore[import-not-found]

        self.segmenter_dir.mkdir(parents=True, exist_ok=True)
        model_files = list(self.segmenter_dir.rglob("wordsegmenter.rdr"))
        prev_cwd = os.getcwd()
        try:
            if not model_files:
                py_vncorenlp.download_model(save_dir=str(self.segmenter_dir))
            if not os.environ.get("JAVA_HOME"):
                conda_prefix = os.environ.get("CONDA_PREFIX")
                if conda_prefix and Path(conda_prefix, "bin", "javac").exists():
                    os.environ["JAVA_HOME"] = conda_prefix
            self._vncorenlp = py_vncorenlp.VnCoreNLP(
                annotators=["wseg"],
                save_dir=str(self.segmenter_dir),
                max_heap_size="-Xmx512m",
            )
        finally:
            # py_vncorenlp.VnCoreNLP internally calls os.chdir(save_dir); restore caller cwd.
            os.chdir(prev_cwd)

    def segment(self, text: str) -> str:
        clean = re.sub(r"\s+", " ", text).strip()
        if not clean or self.mode == "identity":
            return clean
        return " ".join(self._vncorenlp.word_segment(clean))
