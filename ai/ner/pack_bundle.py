"""Package model.onnx, tokenizer.json, segmenter/, and SHA-256 manifest.json for Spark NER (T06).

Runs `streaming.ner.verified_bundle()` at the end so any missing file, symlink, label
mismatch, or digest error fails immediately before deploying to Spark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.ner.constants import (  # noqa: E402
    DEFAULT_BUNDLE_VERSION,
    DEFAULT_LOGITS_NAME,
    DEFAULT_MAX_TOKENS,
    LABELS,
    PHOBERT_PAD_ID,
)
from streaming.ner import verified_bundle  # noqa: E402


def _sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _copy_segmenter(src_dir: Path, dst_dir: Path, *, keep_all: bool = False) -> list[Path]:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Segmenter directory not found: {src_dir}")
    if src_dir.is_symlink():
        raise ValueError(f"Source segmenter root must not be a symlink: {src_dir}")
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    copied: list[Path] = []
    for item in sorted(src_dir.rglob("*"), key=lambda p: p.as_posix()):
        if item.is_symlink():
            raise ValueError(f"VNCoreNLP assets must not use symlinks: {item}")
        if not item.is_file():
            continue
        rel = item.relative_to(src_dir).as_posix()
        if not keep_all:
            is_jar = len(Path(rel).parts) == 1 and rel.startswith("VnCoreNLP-") and rel.endswith(".jar")
            is_wseg = rel.startswith("models/wordsegmenter/")
            if not (is_jar or is_wseg):
                continue
        target = dst_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target, follow_symlinks=False)
        copied.append(target)

    if not copied:
        raise ValueError(f"No VnCoreNLP wseg assets found under {src_dir}")
    return copied


def pack_bundle(
    *,
    model_onnx: Path,
    tokenizer_json: Path,
    out_dir: Path,
    version: str = DEFAULT_BUNDLE_VERSION,
    source: str = "vinai/phobert-base-v2 (fine-tuned on SE363 FB+Tiki silver NER)",
    license_name: str = "MIT",
    segmentation: str = "vncorenlp",
    segmenter_dir: Path | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    pad_id: int = PHOBERT_PAD_ID,
    logits: str = DEFAULT_LOGITS_NAME,
    keep_all_segmenter: bool = False,
) -> dict[str, Any]:
    """Assemble a verified NER bundle directory and validate it with `verified_bundle`."""
    if not model_onnx.is_file():
        raise FileNotFoundError(f"Missing model.onnx: {model_onnx}")
    if not tokenizer_json.is_file():
        raise FileNotFoundError(f"Missing tokenizer.json: {tokenizer_json}")
    if segmentation not in ("vncorenlp", "identity"):
        raise ValueError(f"Unsupported segmentation mode: {segmentation}")
    if segmentation == "vncorenlp" and segmenter_dir is None:
        raise ValueError("--segmenter-dir is required when --segmentation=vncorenlp")

    out_dir.mkdir(parents=True, exist_ok=True)
    dst_model = out_dir / "model.onnx"
    dst_tok = out_dir / "tokenizer.json"

    if model_onnx.resolve() != dst_model.resolve():
        shutil.copy2(model_onnx, dst_model)
    if tokenizer_json.resolve() != dst_tok.resolve():
        shutil.copy2(tokenizer_json, dst_tok)

    sha_map: dict[str, str] = {
        "model.onnx": _sha256_file(dst_model),
        "tokenizer.json": _sha256_file(dst_tok),
    }

    if segmentation == "vncorenlp" and segmenter_dir is not None:
        dst_seg = out_dir / "segmenter"
        if segmenter_dir.resolve() == dst_seg.resolve():
            paths = sorted(p for p in dst_seg.rglob("*") if p.is_file())
            if dst_seg.is_symlink() or any(p.is_symlink() for p in dst_seg.rglob("*")):
                raise ValueError("VNCoreNLP assets must not use symlinks")
        else:
            paths = _copy_segmenter(segmenter_dir, dst_seg, keep_all=keep_all_segmenter)
        for p in sorted(paths, key=lambda x: x.relative_to(out_dir).as_posix()):
            rel = p.relative_to(out_dir).as_posix()
            sha_map[rel] = _sha256_file(p)

    manifest = {
        "version": version,
        "source": source,
        "license": license_name,
        "logits": logits,
        "segmentation": segmentation,
        "max_tokens": max_tokens,
        "pad_id": pad_id,
        "labels": list(LABELS),
        "sha256": sha_map,
    }
    manifest_path = out_dir / "manifest.json"
    tmp = manifest_path.with_name("manifest.json.tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(manifest_path)

    verified = verified_bundle(out_dir)
    return {
        "bundle_dir": str(verified.root),
        "version": verified.version,
        "digest": verified.digest,
        "segmentation": verified.segmentation,
        "file_count": len(sha_map),
        "labels": list(verified.labels),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pack & verify PhoBERT-NER ONNX bundle (T06).")
    ap.add_argument("--model-onnx", required=True, type=Path)
    ap.add_argument("--tokenizer-json", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--version", default=DEFAULT_BUNDLE_VERSION)
    ap.add_argument("--source", default="vinai/phobert-base-v2 (fine-tuned on SE363 FB+Tiki silver NER)")
    ap.add_argument("--license", dest="license_name", default="MIT")
    ap.add_argument("--segmentation", choices=["vncorenlp", "identity"], default="vncorenlp")
    ap.add_argument("--segmenter-dir", type=Path, default=None)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--pad-id", type=int, default=PHOBERT_PAD_ID)
    ap.add_argument("--logits", default=DEFAULT_LOGITS_NAME)
    ap.add_argument("--keep-all-segmenter", action="store_true")
    args = ap.parse_args(argv)

    summary = pack_bundle(
        model_onnx=args.model_onnx,
        tokenizer_json=args.tokenizer_json,
        out_dir=args.out_dir,
        version=args.version,
        source=args.source,
        license_name=args.license_name,
        segmentation=args.segmentation,
        segmenter_dir=args.segmenter_dir,
        max_tokens=args.max_tokens,
        pad_id=args.pad_id,
        logits=args.logits,
        keep_all_segmenter=args.keep_all_segmenter,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
