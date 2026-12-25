"""Convert PhoBERT fairseq vocab.txt + bpe.codes into Rust tokenizers JSON (`tokenizer.json`).

`vinai/phobert-base-v2` only ships slow Python fairseq files (`vocab.txt` + `bpe.codes`),
whereas `streaming/ner.py:OnnxEngine` loads `tokenizers.Tokenizer.from_file("tokenizer.json")`
and relies on `encoded.offsets` to map entities back to `normalized_text`.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any

LOG = logging.getLogger(__name__)

SPECIAL_TOKENS: tuple[tuple[str, int], ...] = (
    ("<s>", 0),
    ("<pad>", 1),
    ("</s>", 2),
    ("<unk>", 3),
)


def _read_fairseq_vocab(vocab_path: Path) -> tuple[dict[str, int], int]:
    vocab: dict[str, int] = dict(SPECIAL_TOKENS)
    next_id = len(SPECIAL_TOKENS)

    with vocab_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            raw = line.rstrip("\r\n")
            if not raw:
                continue
            token = raw.rsplit(" ", 1)[0]
            if not token or token in {"<s>", "<pad>", "</s>", "<unk>"}:
                continue
            # Fairseq marks non-final BPE segments with trailing `@@`; Rust BPE marks
            # end-of-word segments with `</w>`. Literal `@@` token is kept as-is.
            key = token[:-2] if (len(token) > 2 and token.endswith("@@")) else f"{token}</w>"
            if key in vocab:
                LOG.warning("Duplicate normalized BPE vocab key %r at id %d (keeping %d)", key, next_id, vocab[key])
            else:
                vocab[key] = next_id
            next_id += 1

    mask_id = vocab.get("<mask>")
    if mask_id is None:
        mask_id = next_id
        vocab["<mask>"] = mask_id
    return vocab, mask_id


def _read_bpe_merges(merges_path: Path, vocab: dict[str, int] | None = None) -> list[str]:
    merges: list[str] = []
    with merges_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            stripped = line.strip()
            if not stripped or stripped.startswith("#version"):
                continue
            parts = stripped.split()
            if len(parts) < 2:
                continue
            left, right = parts[0], parts[1]
            if vocab is not None and (left not in vocab or right not in vocab or (left + right) not in vocab):
                continue
            merges.append(f"{left} {right}")
    return merges


def build_phobert_tokenizer_dict(vocab_path: Path, merges_path: Path) -> dict[str, Any]:
    """Build a `tokenizers` 1.0 JSON structure matching `vinai/phobert-base-v2`."""
    vocab, mask_id = _read_fairseq_vocab(vocab_path)
    merges = _read_bpe_merges(merges_path, vocab)

    added_tokens = [
        {"id": 0, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 1, "content": "<pad>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 2, "content": "</s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 3, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": mask_id, "content": "<mask>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
    ]

    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "special_tokens": {
                "<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]},
                "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]},
            },
        },
        "decoder": {"type": "BPEDecoder", "suffix": "</w>"},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": "</w>",
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": merges,
        },
    }


def resolve_phobert_vocab_files(model_name_or_dir: str | Path, cache_dir: Path | None = None) -> tuple[Path, Path]:
    """Locate `vocab.txt` and `bpe.codes` locally or download via `transformers`."""
    candidate = Path(model_name_or_dir)
    if candidate.is_dir() and (candidate / "vocab.txt").is_file() and (candidate / "bpe.codes").is_file():
        return candidate / "vocab.txt", candidate / "bpe.codes"

    from transformers import AutoTokenizer  # noqa: PLC0415

    target_dir = cache_dir or Path(tempfile.mkdtemp(prefix="phobert-tok-"))
    target_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(model_name_or_dir))
    tok.save_pretrained(str(target_dir))
    vocab_file = target_dir / "vocab.txt"
    merges_file = target_dir / "bpe.codes"
    if not vocab_file.is_file() or not merges_file.is_file():
        raise FileNotFoundError(f"Expected vocab.txt and bpe.codes under {target_dir}")
    return vocab_file, merges_file


def _try_official_tokenizer_json(model_name_or_dir: str | Path) -> Path | None:
    candidate = Path(model_name_or_dir)
    if candidate.is_dir():
        local_tok = candidate / "tokenizer.json"
        return local_tok if local_tok.is_file() else None
    try:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        downloaded = Path(hf_hub_download(str(model_name_or_dir), "tokenizer.json"))
        return downloaded if downloaded.is_file() else None
    except Exception:  # noqa: BLE001
        return None


def convert_phobert_tokenizer(
    model_name_or_dir: str | Path,
    out_path: Path,
    *,
    vocab_file: Path | None = None,
    merges_file: Path | None = None,
) -> Path:
    """Write `tokenizer.json`, preferring an official file or converting vocab.txt + bpe.codes."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f"{out_path.name}.tmp")

    if vocab_file is None and merges_file is None:
        official = _try_official_tokenizer_json(model_name_or_dir)
        if official is not None:
            shutil.copy2(official, tmp)
            tmp.replace(out_path)
            return out_path
        vocab_file, merges_file = resolve_phobert_vocab_files(model_name_or_dir)

    payload = build_phobert_tokenizer_dict(vocab_file, merges_file)
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out_path)
    return out_path


def verify_tokenizer_parity(
    tokenizer_json: Path,
    hf_model_name_or_dir: str | Path,
    sample_texts: list[str],
) -> dict[str, Any]:
    """Compare Rust `Tokenizer.from_file` IDs and offsets against HuggingFace `AutoTokenizer`."""
    from tokenizers import Tokenizer  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    fast_tok = Tokenizer.from_file(str(tokenizer_json))
    fast_tok.no_padding()
    fast_tok.no_truncation()
    hf_tok = AutoTokenizer.from_pretrained(str(hf_model_name_or_dir))

    mismatches: list[dict[str, Any]] = []
    for text in sample_texts:
        hf_ids = hf_tok.encode(text, add_special_tokens=True)
        enc = fast_tok.encode(text)
        if list(enc.ids) != list(hf_ids):
            mismatches.append({"text": text, "hf_ids": hf_ids, "fast_ids": list(enc.ids)})
        if len(enc.offsets) != len(enc.ids):
            raise ValueError(f"Offset length mismatch: {len(enc.offsets)} vs {len(enc.ids)}")
        non_empty_offsets = 0
        for start, end in enc.offsets:
            if not 0 <= start <= end <= len(text):
                raise ValueError(f"Invalid offset {(start, end)} for segmented text {text!r}")
            if end > start:
                non_empty_offsets += 1
        if text.strip() and non_empty_offsets == 0:
            raise ValueError(f"Expected non-empty offsets for {text!r}")

    if mismatches:
        raise ValueError(f"PhoBERT tokenizer.json mismatch on {len(mismatches)}/{len(sample_texts)} samples: {mismatches[0]}")
    return {"checked": len(sample_texts), "mismatches": 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert PhoBERT vocab.txt + bpe.codes into tokenizer.json.")
    ap.add_argument("--model", default="vinai/phobert-base-v2", help="HF model name or directory with vocab.txt + bpe.codes")
    ap.add_argument("--out", required=True, type=Path, help="Output tokenizer.json path")
    ap.add_argument("--verify", action="store_true", help="Verify ID parity against HuggingFace AutoTokenizer")
    args = ap.parse_args(argv)

    out = convert_phobert_tokenizer(args.model, args.out)
    print(f"Wrote {out}")
    if args.verify:
        samples = [
            "Viên_uống Collagen Thủy_Phân hộp 60 viên hỗ_trợ làm đẹp da .",
            "Bổ_sung Vitamin_C 1000mg và Kẽm giúp tăng sức đề_kháng .",
            "Máy đo huyết_áp bắp tay Kachi MK167 chính hãng 100% .",
        ]
        res = verify_tokenizer_parity(out, args.model, samples)
        print(f"Parity OK: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
