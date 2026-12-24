"""Build grouped train/dev/test Silver NER JSONL from cleaned Tiki & Facebook posts.

Applies `streaming.normalization.normalize` with the repository dictionary so training
texts match Spark Streaming S2 (`normalized_text`) 1-to-1, chunks long product posts
to stay well inside PhoBERT's 256-token budget, and splits strictly by `post_id`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.ner.lexicons import extract_silver_spans  # noqa: E402
from streaming.dictionary import file_payload, parse_snapshot  # noqa: E402
from streaming.normalization import normalize  # noqa: E402

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _assign_split(post_id: str) -> str:
    bucket = int(hashlib.sha256(post_id.encode("utf-8")).hexdigest()[:8], 16) % 10
    if bucket == 0:
        return "dev"
    if bucket == 1:
        return "test"
    return "train"


def _chunk_text_segments(text: str, *, max_words: int = 120, max_chars: int = 650) -> list[tuple[int, int]]:
    """Split `text` into `(start, end)` character slices preserving original offsets."""
    if not text or not text.strip():
        return []
    raw_segments: list[tuple[int, int]] = []
    pos = 0
    for match in _SENT_SPLIT_RE.finditer(text):
        seg = text[pos:match.start()]
        if seg.strip():
            lead = len(seg) - len(seg.lstrip())
            trail = len(seg) - len(seg.rstrip())
            raw_segments.append((pos + lead, match.start() - trail))
        pos = match.end()
    if pos < len(text) and text[pos:].strip():
        seg = text[pos:]
        lead = len(seg) - len(seg.lstrip())
        trail = len(seg) - len(seg.rstrip())
        raw_segments.append((pos + lead, len(text) - trail))

    if not raw_segments:
        return []

    chunks: list[tuple[int, int]] = []
    cur_start, cur_end = raw_segments[0]
    for seg_start, seg_end in raw_segments[1:]:
        candidate = text[cur_start:seg_end]
        if len(candidate) <= max_chars and len(candidate.split()) <= max_words:
            cur_end = seg_end
        else:
            chunks.append((cur_start, cur_end))
            cur_start, cur_end = seg_start, seg_end
    chunks.append((cur_start, cur_end))

    # Hard-split any single over-long segment on whitespace so chunks always obey limits
    bounded: list[tuple[int, int]] = []
    for c_start, c_end in chunks:
        slice_text = text[c_start:c_end]
        if len(slice_text) <= max_chars and len(slice_text.split()) <= max_words:
            bounded.append((c_start, c_end))
            continue
        word_matches = list(re.finditer(r"\S+", slice_text))
        i = 0
        while i < len(word_matches):
            sub_start = c_start + word_matches[i].start()
            j = i
            while j + 1 < len(word_matches):
                cand_end = c_start + word_matches[j + 1].end()
                if (j + 1 - i + 1) <= max_words and (cand_end - sub_start) <= max_chars:
                    j += 1
                else:
                    break
            bounded.append((sub_start, c_start + word_matches[j].end()))
            i = j + 1
    return bounded


def _load_records(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Input JSONL not found: {path}")
        with path.open("r", encoding="utf-8-sig") as fin:
            for line in fin:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                pid = row.get("post_id")
                if not isinstance(pid, str) or not pid.strip() or pid in seen_ids:
                    continue
                seen_ids.add(pid)
                rows.append(row)
    return rows


def build_silver_dataset(
    *,
    input_paths: list[Path],
    dictionary_path: Path,
    out_dir: Path,
    max_words: int = 120,
    max_chars: int = 650,
    neg_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate grouped train/dev/test Silver NER JSONL files and return summary stats."""
    snapshot = parse_snapshot(file_payload(dictionary_path))
    rows = _load_records(input_paths)
    out_dir.mkdir(parents=True, exist_ok=True)

    positives: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    negatives: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}

    for row in rows:
        post_id = row["post_id"].strip()
        platform = str(row.get("platform") or "unknown")
        split = _assign_split(post_id)

        raw_parts = []
        for field in ("post_text", "ocr_text"):
            val = row.get(field)
            if isinstance(val, str) and val.strip():
                raw_parts.append(val.strip())
        if not raw_parts:
            continue

        norm_text = normalize("\n".join(raw_parts), snapshot.replacements)
        if not norm_text.strip():
            continue

        meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        tiki_title = normalize(meta["title"], snapshot.replacements) if isinstance(meta.get("title"), str) else None
        brand_name = meta.get("brand_name") if isinstance(meta.get("brand_name"), str) else None

        spans = extract_silver_spans(norm_text, tiki_title=tiki_title, brand_name=brand_name)
        chunk_bounds = _chunk_text_segments(norm_text, max_words=max_words, max_chars=max_chars)

        for chunk_idx, (c_start, c_end) in enumerate(chunk_bounds):
            chunk_text = norm_text[c_start:c_end]
            if not chunk_text.strip():
                continue
            chunk_entities = [
                {
                    "start": sp["start"] - c_start,
                    "end": sp["end"] - c_start,
                    "label": sp["label"],
                    "text": chunk_text[sp["start"] - c_start : sp["end"] - c_start],
                }
                for sp in spans
                if sp["start"] >= c_start and sp["end"] <= c_end
            ]
            item = {
                "id": f"{post_id}#{chunk_idx}",
                "post_id": post_id,
                "platform": platform,
                "text": chunk_text,
                "entities": chunk_entities,
            }
            if chunk_entities:
                positives[split].append(item)
            else:
                negatives[split].append(item)

    rng = random.Random(seed)
    stats: dict[str, Any] = {
        "input_posts": len(rows),
        "dictionary_version": snapshot.version,
        "max_words": max_words,
        "max_chars": max_chars,
        "neg_ratio": neg_ratio,
        "splits": {},
    }

    for split in ("train", "dev", "test"):
        pos_list = positives[split]
        neg_pool = list(negatives[split])
        rng.shuffle(neg_pool)
        neg_keep = min(len(neg_pool), max(1 if neg_pool and pos_list else 0, int(round(len(pos_list) * neg_ratio))))
        combined = pos_list + neg_pool[:neg_keep]
        rng.shuffle(combined)

        out_path = out_dir / f"{split}.jsonl"
        with out_path.open("w", encoding="utf-8") as fout:
            for item in combined:
                fout.write(json.dumps(item, ensure_ascii=False) + "\n")

        label_counts: dict[str, int] = {"PRODUCT": 0, "ACTIVE_INGREDIENT": 0}
        platform_counts: dict[str, int] = {}
        max_seen_words = 0
        max_seen_chars = 0
        for item in combined:
            platform_counts[item["platform"]] = platform_counts.get(item["platform"], 0) + 1
            max_seen_words = max(max_seen_words, len(item["text"].split()))
            max_seen_chars = max(max_seen_chars, len(item["text"]))
            for ent in item["entities"]:
                label_counts[ent["label"]] = label_counts.get(ent["label"], 0) + 1

        stats["splits"][split] = {
            "chunks": len(combined),
            "positive_chunks": len(pos_list),
            "negative_chunks": neg_keep,
            "unique_posts": len({item["post_id"] for item in combined}),
            "entity_counts": label_counts,
            "platform_counts": platform_counts,
            "max_chunk_words": max_seen_words,
            "max_chunk_chars": max_seen_chars,
        }

    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build grouped Silver NER dataset from cleaned FB & Tiki JSONLs.")
    ap.add_argument("--tiki", type=Path, default=Path("data/data_tiki/cleaned/tiki_cleaned_dedup.jsonl"))
    ap.add_argument("--fb", type=Path, default=Path("data/data_fb/cleaned/fb_cleaned_scoped_dedup.jsonl"))
    ap.add_argument("--dictionary", type=Path, default=Path("streaming/dictionaries/dictionary-v1.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("ai/outputs/silver_ner"))
    ap.add_argument("--max-words", type=int, default=120)
    ap.add_argument("--max-chars", type=int, default=650)
    ap.add_argument("--neg-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    inputs = [p for p in (args.tiki, args.fb) if p and p.is_file()]
    if not inputs:
        raise FileNotFoundError("No valid --tiki or --fb JSONL files found")
    stats = build_silver_dataset(
        input_paths=inputs,
        dictionary_path=args.dictionary,
        out_dir=args.out_dir,
        max_words=args.max_words,
        max_chars=args.max_chars,
        neg_ratio=args.neg_ratio,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
