"""Deterministic stratified sampler for the 100-post annotation pilot (T10: 70% FB, 30% Tiki).

Draws 70 Facebook posts stratified across `product_category` and 30 Tiki products
stratified across `domain`, balancing posts with and without dictionary phrase matches,
and freezes `pilot_100_ids.json` so pilot items are excluded from training/silver splits.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.stage3.claim_decomposer import decompose_claims  # noqa: E402
from streaming.dictionary import file_payload, parse_snapshot  # noqa: E402
from streaming.normalization import normalize  # noqa: E402
from streaming.phrases import match_phrases  # noqa: E402


def _media_uri(media_path: Any) -> str | None:
    if not isinstance(media_path, str):
        return None
    cleaned = media_path.strip()
    if not cleaned or cleaned == "None":
        return None
    name = PurePosixPath(cleaned.replace("\\", "/")).name
    return f"s3://posts-media/{name}" if name else None


def _apportion_strata(strata: dict[str, list[dict[str, Any]]], target_n: int) -> dict[str, int]:
    """Allocate `target_n` slots proportionally with floor 1 for strata >= 20 items."""
    if target_n <= 0 or not strata:
        return {k: 0 for k in strata}
    total_avail = sum(len(v) for v in strata.values())
    if total_avail <= target_n:
        return {k: len(v) for k, v in strata.items()}

    alloc = {k: 0 for k in strata}
    for k, items in sorted(strata.items()):
        if len(items) >= 20 and sum(alloc.values()) < target_n:
            alloc[k] = 1

    exact = {k: (target_n * len(items)) / total_avail for k, items in strata.items()}
    for k in sorted(strata):
        floored = int(exact[k])
        if floored > alloc[k]:
            take = min(floored - alloc[k], len(strata[k]) - alloc[k], target_n - sum(alloc.values()))
            alloc[k] += max(0, take)

    while sum(alloc.values()) < target_n:
        candidates = [
            (exact[k] - alloc[k], len(strata[k]), k)
            for k in strata
            if alloc[k] < len(strata[k])
        ]
        if not candidates:
            break
        candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
        alloc[candidates[0][2]] += 1
    return alloc


def _pick_from_stratum(items: list[dict[str, Any]], quota: int, rng: random.Random, *, signal_ratio: float = 0.65) -> list[dict[str, Any]]:
    if quota <= 0 or not items:
        return []
    sig = [x for x in items if x["_matched_phrase_ids"]]
    non_sig = [x for x in items if not x["_matched_phrase_ids"]]
    rng.shuffle(sig)
    rng.shuffle(non_sig)

    want_sig = min(len(sig), round(quota * signal_ratio))
    chosen = sig[:want_sig]
    remaining = quota - len(chosen)
    if remaining > 0:
        chosen.extend(non_sig[:remaining])
    still_needed = quota - len(chosen)
    if still_needed > 0:
        chosen.extend(sig[want_sig : want_sig + still_needed])
    return chosen


def _load_eligible(
    path: Path,
    snapshot: Any,
    *,
    stratum_field: str,
    min_text_chars: int = 40,
    require_claims: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {path}")
    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()

    with path.open("r", encoding="utf-8-sig") as fin:
        for line in fin:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            pid = row.get("post_id")
            if not isinstance(pid, str) or not pid.strip() or pid in seen:
                continue
            seen.add(pid)

            post_text = (row.get("post_text") or "").strip()
            ocr_text = (row.get("ocr_text") or "").strip()
            if len(post_text) < min_text_chars:
                continue

            combined = normalize("\n".join(p for p in (post_text, ocr_text) if p), snapshot.replacements)
            try:
                matches = match_phrases(combined, snapshot.phrases)
            except ValueError:
                matches = []
            phrase_ids = sorted({m["phrase_id"] for m in matches})
            if require_claims and not decompose_claims(post_text, ocr_text, snapshot=snapshot, backend="rule", max_claims=1):
                continue

            row_copy = dict(row)
            row_copy["_matched_phrase_ids"] = phrase_ids
            row_copy["_has_ocr"] = bool(ocr_text)
            key = str(row.get(stratum_field) or "khac")
            strata[key].append(row_copy)

    return dict(strata)


def sample_pilot_dataset(
    *,
    fb_path: Path,
    tiki_path: Path,
    dictionary_path: Path,
    out_dir: Path,
    n_fb: int = 70,
    n_tiki: int = 30,
    seed: int = 42,
    require_claims: bool = True,
) -> dict[str, Any]:
    """Sample stratified `n_fb` + `n_tiki` posts and write frozen pilot outputs."""
    snapshot = parse_snapshot(file_payload(dictionary_path))
    rng = random.Random(seed)

    fb_strata = _load_eligible(fb_path, snapshot, stratum_field="product_category", require_claims=require_claims)
    tiki_strata = _load_eligible(tiki_path, snapshot, stratum_field="domain", require_claims=require_claims)

    fb_alloc = _apportion_strata(fb_strata, n_fb)
    tiki_alloc = _apportion_strata(tiki_strata, n_tiki)

    selected: list[dict[str, Any]] = []
    for cat in sorted(fb_alloc):
        selected.extend(_pick_from_stratum(fb_strata[cat], fb_alloc[cat], rng))
    for dom in sorted(tiki_alloc):
        selected.extend(_pick_from_stratum(tiki_strata[dom], tiki_alloc[dom], rng))

    rng.shuffle(selected)
    out_dir.mkdir(parents=True, exist_ok=True)

    posts_out = out_dir / "pilot_100_posts.jsonl"
    ids_out = out_dir / "pilot_100_ids.json"
    summary_out = out_dir / "pilot_100_summary.json"

    by_platform: dict[str, int] = defaultdict(int)
    by_category: dict[str, int] = defaultdict(int)
    by_domain: dict[str, int] = defaultdict(int)
    with_signal = 0
    with_ocr = 0
    with_media = 0

    with posts_out.open("w", encoding="utf-8") as fout:
        for idx, row in enumerate(selected, start=1):
            phrase_ids = row.pop("_matched_phrase_ids", [])
            has_ocr = bool(row.pop("_has_ocr", False))
            uri = _media_uri(row.get("media_path"))
            row["pilot_sample_no"] = idx
            row["media_uri"] = uri
            row["matched_phrase_ids"] = phrase_ids
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

            plat = str(row.get("platform") or "unknown")
            grp = "tiki" if plat == "tiki" else "facebook"
            by_platform[grp] += 1
            by_category[str(row.get("product_category") or "khac")] += 1
            if row.get("domain"):
                by_domain[str(row["domain"])] += 1
            if phrase_ids:
                with_signal += 1
            if has_ocr:
                with_ocr += 1
            if uri:
                with_media += 1

    frozen_ids = sorted(row["post_id"] for row in selected)
    ids_out.write_text(json.dumps(frozen_ids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = {
        "seed": seed,
        "total_selected": len(selected),
        "by_source_group": dict(by_platform),
        "by_product_category": dict(sorted(by_category.items())),
        "by_tiki_domain": dict(sorted(by_domain.items())),
        "with_phrase_signal": with_signal,
        "without_phrase_signal": len(selected) - with_signal,
        "with_ocr_text": with_ocr,
        "with_media_uri": with_media,
        "fb_allocation": fb_alloc,
        "tiki_allocation": tiki_alloc,
    }
    summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sample 100 stratified pilot posts (70% FB, 30% Tiki) for T10.")
    ap.add_argument("--fb", type=Path, default=Path("data/data_fb/cleaned/fb_cleaned_scoped_dedup.jsonl"))
    ap.add_argument("--tiki", type=Path, default=Path("data/data_tiki/cleaned/tiki_cleaned_dedup.jsonl"))
    ap.add_argument("--dictionary", type=Path, default=Path("streaming/dictionaries/dictionary-v1.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/pilot_100"))
    ap.add_argument("--n-fb", type=int, default=70)
    ap.add_argument("--n-tiki", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--allow-empty-claims",
        action="store_true",
        help="Include eligible posts even when rule claim decomposition extracts zero claims.",
    )
    args = ap.parse_args(argv)

    summary = sample_pilot_dataset(
        fb_path=args.fb,
        tiki_path=args.tiki,
        dictionary_path=args.dictionary,
        out_dir=args.out_dir,
        n_fb=args.n_fb,
        n_tiki=args.n_tiki,
        seed=args.seed,
        require_claims=not args.allow_empty_claims,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
