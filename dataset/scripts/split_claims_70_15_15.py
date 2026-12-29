"""Split labeled pilot claims into leak-free 70/15/15 train/dev/test splits grouped by `post_id`.

Ensures all claims (`C1..Cn`) of a given post stay in the exact same split while
preserving platform (`facebook` vs `tiki`) and 6-label + binary label distributions.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SPLIT_NAMES = ("train", "dev", "test")
DEFAULT_RATIOS = (0.70, 0.15, 0.15)


def _apportion_counts(total: int, ratios: tuple[float, float, float]) -> dict[str, int]:
    norm = sum(ratios)
    if norm <= 0:
        raise ValueError("Ratios must sum to a positive number.")
    weights = [r / norm for r in ratios]
    exact = [total * w for w in weights]
    floored = [int(x) for x in exact]
    rem = total - sum(floored)
    order = sorted(range(len(SPLIT_NAMES)), key=lambda i: (-(exact[i] - floored[i]), i))
    for i in order[:rem]:
        floored[i] += 1
    return dict(zip(SPLIT_NAMES, floored))


def _apportion_platform_quotas(
    n_fb: int,
    n_tiki: int,
    split_totals: dict[str, int],
    ratios: tuple[float, float, float],
) -> dict[str, dict[str, int]]:
    """Allocate `(facebook, tiki)` quotas per split matching overall and split totals."""
    total = n_fb + n_tiki
    if total == 0:
        return {s: {"facebook": 0, "tiki": 0} for s in SPLIT_NAMES}
    fb_share = n_fb / total
    quotas: dict[str, dict[str, int]] = {}
    fb_exact = [split_totals[s] * fb_share for s in SPLIT_NAMES]
    fb_alloc = [min(n_fb, int(round(x))) for x in fb_exact]
    # Adjust rounding drift so sum(fb_alloc) == n_fb and each <= split_totals[s]
    while sum(fb_alloc) < n_fb:
        cands = [i for i, s in enumerate(SPLIT_NAMES) if fb_alloc[i] < split_totals[s]]
        if not cands:
            break
        best = max(cands, key=lambda i: fb_exact[i] - fb_alloc[i])
        fb_alloc[best] += 1
    while sum(fb_alloc) > n_fb:
        cands = [i for i in range(len(SPLIT_NAMES)) if fb_alloc[i] > 0]
        if not cands:
            break
        best = max(cands, key=lambda i: fb_alloc[i] - fb_exact[i])
        fb_alloc[best] -= 1

    for idx, s in enumerate(SPLIT_NAMES):
        fb_q = fb_alloc[idx]
        tk_q = split_totals[s] - fb_q
        quotas[s] = {"facebook": fb_q, "tiki": tk_q}
    return quotas


def _binary_label(label: str) -> tuple[str, int]:
    if label == "COMPLIANT":
        return ("COMPLIANT", 0)
    return ("FLAGGED_OR_NEI", 1)


def _score_assignment(
    split_posts: dict[str, list[dict[str, Any]]],
    ratios: tuple[float, float, float],
    total_claims: int,
    label_totals: Counter[str],
    label_post_counts: Counter[str],
) -> float:
    norm = sum(ratios)
    w_by_split = {s: r / norm for s, r in zip(SPLIT_NAMES, ratios)}

    score = 0.0
    label_counts_by_split: dict[str, Counter[str]] = {}
    for s in SPLIT_NAMES:
        posts = split_posts[s]
        c_total = sum(p["claim_count"] for p in posts)
        target_c = total_claims * w_by_split[s]
        score += ((c_total - target_c) / max(1.0, target_c)) ** 2 * 10.0

        lc: Counter[str] = Counter()
        for p in posts:
            lc.update(p["label_counts"])
        label_counts_by_split[s] = lc

        for lbl, tot in label_totals.items():
            target_l = tot * w_by_split[s]
            score += ((lc[lbl] - target_l) / max(1.0, target_l)) ** 2
            # Strongly prefer keeping every label represented in dev/test when >= 3 distinct posts have it
            if s in ("dev", "test") and lc[lbl] == 0:
                if label_post_counts[lbl] >= 3:
                    score += 1000.0
                elif label_post_counts[lbl] == 2:
                    score += 50.0
    return score


def _post_rows(posts: list[dict[str, Any]], texts: dict[str, str]) -> list[dict[str, Any]]:
    """One row per post: full text, labelled with its most frequent violation, else COMPLIANT."""
    out = []
    for p in posts:
        violations = Counter({k: n for k, n in p["label_counts"].items() if k not in ("COMPLIANT", "NEI")})
        label = min(violations, key=lambda k: (-violations[k], k)) if violations else "COMPLIANT"
        first = p["rows"][0]
        out.append({
            **{k: first.get(k) for k in ("sample_no", "post_id", "platform", "product_category", "domain")},
            "claim_id": "POST",
            "claim_source": "full_post",
            "claim_text": texts[p["post_id"]],
            "label": label,
            "binary_label_id": _binary_label(label)[1],
        })
    return out


def split_claims_dataset(
    *,
    input_csv: Path,
    out_dir: Path,
    ratios: tuple[float, float, float] = DEFAULT_RATIOS,
    seed: int = 42,
    trials: int = 1200,
    holdout_ids: set[str] | None = None,
    holdout_shared: bool = False,
    posts_jsonl: Path | None = None,
    label_col: str = "label",
    sample_no_col: str = "sample_no",
    emit_post_splits: bool = False,
) -> dict[str, Any]:
    """Split labeled claims into `train`, `dev`, `test` grouped strictly by `post_id`.

    `holdout_ids` and, with `holdout_shared`, posts labeled by several annotators never enter `train`.
    `posts_jsonl` (full post texts) or `emit_post_splits=True` (using inline `post_text`/`ocr_text`/`asr_text`
    CSV columns) also writes `post_<split>.jsonl` with one row per post.
    """
    if not input_csv.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")
    if len(ratios) != 3 or any(r <= 0 for r in ratios):
        raise ValueError(f"Expected 3 positive ratios, got {ratios}")

    with input_csv.open("r", encoding="utf-8-sig", newline="") as fin:
        reader = csv.DictReader(fin)
        if reader.fieldnames:
            reader.fieldnames = [f.strip() for f in reader.fieldnames]
        base_fields = list(reader.fieldnames or [])
        if label_col not in base_fields:
            raise ValueError(f"Label column {label_col!r} not found in {input_csv} headers: {base_fields}")
        if sample_no_col != "sample_no" and sample_no_col not in base_fields:
            raise ValueError(f"sample_no column {sample_no_col!r} not found in {input_csv} headers: {base_fields}")
        rows = []
        for r in reader:
            if label_col != "label":
                r["label"] = (r.get(label_col) or "").strip()
            if sample_no_col != "sample_no":
                r["sample_no"] = (r.get(sample_no_col) or "").strip()
            # Guideline section 0: non-ad / out-of-scope posts and non-claims never enter a split.
            if (r.get("post_scope") or "").strip().upper() in ("NOT_AD", "OUT_OF_SCOPE"):
                continue
            if (r.get("label") or "").strip().upper() == "INVALID_CLAIM":
                continue
            rows.append(r)

    if not rows:
        raise ValueError(f"No rows found in {input_csv}")

    posts_map: dict[str, dict[str, Any]] = {}
    label_totals: Counter[str] = Counter()
    label_post_sets: dict[str, set[str]] = defaultdict(set)

    for row in rows:
        pid = row["post_id"]
        lbl = (row.get("label") or "").strip()
        if not lbl:
            raise ValueError(f"Missing label on post_id={pid}, claim_id={row.get('claim_id')}")
        bin_lbl, bin_id = _binary_label(lbl)
        enriched = dict(row)
        enriched["binary_label"] = bin_lbl
        enriched["binary_label_id"] = str(bin_id)

        if pid not in posts_map:
            plat = (row.get("platform") or "").strip().lower()
            posts_map[pid] = {
                "post_id": pid,
                "sample_no": int(row["sample_no"]) if str(row.get("sample_no", "")).isdigit() else 0,
                "platform_group": "tiki" if plat == "tiki" else "facebook",
                "rows": [],
                "label_counts": Counter(),
                "claim_count": 0,
            }
        posts_map[pid]["rows"].append(enriched)
        posts_map[pid]["label_counts"][lbl] += 1
        posts_map[pid]["claim_count"] += 1
        label_totals[lbl] += 1
        label_post_sets[lbl].add(pid)

    label_post_counts = Counter({lbl: len(pids) for lbl, pids in label_post_sets.items()})
    fb_posts = sorted((p for p in posts_map.values() if p["platform_group"] == "facebook"), key=lambda x: x["post_id"])
    tiki_posts = sorted((p for p in posts_map.values() if p["platform_group"] == "tiki"), key=lambda x: x["post_id"])

    holdout = set(holdout_ids or ()) & posts_map.keys()
    if holdout_shared:
        holdout |= {r["post_id"] for r in rows if "," in (r.get("annotator") or "")}

    post_texts: dict[str, str] = {}
    if posts_jsonl:
        with posts_jsonl.open("r", encoding="utf-8-sig") as fposts:
            for line in fposts:
                if line.strip():
                    t = json.loads(line)
                    post_texts[t["post_id"]] = "\n".join(t[k] for k in ("post_text", "ocr_text", "asr_text") if t.get(k))
        missing = [pid for pid in posts_map if not post_texts.get(pid)]
        if missing:
            raise ValueError(f"{len(missing)} posts have no text in {posts_jsonl}, e.g. {missing[:3]}")
    elif emit_post_splits:
        for pid, p in posts_map.items():
            first = p["rows"][0]
            post_texts[pid] = "\n".join(
                (first.get(k) or "").strip() for k in ("post_text", "ocr_text", "asr_text") if (first.get(k) or "").strip()
            )
        missing = [pid for pid in posts_map if not post_texts.get(pid)]
        if missing:
            raise ValueError(f"{len(missing)} posts have no inline text in {input_csv}, e.g. {missing[:3]}")

    total_posts = len(posts_map)
    total_claims = len(rows)
    split_totals = _apportion_counts(total_posts, ratios)
    quotas = _apportion_platform_quotas(len(fb_posts), len(tiki_posts), split_totals, ratios)

    for group, plat in ((fb_posts, "facebook"), (tiki_posts, "tiki")):
        held = sum(p["post_id"] in holdout for p in group)
        room = quotas["dev"][plat] + quotas["test"][plat]
        if held > room:
            raise ValueError(f"{held} {plat} holdout posts do not fit in dev+test ({room} posts)")

    rng = random.Random(seed)
    best_score = float("inf")
    best_assignment: dict[str, list[dict[str, Any]]] | None = None

    for _ in range(max(1, trials)):
        fb_shuf = list(fb_posts)
        tk_shuf = list(tiki_posts)
        rng.shuffle(fb_shuf)
        rng.shuffle(tk_shuf)
        if holdout:
            for shuf, plat in ((fb_shuf, "facebook"), (tk_shuf, "tiki")):
                shuf.sort(key=lambda p: p["post_id"] in holdout)  # train takes the front of the list
                n_train = quotas["train"][plat]
                rest = shuf[n_train:]
                rng.shuffle(rest)
                shuf[n_train:] = rest

        cand: dict[str, list[dict[str, Any]]] = {}
        fb_idx = 0
        tk_idx = 0
        for s in SPLIT_NAMES:
            q_fb = quotas[s]["facebook"]
            q_tk = quotas[s]["tiki"]
            cand[s] = fb_shuf[fb_idx : fb_idx + q_fb] + tk_shuf[tk_idx : tk_idx + q_tk]
            fb_idx += q_fb
            tk_idx += q_tk

        sc = _score_assignment(cand, ratios, total_claims, label_totals, label_post_counts)
        if sc < best_score:
            best_score = sc
            best_assignment = cand

    assert best_assignment is not None

    out_dir.mkdir(parents=True, exist_ok=True)
    out_fields = list(base_fields)
    for extra in ("sample_no", "label", "binary_label", "binary_label_id"):
        if extra not in out_fields:
            out_fields.append(extra)

    split_ids: dict[str, list[str]] = {}
    summary_splits: dict[str, Any] = {}

    for s in SPLIT_NAMES:
        ordered_posts = sorted(best_assignment[s], key=lambda p: (p["sample_no"], p["post_id"]))
        split_ids[s] = sorted(p["post_id"] for p in ordered_posts)
        split_rows = [r for p in ordered_posts for r in p["rows"]]

        csv_path = out_dir / f"{s}.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as fcsv:
            writer = csv.DictWriter(fcsv, fieldnames=out_fields)
            writer.writeheader()
            writer.writerows(split_rows)

        jsonl_path = out_dir / f"{s}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as fjl:
            for r in split_rows:
                rec = dict(r)
                rec["sample_no"] = int(rec["sample_no"]) if str(rec.get("sample_no", "")).isdigit() else rec.get("sample_no")
                rec["binary_label_id"] = int(rec["binary_label_id"])
                fjl.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if post_texts:
            (out_dir / f"post_{s}.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in _post_rows(ordered_posts, post_texts)),
                encoding="utf-8",
            )

        plat_post_counts = Counter(p["platform_group"] for p in ordered_posts)
        plat_claim_counts = Counter("tiki" if (r.get("platform") or "").strip().lower() == "tiki" else "facebook" for r in split_rows)
        lbl_counts = Counter(r["label"] for r in split_rows)
        bin_counts = Counter(r["binary_label"] for r in split_rows)

        summary_splits[s] = {
            "posts": len(ordered_posts),
            "post_ratio_pct": round(len(ordered_posts) / total_posts * 100, 2),
            "claims": len(split_rows),
            "claim_ratio_pct": round(len(split_rows) / total_claims * 100, 2),
            "posts_by_platform": dict(sorted(plat_post_counts.items())),
            "claims_by_platform": dict(sorted(plat_claim_counts.items())),
            "labels_6class": dict(sorted(lbl_counts.items())),
            "labels_binary": dict(sorted(bin_counts.items())),
        }

    ids_path = out_dir / "split_ids.json"
    ids_path.write_text(json.dumps(split_ids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = {
        "input_csv": str(input_csv),
        "seed": seed,
        "ratios": list(ratios),
        "total_posts": total_posts,
        "total_claims": total_claims,
        "holdout_posts": len(holdout),
        "holdout_posts_in_train": len(holdout & set(split_ids["train"])),
        "post_overlap_count": len(
            (set(split_ids["train"]) & set(split_ids["dev"]))
            | (set(split_ids["train"]) & set(split_ids["test"]))
            | (set(split_ids["dev"]) & set(split_ids["test"]))
        ),
        "splits": summary_splits,
    }
    summary_path = out_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Split labeled claims 70/15/15 grouped strictly by post_id.")
    ap.add_argument("--input", type=Path, default=Path("data/gold_1000/gold_labeled.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/gold_1000/splits_70_15_15"))
    ap.add_argument("--ratios", type=float, nargs=3, default=list(DEFAULT_RATIOS), metavar=("TRAIN", "DEV", "TEST"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trials", type=int, default=1200)
    ap.add_argument("--holdout-shared", action="store_true", help="Keep posts labeled by several annotators out of train.")
    ap.add_argument("--holdout-split-ids", type=Path, default=None, help="Old split_ids.json whose dev/test posts stay out of train.")
    ap.add_argument("--posts-jsonl", type=Path, default=None, help="Full posts (gold_1000.jsonl): also write post_<split>.jsonl.")
    ap.add_argument("--label-col", default="label", help="CSV column holding the final claim label (default: label).")
    ap.add_argument("--sample-no-col", default="sample_no", help="CSV column holding the post sample number (default: sample_no).")
    ap.add_argument("--emit-post-splits", action="store_true", help="Emit post_<split>.jsonl using inline post_text/ocr_text/asr_text columns from CSV.")
    args = ap.parse_args(argv)

    holdout_ids: set[str] = set()
    if args.holdout_split_ids:
        old = json.loads(args.holdout_split_ids.read_text(encoding="utf-8"))
        holdout_ids = set(old["dev"]) | set(old["test"])

    summary = split_claims_dataset(
        input_csv=args.input,
        out_dir=args.out_dir,
        ratios=tuple(args.ratios),
        seed=args.seed,
        trials=args.trials,
        holdout_ids=holdout_ids,
        holdout_shared=args.holdout_shared,
        posts_jsonl=args.posts_jsonl,
        label_col=args.label_col,
        sample_no_col=args.sample_no_col,
        emit_post_splits=args.emit_post_splits,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
