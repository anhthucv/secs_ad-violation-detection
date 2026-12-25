"""Gộp sheet claim, toàn văn bài và ASR thành một file cho tool gán nhãn: mỗi dòng một bài.

    python dataset/annotation_tool/pack.py --sheet gold_1000_v2.csv --posts posts_full.jsonl --asr-jsonl asr_1000.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.annotation_tool.store import CLAIM_COLUMNS, DATA_DIR, LABELS, SCOPES, majority  # noqa: E402
from dataset.scripts.augment_claims import POST_COLUMNS, read_jsonl, read_sheet  # noqa: E402


def machine_label(row: dict[str, str]) -> dict[str, str]:
    label = row.get("label 1") or row.get("label") or ""
    if label not in LABELS:
        return {}
    return {"label": label, **{c: row.get(c, "") for c in ("annotation_reason", "regulation_reference")}}


def build_tasks(sheet: Path, posts: Path, asr_jsonl: Path) -> dict[str, dict[str, Any]]:
    """{post_id: thông tin bài + toàn văn + claims}. Phạm vi bài do người gán; nhãn claim có sẵn là của máy nên để riêng ở `machine`."""
    _, rows = read_sheet(sheet)
    texts, asr = read_jsonl(posts), read_jsonl(asr_jsonl)
    if missing := rows.keys() - texts.keys():
        raise SystemExit(f"{len(missing)} bài trong sheet không có toàn văn ở {posts}, ví dụ {min(missing)}")
    tasks = {}
    for pid, post_rows in rows.items():
        claims: dict[str, dict[str, Any]] = {}  # sheet có thể bị dán trùng: giữ một dòng mỗi claim_id
        for row in post_rows:
            if row.get("claim_text"):
                claims.setdefault(row["claim_id"], {**{c: row.get(c, "") for c in CLAIM_COLUMNS}, "machine": machine_label(row)})
        post = {c: post_rows[0].get(c, "") for c in POST_COLUMNS if c != "missing_warning"}
        post["post_scope"] = majority([r["post_scope"] for r in post_rows if r.get("post_scope") in SCOPES])
        full = texts[pid]
        tasks[pid] = {
            **post,
            "post_text": full.get("post_text") or post["post_text_preview"],
            "ocr_text": full.get("ocr_text") or post["ocr_text_preview"],
            "asr_text": asr.get(pid, {}).get("asr_text") or full.get("transcript_text") or "",
            "claims": list(claims.values()),
        }
    return dict(sorted(tasks.items(), key=lambda item: int(item[1]["sample_no"] or 0)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, required=True)
    ap.add_argument("--posts", type=Path, required=True)
    ap.add_argument("--asr-jsonl", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=DATA_DIR / "gold_1000.jsonl")
    args = ap.parse_args(argv)
    for path in (args.sheet, args.posts, args.asr_jsonl):
        if not path.is_file():
            ap.error(f"không thấy {path}")
    tasks = build_tasks(args.sheet, args.posts, args.asr_jsonl)
    with args.out.open("w", encoding="utf-8", newline="\n") as fout:
        fout.writelines(json.dumps(task, ensure_ascii=False) + "\n" for task in tasks.values())
    print(f"{len(tasks)} bài, {sum(len(t['claims']) for t in tasks.values())} claim, "
          f"{sum(bool(t['asr_text']) for t in tasks.values())} bài có ASR -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
