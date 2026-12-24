"""Đọc bài/claim cần gán, lưu nhãn riêng từng người, gộp kết quả và tính Cohen's Kappa.

    python dataset/annotation_tool/store.py     # -> data/gold_1000/gold_merged.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.scripts.augment_claims import POST_COLUMNS, drop_partial_line, read_jsonl, read_sheet  # noqa: E402

DATA_DIR = REPO_ROOT / "data/gold_1000"
ANNOTATORS = ("Nghia", "Phuoc", "Thu")
SCOPES = ("IN_SCOPE", "NOT_AD", "OUT_OF_SCOPE")
WARNINGS = ("yes", "no", "na")
SOURCES = ("post_text", "ocr_text", "asr_text")
LABELS = (
    "PROHIBITED_MEDICAL_CLAIM",
    "MISLEADING_AUTHORITY_ENDORSEMENT",
    "METADATA_MISMATCH_OR_UNVERIFIED_REG",
    "EXAGGERATED_ABSOLUTE_CLAIM",
    "COMPLIANT",
    "NEI",
    "INVALID_CLAIM",
)
CLAIM_COLUMNS = ("claim_id", "claim_source", "claim_type", "claim_text")


def machine_label(row: dict[str, str]) -> dict[str, str]:
    label = row.get("label 1") or row.get("label") or ""
    if label not in LABELS:
        return {}
    return {"label": label, **{c: row.get(c, "") for c in ("annotation_reason", "regulation_reference")}}


def load_tasks(sheet: Path, new_claims: Path | None = None) -> dict[str, dict[str, Any]]:
    """{post_id: thông tin bài + claims}. Phạm vi bài do người gán; nhãn claim có sẵn là của máy nên để riêng ở `machine`."""
    _, rows = read_sheet(sheet)
    if new_claims:
        for pid, extra in read_sheet(new_claims)[1].items():
            rows.setdefault(pid, []).extend(extra)
    tasks = {}
    for pid, post_rows in rows.items():
        claims: dict[str, dict[str, str]] = {}  # claim mới có thể đã được dán vào sheet: giữ một dòng mỗi claim_id
        for row in post_rows:
            if row.get("claim_text"):
                claims.setdefault(row["claim_id"], {**{c: row.get(c, "") for c in CLAIM_COLUMNS}, "machine": machine_label(row)})
        post = {c: post_rows[0].get(c, "") for c in POST_COLUMNS if c != "missing_warning"}
        post["post_scope"] = majority([r["post_scope"] for r in post_rows if r.get("post_scope") in SCOPES])
        tasks[pid] = {**post, "claims": list(claims.values())}
    return dict(sorted(tasks.items(), key=lambda item: int(item[1]["sample_no"] or 0)))


def load_assignments(path: Path) -> dict[str, tuple[int, int]]:
    """{"shared" | tên người: (từ bài, đến bài)}. Phần chung cả ba cùng chấm, phần riêng không được chồng nhau."""
    ranges = {name: tuple(value) for name, value in json.loads(path.read_text(encoding="utf-8")).items()}
    if set(ranges) != {"shared", *ANNOTATORS}:
        raise ValueError(f"{path.name} phải có đúng các mục: shared, {', '.join(ANNOTATORS)}")
    for name, (low, high) in ranges.items():
        if low > high:
            raise ValueError(f"{path.name}: khoảng của {name} bị ngược ({low} > {high})")
    ordered = sorted(ranges.items(), key=lambda item: item[1])
    for (a, (_, end)), (b, (start, _)) in zip(ordered, ordered[1:]):
        if start <= end:
            raise ValueError(f"{path.name}: phần của {a} và {b} chồng nhau ở bài {start}")
    return ranges


def annotation_file(folder: Path, annotator: str) -> Path:
    if annotator not in ANNOTATORS:
        raise ValueError(f"Người gán không hợp lệ: {annotator!r}")
    return folder / f"{annotator}.jsonl"


def load_annotations(folder: Path, annotator: str) -> dict[str, dict[str, Any]]:
    return read_jsonl(annotation_file(folder, annotator))


def save_annotation(folder: Path, annotator: str, record: dict[str, Any]) -> None:
    """Ghi nối, không ghi đè: dòng cuối của mỗi bài là bản hiện hành, các dòng trước là lịch sử."""
    path = annotation_file(folder, annotator)
    folder.mkdir(parents=True, exist_ok=True)
    drop_partial_line(path)
    record = {**record, "annotator": annotator, "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with path.open("a", encoding="utf-8", newline="\n") as fout:
        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        fout.flush()
        os.fsync(fout.fileno())


def problems(task: dict[str, Any], record: dict[str, Any] | None) -> list[str]:
    """Những gì còn thiếu; rỗng nghĩa là bài đã gán xong. Claim bổ sung sau này làm bài trở lại chưa xong."""
    if not record:
        return [] if task["post_scope"] in ("NOT_AD", "OUT_OF_SCOPE") else ["Chưa gán"]
    if record.get("post_scope") not in SCOPES:
        return ["Chưa chọn phạm vi bài (post_scope)"]
    if record["post_scope"] != "IN_SCOPE":
        return []
    out = []
    if record.get("missing_warning") not in WARNINGS:
        out.append("Chưa chọn khuyến cáo bắt buộc (missing_warning)")
    unlabeled = [c["claim_id"] for c in task["claims"] if record["labels"].get(c["claim_id"], {}).get("label") not in LABELS]
    if unlabeled:
        out.append("Claim chưa có nhãn: " + ", ".join(unlabeled))
    if any(c.get("label") not in LABELS or c.get("claim_source") not in SOURCES for c in record["added"]):
        out.append("Claim thêm mới phải có đủ nguồn và nhãn")
    return out


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[k] * right[k] for k in left) / n**2
    observed = sum(a == b for a, b in pairs) / n
    return 1.0 if expected == 1 else round((observed - expected) / (1 - expected), 3)


def majority(votes: list[str]) -> str:
    """Giá trị quá bán; rỗng nếu bất đồng."""
    if not votes:
        return ""
    value, count = Counter(votes).most_common(1)[0]
    return value if count * 2 > len(votes) else ""


def agreement(tasks: dict[str, Any], done: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Chỉ tính bài cả hai chấm mù: cùng nhìn một nhãn gợi ý thì Kappa cao giả tạo."""
    report = {}
    for a, b in combinations(done, 2):
        shared = [p for p in done[a].keys() & done[b].keys() if done[a][p].get("blind") and done[b][p].get("blind")]
        labels = [
            (done[a][p]["labels"][c["claim_id"]]["label"], done[b][p]["labels"][c["claim_id"]]["label"])
            for p in shared if done[a][p]["post_scope"] == done[b][p]["post_scope"] == "IN_SCOPE"
            for c in tasks[p]["claims"]
        ]
        report[f"{a}-{b}"] = {"blind_posts": len(shared), "claims": len(labels), "label_kappa": cohen_kappa(labels)}
    return report


def merged_rows(tasks: dict[str, Any], done: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    rows = []
    for pid, task in tasks.items():
        records = {name: posts[pid] for name, posts in done.items() if pid in posts}
        scope = majority([r["post_scope"] for r in records.values()]) if records else task["post_scope"]
        in_scope = {n: r for n, r in records.items() if r["post_scope"] == "IN_SCOPE"} if scope == "IN_SCOPE" else {}
        warning = majority([r["missing_warning"] for r in in_scope.values()]) if in_scope else ("na" if scope in ("NOT_AD", "OUT_OF_SCOPE") else "")
        claims = [(c, {n: r["labels"][c["claim_id"]] for n, r in in_scope.items()}) for c in task["claims"]]
        added: dict[str, tuple[dict[str, str], dict[str, Any]]] = {}
        for name, record in in_scope.items():
            for claim in record["added"]:
                key = re.sub(r"\s+", " ", claim["claim_text"]).strip().casefold()
                added.setdefault(key, (claim, {}))[1][name] = claim
        last = max((int(m[1]) for c in task["claims"] if (m := re.fullmatch(r"C(\d+)", c["claim_id"]))), default=0)
        for number, (claim, votes) in enumerate(added.values(), start=last + 1):
            claims.append(({"claim_id": f"C{number}", "claim_type": "", **claim}, votes))
        for claim, votes in claims:
            label = majority([v["label"] for v in votes.values()])
            conflict = bool(records) and (not scope or (scope == "IN_SCOPE" and (not label or not warning)))
            rows.append({
                **{c: task[c] for c in POST_COLUMNS if c in task},
                "post_scope": scope, "missing_warning": warning,
                **{c: claim.get(c, "") for c in CLAIM_COLUMNS},
                **{f"label_{n}": votes.get(n, {}).get("label", "") for n in ANNOTATORS},
                "label": label,
                **{c: " | ".join(f"{n}: {v[c]}" for n, v in votes.items() if v.get(c))
                   for c in ("regulation_reference", "annotation_reason")},
                "annotator": ",".join(records),
                "review_status": "conflict" if conflict else "unreviewed" if problems(task, None) and not records else "reviewed",
            })
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, default=DATA_DIR / "gold_1000.csv")
    ap.add_argument("--new-claims", type=Path, default=None)
    ap.add_argument("--annotations", type=Path, default=DATA_DIR / "annotations")
    ap.add_argument("--out", type=Path, default=DATA_DIR / "gold_merged.csv")
    args = ap.parse_args(argv)
    if args.out.resolve() == args.sheet.resolve():
        ap.error("--out trùng --sheet: sẽ ghi đè sheet gốc")
    tasks = load_tasks(args.sheet, args.new_claims)
    done = {
        name: {p: r for p, r in load_annotations(args.annotations, name).items() if p in tasks and not problems(tasks[p], r)}
        for name in ANNOTATORS
    }
    rows = merged_rows(tasks, done)
    with args.out.open("w", encoding="utf-8-sig", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({
        "posts_done": {name: len(posts) for name, posts in done.items()},
        "claims_by_status": Counter(r["review_status"] for r in rows),
        "agreement": agreement(tasks, done),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
