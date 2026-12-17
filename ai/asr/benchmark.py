"""T13 bước 4: chép lời một mẫu nhỏ bài có video và đo thời gian xử lý mỗi bài.

Chạy từ thư mục gốc repo:
    python -m ai.asr.benchmark --input ../crawler/data/processed/posts.scoped.dedup.anon.jsonl \
        --base ../crawler --model ../models/phowhisper-small-ct2 --limit 50 --out asr_bench.jsonl

`media_path` trong JSONL có dạng `data/media/...` (hoặc `data\\media\\...` khi crawl trên Windows),
tính từ thư mục `--base`. Lỗi ở một video chỉ ghi vào dòng của bài đó, không dừng cả lượt chạy.
"""
import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

VIDEO_EXT = frozenset({".mp4", ".mov", ".webm", ".mkv"})


def media_file(base, media_path):
    return Path(base) / media_path.replace("\\", "/")


def summarize(records):
    ok = [r for r in records if r["status"] == "ok"]
    seconds = sorted(r["seconds"] for r in ok)
    audio = sum(r["audio_seconds"] for r in ok)
    return {
        "posts": len(records),
        "ok": len(ok),
        "errors": len(records) - len(ok),
        "empty_transcript": sum(1 for r in ok if not r["transcript_text"]),
        "mean_s": round(statistics.fmean(seconds), 3) if seconds else None,
        "p50_s": round(seconds[len(seconds) // 2], 3) if seconds else None,
        "p95_s": round(seconds[min(len(seconds) - 1, int(len(seconds) * 0.95))], 3) if seconds else None,
        "audio_s": round(audio, 1),
        # Thời gian xử lý / thời lượng audio; < 1 là nhanh hơn thời gian thực.
        "rtf": round(sum(seconds) / audio, 3) if audio else None,
    }


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--seed", type=int, default=363)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute-type", default="float16")
    args = ap.parse_args(argv)

    from ai.asr.transcribe import load, transcribe

    with args.input.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    videos = [r for r in rows if r.get("media_path")
              and media_file(args.base, r["media_path"]).suffix.lower() in VIDEO_EXT]
    sample = random.Random(args.seed).sample(videos, min(args.limit, len(videos)))
    print(f"{len(rows)} bài, {len(videos)} bài có video, chạy {len(sample)} bài")

    started = time.perf_counter()
    model = load(args.model, args.device, args.compute_type)
    print(f"nạp model {time.perf_counter() - started:.1f}s")

    records = []
    with args.out.open("w", encoding="utf-8") as out:
        for i, row in enumerate(sample, 1):
            path = media_file(args.base, row["media_path"])
            started = time.perf_counter()
            try:
                text, audio_seconds = transcribe(model, path)
                record = {"status": "ok", "error": None, "transcript_text": text, "audio_seconds": audio_seconds}
            # PyAV và CTranslate2 ném lỗi riêng của thư viện (file hỏng, video không có tiếng...).
            except Exception as exc:
                record = {"status": "error", "error": f"{type(exc).__name__}: {exc}",
                          "transcript_text": None, "audio_seconds": 0.0}
            record = {"post_id": row["post_id"], "media_path": row["media_path"],
                      "seconds": round(time.perf_counter() - started, 3), **record}
            records.append(record)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{i}/{len(sample)}] {record['seconds']:.2f}s {record['status']} {row['post_id']}")

    print(json.dumps(summarize(records), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
