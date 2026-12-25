"""Flatten and rename legacy Tiki media into pipeline-standard names for MinIO (T09).

Legacy Tiki crawler runs stored images in nested directories:
    <src>/<product_id>.<spid>/image_01.<ext>

`dataset/scripts/5_upload_media.py` only uploads flat files and keys each object
in `s3://posts-media/` by its basename (`adapter/post_event.py`). This script
materializes a flat directory of uniquely named files:
    <out-media>/Tiki_<product_id>_<spid>_01.<ext>

and optionally updates `media_path` (plus `metadata.local_media_paths`) in cleaned
Tiki JSONL files atomically so `1_check_data.py` and downstream Replay/Spark jobs
match the flattened files. Original files in `--src` are never modified or deleted.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

IMAGE_EXT = frozenset({".jpg", ".jpeg", ".png", ".webp", ".gif"})
NON_MEDIA_EXT = frozenset({".json"})
_IMAGE_STEM_RE = re.compile(r"^image_(\d+)$", re.IGNORECASE)


def build_flat_filename(stable_id: str, src_name: str, fallback_index: int = 1) -> str:
    """Map a legacy Tiki artifact filename to `Tiki_<pid>_<spid>_<NN>.<ext>`."""
    safe_id = stable_id.strip().replace(".", "_")
    src_path = Path(src_name)
    ext = src_path.suffix.lower()
    stem = src_path.stem

    match = _IMAGE_STEM_RE.match(stem)
    if match:
        return f"Tiki_{safe_id}_{int(match.group(1)):02d}{ext}"
    if stem.startswith(f"Tiki_{safe_id}_"):
        return f"{stem}{ext}"
    return f"Tiki_{safe_id}_{fallback_index:02d}{ext}"


def _join_prefix(prefix: str, filename: str) -> str:
    norm = prefix.replace("\\", "/").strip().rstrip("/")
    return f"{norm}/{filename}" if norm else filename


def _extract_stable_id(row: dict[str, Any]) -> str | None:
    post_id = row.get("post_id")
    if isinstance(post_id, str) and post_id.startswith("tiki:"):
        value = post_id.split(":", 1)[1].strip()
        if value:
            return value
    src_id = row.get("source_post_id")
    if isinstance(src_id, str) and src_id.strip():
        return src_id.strip()
    meta = row.get("metadata")
    if isinstance(meta, dict):
        stable_id = meta.get("stable_id")
        if isinstance(stable_id, str) and stable_id.strip():
            return stable_id.strip()
    return None


def _collect_dir_images(product_dir: Path, all_images: bool) -> tuple[list[tuple[Path, str]], dict[str, Any]]:
    """Collect valid non-empty supported images from one `<stable_id>` directory."""
    stable_id = product_dir.name
    candidates: list[tuple[int, int, str, Path]] = []
    zero_byte: list[str] = []
    unsupported_files: list[str] = []

    for entry in sorted(product_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_file():
            continue
        ext = entry.suffix.lower()
        if ext in NON_MEDIA_EXT:
            continue
        if ext not in IMAGE_EXT:
            unsupported_files.append(entry.name)
            continue
        if entry.stat().st_size == 0:
            zero_byte.append(entry.name)
            continue

        match = _IMAGE_STEM_RE.match(entry.stem)
        if match:
            candidates.append((0, int(match.group(1)), entry.name, entry))
        else:
            candidates.append((1, 0, entry.name, entry))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    selected = candidates if all_images else candidates[:1]
    mapped = [
        (src_path, build_flat_filename(stable_id, src_path.name, idx))
        for idx, (_, _, _, src_path) in enumerate(selected, start=1)
    ]
    return mapped, {
        "zero_byte": zero_byte,
        "unsupported_files": unsupported_files,
        "extra_skipped": max(0, len(candidates) - len(selected)),
    }


def _is_up_to_date(dst: Path, src_resolved: Path, mode: str) -> bool:
    if dst.is_symlink():
        try:
            return dst.resolve() == src_resolved
        except OSError:
            return False
    if dst.is_file() and mode != "symlink":
        return dst.stat().st_size == src_resolved.stat().st_size
    return False


def _materialize_file(src_file: Path, dst: Path, mode: str) -> tuple[str, str]:
    """Create a symlink or copy at `dst` idempotently. Returns (action, next_mode)."""
    src_resolved = src_file.resolve()
    if dst.exists() or dst.is_symlink():
        if _is_up_to_date(dst, src_resolved, mode):
            return "skipped_existing", mode
        dst.unlink()

    if mode == "symlink":
        os.symlink(src_resolved, dst)
        return "symlinked", mode
    if mode == "copy":
        shutil.copy2(src_resolved, dst)
        return "copied", mode

    try:
        os.symlink(src_resolved, dst)
        return "symlinked", "auto"
    except OSError:
        shutil.copy2(src_resolved, dst)
        return "copied_fallback", "copy"


def prepare_tiki_media(
    src_dir: Path,
    out_media: Path,
    *,
    mode: str = "auto",
    all_images: bool = False,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Flatten & rename Tiki images from `src_dir` into `out_media`.

    Returns `(mapping, stats)` where `mapping` maps `stable_id -> [flat_filename, ...]`.
    """
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")
    if mode not in {"auto", "symlink", "copy"}:
        raise ValueError(f"Unsupported mode: {mode}")

    out_media.mkdir(parents=True, exist_ok=True)
    effective_mode = mode
    mapping: dict[str, list[str]] = {}
    stats: dict[str, Any] = {
        "src_dir": str(src_dir),
        "out_media": str(out_media),
        "requested_mode": mode,
        "symlink_fallback_to_copy": False,
        "scanned_dirs": 0,
        "dirs_with_images": 0,
        "dirs_without_images": 0,
        "selected_images": 0,
        "created": 0,
        "symlinked": 0,
        "copied": 0,
        "skipped_existing": 0,
        "extra_images_skipped": 0,
        "zero_byte_skipped": [],
        "unsupported_files_skipped": [],
        "ext_counts": {},
    }

    for product_dir in sorted(src_dir.iterdir(), key=lambda p: p.name):
        if not product_dir.is_dir():
            continue
        stats["scanned_dirs"] += 1
        mapped, dir_diag = _collect_dir_images(product_dir, all_images=all_images)
        stats["extra_images_skipped"] += dir_diag["extra_skipped"]
        for name in dir_diag["zero_byte"]:
            stats["zero_byte_skipped"].append(f"{product_dir.name}/{name}")
        for name in dir_diag["unsupported_files"]:
            stats["unsupported_files_skipped"].append(f"{product_dir.name}/{name}")

        if not mapped:
            stats["dirs_without_images"] += 1
            continue

        stats["dirs_with_images"] += 1
        flat_names: list[str] = []
        for src_file, flat_name in mapped:
            dst = out_media / flat_name
            action, next_mode = _materialize_file(src_file, dst, effective_mode)
            if action == "copied_fallback":
                stats["symlink_fallback_to_copy"] = True
                stats["copied"] += 1
                stats["created"] += 1
            elif action == "symlinked":
                stats["symlinked"] += 1
                stats["created"] += 1
            elif action == "copied":
                stats["copied"] += 1
                stats["created"] += 1
            else:
                stats["skipped_existing"] += 1
            effective_mode = next_mode

            ext = dst.suffix.lower()
            stats["ext_counts"][ext] = stats["ext_counts"].get(ext, 0) + 1
            stats["selected_images"] += 1
            flat_names.append(flat_name)

        mapping[product_dir.name] = flat_names

    stats["effective_mode"] = "copy" if stats["symlink_fallback_to_copy"] else effective_mode
    return mapping, stats


def update_jsonl_media_paths(
    jsonl_path: Path,
    mapping: dict[str, list[str]],
    *,
    path_prefix: str = "media",
) -> dict[str, Any]:
    """Atomically update `media_path` and `metadata.local_media_paths` in a JSONL file."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")

    stats: dict[str, Any] = {
        "jsonl": str(jsonl_path),
        "total_rows": 0,
        "updated_rows": 0,
        "null_media_rows": 0,
        "missing_in_src": [],
    }

    tmp_path = jsonl_path.with_name(f"{jsonl_path.name}.tmp")
    with jsonl_path.open("r", encoding="utf-8-sig") as fin, tmp_path.open("w", encoding="utf-8") as fout:
        for line_no, raw_line in enumerate(fin, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                tmp_path.unlink(missing_ok=True)
                raise ValueError(f"{jsonl_path}:{line_no}: invalid JSON ({exc})") from exc

            stats["total_rows"] += 1
            stable_id = _extract_stable_id(row)
            flat_names = mapping.get(stable_id) if stable_id else None

            if flat_names:
                new_paths = [_join_prefix(path_prefix, name) for name in flat_names]
                row["media_path"] = new_paths[0]
                meta = row.get("metadata")
                if isinstance(meta, dict) and "local_media_paths" in meta:
                    meta["local_media_paths"] = new_paths
                stats["updated_rows"] += 1
            else:
                cur_media = row.get("media_path")
                if cur_media in (None, "", "None"):
                    row["media_path"] = None
                    stats["null_media_rows"] += 1
                else:
                    stats["missing_in_src"].append(row.get("post_id") or f"line:{line_no}")

            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    os.replace(tmp_path, jsonl_path)
    return stats


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Flatten & rename legacy Tiki media into Tiki_<pid>_<spid>_01.<ext> and sync JSONL media_path.",
    )
    ap.add_argument("--src", required=True, type=Path, help="Source folder containing <stable_id>/image_01.<ext>")
    ap.add_argument("--out-media", required=True, type=Path, help="Flat output folder for renamed Tiki images")
    ap.add_argument(
        "--jsonl",
        action="append",
        default=[],
        type=Path,
        help="Tiki JSONL file to update atomically in-place (repeatable)",
    )
    ap.add_argument(
        "--mode",
        choices=["auto", "symlink", "copy"],
        default="auto",
        help="Materialization mode (default: auto -> symlink, fallback to copy on OS error)",
    )
    ap.add_argument(
        "--path-prefix",
        default="media",
        help="Relative POSIX prefix written into JSONL media_path (default: media)",
    )
    ap.add_argument(
        "--all-images",
        action="store_true",
        help="Include all supported images per product folder instead of primary image only",
    )
    ap.add_argument("--report", type=Path, help="Optional output path for JSON summary report")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    mapping, media_stats = prepare_tiki_media(
        args.src,
        args.out_media,
        mode=args.mode,
        all_images=args.all_images,
    )
    jsonl_reports = [
        update_jsonl_media_paths(jsonl_path, mapping, path_prefix=args.path_prefix)
        for jsonl_path in args.jsonl
    ]

    summary = {"media": media_stats, "jsonl": jsonl_reports}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"Tiki media flattened ({media_stats['effective_mode']}): "
        f"{media_stats['selected_images']} files across {media_stats['scanned_dirs']} dirs "
        f"(created={media_stats['created']}, skipped_existing={media_stats['skipped_existing']}, "
        f"no_image_dirs={media_stats['dirs_without_images']}, ext={media_stats['ext_counts']})"
    )
    if media_stats["symlink_fallback_to_copy"]:
        print("Note: symlink not permitted in current environment; fell back to copy.")
    for jr in jsonl_reports:
        print(
            f"JSONL updated: {jr['jsonl']} | total={jr['total_rows']} | "
            f"updated={jr['updated_rows']} | null={jr['null_media_rows']} | "
            f"missing_in_src={len(jr['missing_in_src'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
