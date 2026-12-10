"""CLI wrapper for Tiki API crawler matching repo and Airflow `--out <dir>` conventions.

Examples:
    python crawler/tiki.py --out data/tiki --domain all --mode search --max-products 40
    python crawler/tiki.py --out data/tiki --skip-media -- "viên uống xương khớp" "collagen"
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

_CRAWLER_DIR = Path(__file__).resolve().parent
if str(_CRAWLER_DIR) not in sys.path:
    sys.path.insert(0, str(_CRAWLER_DIR))

from tiki_crawler.client import TikiAPIClient  # noqa: E402
from tiki_crawler.pipeline import CrawlConfig, TikiPipelineCrawler  # noqa: E402
from tiki_crawler.scope import (  # noqa: E402
    DEFAULT_EXCLUDED_CATEGORY_IDS,
    DEFAULT_HEALTH_BEAUTY_CATEGORY_ID,
    DOMAINS,
    CrawlTarget,
    load_domain_targets,
)
from tiki_crawler.storage import JsonlSink  # noqa: E402

PACKAGE_DIR = _CRAWLER_DIR / "tiki_crawler"
LOG = logging.getLogger("crawler.tiki")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Crawl Tiki product listings into <out>/posts.jsonl and <out>/media/Tiki_*.jpg",
    )
    parser.add_argument(
        "keywords",
        nargs="*",
        help="Optional custom search keywords (if omitted, uses domains.json targets)",
    )
    parser.add_argument("-o", "--out", type=Path, default=Path("data/tiki"), help="Output directory")
    parser.add_argument("--skip-media", action="store_true", help="Do not download product images")
    parser.add_argument(
        "--domain",
        action="append",
        choices=(*DOMAINS, "all"),
        help="Research domain (default: all when no keywords are passed)",
    )
    parser.add_argument(
        "--mode",
        choices=("search", "category", "both"),
        default="search",
        help="Discovery mode for domains.json targets",
    )
    parser.add_argument("--max-products", type=int, default=40, help="Maximum NEW posts (0 = unlimited)")
    parser.add_argument("--per-target", type=int, default=10, help="Maximum new posts per target (0 = unlimited)")
    parser.add_argument("--pages", type=int, default=2, help="API pages per target")
    parser.add_argument("--max-images", type=int, default=1, help="Images to download per product")
    parser.add_argument("--delay", type=float, default=1.0, help="Minimum seconds between API requests")
    parser.add_argument("--jitter", type=float, default=0.35, help="Random jitter seconds added to delay")
    parser.add_argument("--timeout", type=float, default=20.0, help="HTTP timeout in seconds")
    parser.add_argument("--artifacts", action="store_true", help="Also write metadata.json and raw_payload.json")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved targets without sending API requests")
    return parser


def resolve_targets(args: argparse.Namespace) -> list[CrawlTarget]:
    if args.keywords:
        cleaned = [kw.strip() for kw in args.keywords]
        if any(not kw for kw in cleaned):
            raise ValueError("Search keywords must not be empty")
        domain_val = None
        if args.domain:
            if len(args.domain) != 1 or "all" in args.domain:
                raise ValueError("Custom keywords accept at most one specific --domain")
            domain_val = args.domain[0]
        return [
            CrawlTarget(
                mode="search",
                domain=domain_val,
                product_category="khac",
                keyword=kw,
                tiki_category_id=DEFAULT_HEALTH_BEAUTY_CATEGORY_ID,
                excluded_category_ids=DEFAULT_EXCLUDED_CATEGORY_IDS,
            )
            for kw in cleaned
        ]

    categories = json.loads((PACKAGE_DIR / "keywords.json").read_text(encoding="utf-8-sig"))
    domains = args.domain or ["all"]
    return load_domain_targets(
        PACKAGE_DIR / "domains.json",
        domains,
        categories,
        mode=args.mode,
    )


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        if (
            args.max_products < 0
            or args.per_target < 0
            or args.pages < 1
            or args.max_images < 0
            or not all(math.isfinite(v) and v >= 0 for v in (args.delay, args.jitter))
            or not math.isfinite(args.timeout)
            or args.timeout <= 0
        ):
            raise ValueError("Invalid crawl limits or timing arguments")
        targets = resolve_targets(args)
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
        return 2

    if args.dry_run:
        for target in targets:
            LOG.info(
                "mode=%s domain=%s category=%s tiki_cat=%s target=%s",
                target.mode,
                target.domain or "unspecified",
                target.product_category,
                target.tiki_category_id or "-",
                target.keyword or target.url_key or target.tiki_category_id,
            )
        LOG.info("Planned %s targets; max_products=%s", len(targets), args.max_products or "unlimited")
        return 0

    out_dir = args.out
    posts_file = out_dir / "posts.jsonl"
    media_dir = out_dir / "media"
    artifact_root = (out_dir / "posts_artifacts") if args.artifacts else None

    config = CrawlConfig(
        max_products=args.max_products,
        per_target=args.per_target,
        pages=args.pages,
        max_images=0 if args.skip_media else args.max_images,
        include_raw_payload=args.artifacts,
        media_dir=media_dir,
        artifact_root=artifact_root,
        relative_media_base=out_dir.resolve(),
    )
    client = TikiAPIClient(delay=args.delay, jitter=args.jitter, timeout=args.timeout)
    crawler = TikiPipelineCrawler(client)
    sink = JsonlSink(
        posts_file,
        artifact_root=artifact_root,
        write_artifacts=args.artifacts,
        save_raw_payload=args.artifacts,
    )
    report_dir = (artifact_root / "runs") if artifact_root is not None else None
    report = crawler.run(targets, sink=sink, config=config, run_report_dir=report_dir)
    LOG.info(
        "Finished Tiki crawl: saved=%s attempted=%s skipped_existing=%s rejected=%s failures=%s blocked=%s",
        report.saved,
        report.attempted,
        report.skipped_existing,
        len(report.rejected_irrelevant),
        len(report.failures),
        len(report.blocked),
    )
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
