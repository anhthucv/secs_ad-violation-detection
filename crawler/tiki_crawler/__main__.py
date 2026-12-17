"""CLI entry point: python -m crawler.tiki_crawler."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

from .client import TikiAPIClient
from .pipeline import CrawlConfig, TikiPipelineCrawler
from .schema import parse_tiki_url
from .scope import (
    DEFAULT_EXCLUDED_CATEGORY_IDS,
    DEFAULT_HEALTH_BEAUTY_CATEGORY_ID,
    DOMAINS,
    CrawlTarget,
    load_domain_targets,
    load_keyword_targets,
)
from .storage import JsonlSink, StdoutSink

PACKAGE_DIR = Path(__file__).resolve().parent
LOG = logging.getLogger("crawler.tiki")


def build_parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        prog="crawler.tiki_crawler",
        description="Collect Tiki product listings via public storefront APIs into posts.jsonl or pipeline streams",
    )
    sub = cli.add_subparsers(dest="command", required=True)

    crawl_cmd = sub.add_parser("crawl", help="Collect Tiki products across research domains or categories")
    crawl_cmd.add_argument("--config", type=Path, default=PACKAGE_DIR / "keywords.json")
    crawl_cmd.add_argument("--domain-config", type=Path, default=PACKAGE_DIR / "domains.json")
    crawl_cmd.add_argument(
        "--domain",
        action="append",
        choices=(*DOMAINS, "all"),
        help="Research domain; repeat to select several, or use all",
    )
    crawl_cmd.add_argument(
        "--mode",
        choices=("search", "category", "both"),
        default="search",
        help="Discovery mode for domains: keyword search, Tiki category browsing, or both",
    )
    crawl_cmd.add_argument("--category", action="append", help="Functional product_category key")
    crawl_cmd.add_argument("--keyword", action="append", help="Custom search keyword; requires one --category")
    crawl_cmd.add_argument(
        "--tiki-category",
        action="append",
        help="Custom Tiki numeric category ID to browse directly (e.g. 71074, 2322)",
    )
    crawl_cmd.add_argument("--seeds", type=Path, help="JSON list of {url, product_category, domain?}")
    crawl_cmd.add_argument(
        "-o",
        "--out",
        type=Path,
        help="Output directory (writes <out>/posts.jsonl and <out>/media/); overrides --output",
    )
    crawl_cmd.add_argument("--output", type=Path, default=Path("data") / "tiki" / "posts.jsonl")
    crawl_cmd.add_argument(
        "--pipeline-jsonl",
        type=Path,
        help="Optional NDJSON output path for rich metadata events (offline analysis only, NOT for posts.raw)",
    )
    crawl_cmd.add_argument(
        "--stdout",
        action="store_true",
        help="Emit NDJSON records to stdout for shell/Kafka pipe embedding instead of writing --output",
    )
    crawl_cmd.add_argument(
        "--event-stream",
        action="store_true",
        help="With --stdout, emit rich metadata events instead of flat posts",
    )
    crawl_cmd.add_argument("--no-artifacts", action="store_true", help="Do not write per-product artifact folders")
    crawl_cmd.add_argument("--skip-media", action="store_true", help="Do not download product images")
    crawl_cmd.add_argument(
        "--max-products",
        type=int,
        default=40,
        help="Maximum NEW posts to collect (0 = unlimited up to pages/per-target)",
    )
    crawl_cmd.add_argument(
        "--per-target",
        "--per-keyword",
        dest="per_target",
        type=int,
        default=10,
        help="Maximum new posts per target query/category (0 = unlimited)",
    )
    crawl_cmd.add_argument("--pages", type=int, default=2, help="API pages per target")
    crawl_cmd.add_argument("--limit", type=int, default=40, help="Items per API page (1-48)")
    crawl_cmd.add_argument(
        "--sort",
        choices=("default", "top_seller", "newest", "price,asc", "price,desc"),
        default="default",
    )
    crawl_cmd.add_argument("--delay", type=float, default=1.0, help="Minimum seconds between API requests")
    crawl_cmd.add_argument("--jitter", type=float, default=0.35, help="Random jitter seconds added to delay")
    crawl_cmd.add_argument("--timeout", type=float, default=20.0, help="HTTP timeout in seconds")
    crawl_cmd.add_argument("--max-retries", type=int, default=2, help="Retries on transient network/5xx errors")
    crawl_cmd.add_argument("--max-images", type=int, default=1, help="Images to download per product (0 = none)")
    crawl_cmd.add_argument("--allow-title-only", action="store_true", help="Include listings without description text")
    crawl_cmd.add_argument("--strict-title-match", action="store_true", help="Require all non-stopword query tokens in title")
    crawl_cmd.add_argument("--guest-token", help="Optional x-guest-token header if needed")
    crawl_cmd.add_argument("--dry-run", action="store_true", help="Print resolved targets without sending API requests")

    inspect_cmd = sub.add_parser("inspect", help="Fetch and print one Tiki product in posts.jsonl or pipeline format")
    inspect_cmd.add_argument("target", help="Tiki product URL, API URL, product_id, or id.spid")
    inspect_cmd.add_argument("--product-category", default="khac")
    inspect_cmd.add_argument("--domain", choices=DOMAINS)
    inspect_cmd.add_argument("--event", action="store_true", help="Print rich metadata event instead of flat post")
    inspect_cmd.add_argument("--allow-title-only", action="store_true")
    inspect_cmd.add_argument("--guest-token")
    inspect_cmd.add_argument("--timeout", type=float, default=20.0)
    return cli


def _load_categories(path: Path) -> dict[str, list[str]]:
    categories = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(categories, dict) or not categories or any(
        not isinstance(words, list)
        or not words
        or any(not isinstance(word, str) or not word.strip() for word in words)
        for words in categories.values()
    ):
        raise ValueError("Keyword config must map category keys to non-empty lists of search strings")
    return categories


def load_targets(args: argparse.Namespace, categories: dict[str, list[str]]) -> list[CrawlTarget]:
    if args.seeds and (args.domain or args.category or args.keyword or args.tiki_category):
        raise ValueError("Use --seeds separately from --domain/--category/--keyword/--tiki-category")

    if args.seeds:
        rows = json.loads(args.seeds.read_text(encoding="utf-8-sig"))
        if not isinstance(rows, list) or not rows:
            raise ValueError("The seeds file must contain a non-empty JSON list")
        targets: list[CrawlTarget] = []
        for row in rows:
            if not isinstance(row, dict):
                raise TypeError("Each seed must be an object with url and product_category")
            _, _, canonical = parse_tiki_url(row.get("url", ""))
            category = row.get("product_category")
            if category not in categories:
                raise ValueError(f"Unknown seed category: {category}")
            domain = row.get("domain")
            if domain is not None and domain not in DOMAINS:
                raise ValueError(f"Unknown seed domain: {domain}")
            targets.append(
                CrawlTarget(
                    mode="seed",
                    product_category=category,
                    domain=domain,
                    seed_url=canonical,
                )
            )
        return targets

    selected_cats = args.category or list(categories)
    unknown_cats = set(selected_cats) - set(categories)
    if unknown_cats:
        raise ValueError(f"Unknown categories: {sorted(unknown_cats)}")

    if args.tiki_category:
        if args.keyword:
            raise ValueError("Use --tiki-category separately from --keyword")
        cat_label = selected_cats[0] if args.category and len(selected_cats) == 1 else "khac"
        if args.category and len(selected_cats) != 1:
            raise ValueError("--tiki-category with --category requires exactly one --category")
        domain_val = None
        if args.domain:
            if len(args.domain) != 1 or "all" in args.domain:
                raise ValueError("--tiki-category accepts at most one specific --domain")
            domain_val = args.domain[0]
        targets = []
        for tiki_cat in args.tiki_category:
            if not str(tiki_cat).strip().isdigit():
                raise ValueError(f"Invalid numeric --tiki-category: {tiki_cat}")
            targets.append(
                CrawlTarget(
                    mode="category",
                    product_category=cat_label,
                    domain=domain_val,
                    tiki_category_id=str(tiki_cat).strip(),
                    excluded_category_ids=DEFAULT_EXCLUDED_CATEGORY_IDS,
                )
            )
        return targets

    if args.keyword and len(selected_cats) != 1:
        raise ValueError("--keyword requires exactly one --category")

    if args.domain:
        domains = list(DOMAINS) if "all" in args.domain else list(dict.fromkeys(args.domain))
        if args.keyword:
            if len(domains) != 1:
                raise ValueError("Custom --keyword requires exactly one --domain")
            return [
                CrawlTarget(
                    mode="search",
                    domain=domains[0],
                    product_category=selected_cats[0],
                    keyword=word.strip(),
                    tiki_category_id=DEFAULT_HEALTH_BEAUTY_CATEGORY_ID,
                    excluded_category_ids=DEFAULT_EXCLUDED_CATEGORY_IDS,
                )
                for word in args.keyword
            ]
        return load_domain_targets(
            args.domain_config,
            domains,
            categories,
            mode=args.mode,
            category_filter=args.category,
        )

    return load_keyword_targets(categories, args.category, args.keyword)


def _run_crawl(args: argparse.Namespace) -> int:
    if (
        args.max_products < 0
        or args.per_target < 0
        or args.pages < 1
        or not 1 <= args.limit <= 48
        or args.max_images < 0
        or not all(math.isfinite(v) and v >= 0 for v in (args.delay, args.jitter))
        or not math.isfinite(args.timeout)
        or args.timeout <= 0
        or args.max_retries < 0
    ):
        raise ValueError("Invalid crawl limits or timing arguments")

    output_path = (args.out / "posts.jsonl") if args.out is not None else args.output
    categories = _load_categories(args.config)
    targets = load_targets(args, categories)

    if args.dry_run:
        for target in targets:
            LOG.info(
                "mode=%s domain=%s category=%s tiki_cat=%s target=%s",
                target.mode,
                target.domain or "unspecified",
                target.product_category,
                target.tiki_category_id or "-",
                target.seed_url or target.keyword or target.url_key or target.tiki_category_id,
            )
        LOG.info(
            "Planned %s targets; max_products=%s",
            len(targets),
            args.max_products or "unlimited",
        )
        return 0

    write_artifacts = not args.no_artifacts and not args.stdout
    artifact_root = (
        output_path.parent / f"{output_path.stem}_artifacts"
        if write_artifacts
        else None
    )
    media_dir = None if args.stdout else (output_path.parent / "media")
    effective_max_images = 0 if (args.skip_media or args.stdout) else args.max_images
    config = CrawlConfig(
        max_products=args.max_products,
        per_target=args.per_target,
        pages=args.pages,
        page_size=args.limit,
        sort=args.sort,
        max_images=effective_max_images,
        allow_title_only=args.allow_title_only,
        strict_title_match=args.strict_title_match,
        include_raw_payload=write_artifacts,
        media_dir=media_dir,
        artifact_root=artifact_root,
        relative_media_base=output_path.parent.resolve() if media_dir is not None else None,
    )

    client = TikiAPIClient(
        delay=args.delay,
        jitter=args.jitter,
        timeout=args.timeout,
        max_retries=args.max_retries,
        guest_token=args.guest_token,
    )
    crawler = TikiPipelineCrawler(client)

    if args.stdout:
        sink: Any = StdoutSink(event_mode=args.event_stream)
        report_dir = None
    else:
        sink = JsonlSink(
            output_path,
            artifact_root=artifact_root,
            pipeline_output=args.pipeline_jsonl,
            write_artifacts=write_artifacts,
            save_raw_payload=write_artifacts,
        )
        report_dir = (artifact_root / "runs") if artifact_root is not None else None

    report = crawler.run(targets, sink=sink, config=config, run_report_dir=report_dir)
    LOG.info(
        "Finished: saved=%s attempted=%s skipped_existing=%s rejected=%s failures=%s blocked=%s",
        report.saved,
        report.attempted,
        report.skipped_existing,
        len(report.rejected_irrelevant),
        len(report.failures),
        len(report.blocked),
    )
    return report.exit_code


def _run_inspect(args: argparse.Namespace) -> int:
    client = TikiAPIClient(delay=0.0, jitter=0.0, timeout=args.timeout, guest_token=args.guest_token)
    crawler = TikiPipelineCrawler(client)
    cfg = CrawlConfig(max_images=0, allow_title_only=args.allow_title_only, include_raw_payload=False)
    record = crawler.collect_product(
        args.target,
        product_category=args.product_category,
        domain=args.domain,
        source_mode="inspect",
        config=cfg,
    )
    output = record.to_pipeline_event() if args.event else record.to_post()
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cli = build_parser()
    args = cli.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.command == "inspect":
            return _run_inspect(args)
        return _run_crawl(args)
    except KeyboardInterrupt:
        LOG.warning("Interrupted; completed records are preserved")
        return 130
    except (ValueError, TypeError, OSError) as exc:
        cli.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
