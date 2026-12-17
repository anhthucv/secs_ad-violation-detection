"""Streaming and batch pipeline orchestration for Tiki API crawling."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .client import AccessBlocked, TikiAPIClient
from .schema import (
    CrawlRecord,
    ProductDetail,
    canonical_tiki_url,
    parse_tiki_url,
    utc_now,
)
from .scope import CrawlTarget, item_matches_target
from .storage import PipelineSink, write_json

LOG = logging.getLogger(__name__)


@dataclass
class CrawlConfig:
    """Configuration for a Tiki API crawl run or streaming generator."""

    max_products: int | None = 40
    per_target: int = 10
    pages: int = 2
    page_size: int = 40
    sort: str = "default"
    max_images: int = 1
    allow_title_only: bool = False
    strict_title_match: bool = False
    include_raw_payload: bool = True
    media_dir: Path | None = None
    artifact_root: Path | None = None
    relative_media_base: Path | None = None

    def __post_init__(self) -> None:
        if self.max_products is not None and self.max_products < 0:
            raise ValueError("max_products must be >= 0 (0 or None means unlimited)")
        if self.per_target < 0 or self.pages < 1 or not 1 <= self.page_size <= 48 or self.max_images < 0:
            raise ValueError("Invalid pagination, target, or image download limit")

    @property
    def max_products_limit(self) -> int | None:
        return None if not self.max_products else self.max_products


@dataclass
class CrawlReport:
    """Execution summary and diagnostics for pipeline monitoring."""

    started_at: str = field(default_factory=utc_now)
    finished_at: str | None = None
    saved: int = 0
    attempted: int = 0
    skipped_existing: int = 0
    rejected_irrelevant: list[dict[str, Any]] = field(default_factory=list)
    saved_by_domain: dict[str, int] = field(default_factory=dict)
    failures: list[dict[str, Any]] = field(default_factory=list)
    blocked: list[dict[str, Any]] = field(default_factory=list)

    @property
    def exit_code(self) -> int:
        if self.blocked:
            return 2
        if self.saved == 0 and self.skipped_existing == 0 and self.failures:
            return 1
        return 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "saved": self.saved,
            "attempted": self.attempted,
            "skipped_existing": self.skipped_existing,
            "saved_by_domain": self.saved_by_domain,
            "rejected_count": len(self.rejected_irrelevant),
            "rejected_irrelevant": self.rejected_irrelevant,
            "failures": self.failures,
            "blocked": self.blocked,
        }


def _candidate_ids(item: dict[str, Any]) -> tuple[str, str | None, str] | None:
    raw_id = item.get("id")
    if raw_id is None or not str(raw_id).isdigit():
        return None
    pid = str(raw_id)
    raw_spid = item.get("seller_product_id")
    spid = str(raw_spid) if raw_spid is not None and str(raw_spid).isdigit() else None
    if spid is None and isinstance(item.get("url_path"), str):
        try:
            _, parsed_spid, _ = parse_tiki_url("https://tiki.vn/" + item["url_path"].lstrip("/"))
            spid = parsed_spid
        except ValueError:
            pass
    return pid, spid, canonical_tiki_url(pid, spid)


class TikiPipelineCrawler:
    """Composable Tiki storefront API crawler usable as a stream or batch stage."""

    def __init__(self, client: TikiAPIClient | None = None) -> None:
        self.client = client or TikiAPIClient()

    def collect_product(
        self,
        url_or_id: str,
        *,
        product_category: str = "khac",
        domain: str | None = None,
        keyword: str | None = None,
        tiki_category_id: str | None = None,
        source_mode: str = "seed",
        config: CrawlConfig | None = None,
    ) -> CrawlRecord:
        """Fetch and normalize one Tiki product by URL, `id`, or `id.spid`."""
        cfg = config or CrawlConfig()
        pid, spid, _ = parse_tiki_url(url_or_id)
        payload = self.client.get_product_detail(pid, spid=spid)
        product = ProductDetail.from_api_payload(
            payload,
            expected_product_id=pid,
            requested_spid=spid,
        )
        if not product.description and not cfg.allow_title_only:
            raise ValueError("Missing product description; skipped (or enable allow_title_only)")

        download_dir = cfg.media_dir or (
            cfg.artifact_root / "tiki" / product.stable_id if cfg.artifact_root is not None else None
        )
        prefix = f"Tiki_{product.stable_id.replace('.', '_')}"
        media_paths: list[str] = []
        failed_images: list[str] = []
        if cfg.max_images > 0 and download_dir is not None and product.images:
            abs_paths, failed_images = self.client.download_images(
                product.images,
                download_dir,
                cfg.max_images,
                filename_prefix=prefix,
            )
            base = (cfg.relative_media_base or download_dir.parent).resolve()
            for abs_path in abs_paths:
                resolved = Path(abs_path).resolve()
                try:
                    media_paths.append(resolved.relative_to(base).as_posix())
                except ValueError:
                    media_paths.append(resolved.as_posix())

        return CrawlRecord(
            product=product,
            product_category=product_category,
            domain=domain,
            keyword=keyword,
            tiki_category_id=tiki_category_id,
            source_mode=source_mode,
            media_paths=media_paths,
            failed_image_urls=failed_images,
            raw_payload=payload if cfg.include_raw_payload else None,
        )

    def _discover_page(self, target: CrawlTarget, page: int, cfg: CrawlConfig) -> dict[str, Any]:
        if target.mode == "category":
            if not target.tiki_category_id:
                raise ValueError("Category target requires tiki_category_id")
            return self.client.list_category_blocks(
                target.tiki_category_id,
                url_key=target.url_key or "category",
                page=page,
                limit=cfg.page_size,
                sort=cfg.sort,
            )
        return self.client.search_products(
            keyword=target.keyword,
            category_id=target.tiki_category_id,
            page=page,
            limit=cfg.page_size,
            sort=cfg.sort,
        )

    def iter_records(
        self,
        targets: Sequence[CrawlTarget],
        *,
        config: CrawlConfig | None = None,
        seen_ids: set[str] | None = None,
        report: CrawlReport | None = None,
    ) -> Iterator[CrawlRecord]:
        """Yield `CrawlRecord` objects lazily for streaming or batch downstream pipelines."""
        cfg = config or CrawlConfig()
        rep = report if report is not None else CrawlReport()
        known_ids = set(seen_ids or ())
        attempted_ids: set[str] = set()
        max_total = cfg.max_products_limit
        yielded = 0

        def limit_reached() -> bool:
            return max_total is not None and yielded >= max_total

        for target in targets:
            if limit_reached():
                break

            if target.mode == "seed":
                if not target.seed_url:
                    continue
                try:
                    pid, spid, canonical = parse_tiki_url(target.seed_url)
                    post_id = f"tiki:{pid}.{spid}" if spid else f"tiki:{pid}"
                    if post_id in known_ids or post_id in attempted_ids:
                        rep.skipped_existing += 1
                        continue
                    attempted_ids.add(post_id)
                    rep.attempted += 1
                    record = self.collect_product(
                        canonical,
                        product_category=target.product_category,
                        domain=target.domain,
                        tiki_category_id=target.tiki_category_id,
                        source_mode="seed",
                        config=cfg,
                    )
                    if record.product.post_id in known_ids:
                        rep.skipped_existing += 1
                        continue
                    known_ids.add(record.product.post_id)
                    yielded += 1
                    yield record
                except AccessBlocked as exc:
                    LOG.error("Tiki access blocked on seed %s: %s", target.seed_url, exc)
                    rep.blocked.append({"url": target.seed_url, "error": str(exc)})
                    break
                except Exception as exc:  # noqa: BLE001
                    LOG.warning("Skipped seed %s: %s", target.seed_url, exc)
                    rep.failures.append({"url": target.seed_url, "error": str(exc)})
                continue

            saved_for_target = 0
            source_mode = "api_category" if target.mode == "category" else "api_search"
            LOG.info(
                "Discovering mode=%s domain=%s category=%s keyword=%r tiki_cat=%s",
                target.mode,
                target.domain or "unspecified",
                target.product_category,
                target.keyword,
                target.tiki_category_id,
            )

            for page in range(1, cfg.pages + 1):
                if limit_reached() or (cfg.per_target and saved_for_target >= cfg.per_target):
                    break
                try:
                    listing = self._discover_page(target, page, cfg)
                except AccessBlocked as exc:
                    LOG.error("Tiki access blocked during discovery: %s", exc)
                    rep.blocked.append({"target": target.keyword or target.tiki_category_id, "error": str(exc)})
                    rep.finished_at = utc_now()
                    return
                except Exception as exc:  # noqa: BLE001
                    LOG.warning("Discovery failed on page %s (%s): %s", page, target.keyword or target.tiki_category_id, exc)
                    rep.failures.append({"target": target.keyword or target.tiki_category_id, "page": page, "error": str(exc)})
                    break

                items = listing.get("data") or []
                if not isinstance(items, list) or not items:
                    break

                for item in items:
                    if limit_reached() or (cfg.per_target and saved_for_target >= cfg.per_target):
                        break
                    if not isinstance(item, dict):
                        continue
                    ids = _candidate_ids(item)
                    if ids is None:
                        continue
                    pid, spid, canonical = ids
                    post_id = f"tiki:{pid}.{spid}" if spid else f"tiki:{pid}"
                    if post_id in known_ids or post_id in attempted_ids:
                        rep.skipped_existing += 1
                        continue

                    if not item_matches_target(item, target, strict_title=cfg.strict_title_match):
                        rep.rejected_irrelevant.append({
                            "url": canonical,
                            "title": item.get("name"),
                            "primary_category_name": item.get("primary_category_name"),
                            "primary_category_path": item.get("primary_category_path"),
                            "keyword": target.keyword,
                            "domain": target.domain,
                        })
                        continue

                    attempted_ids.add(post_id)
                    rep.attempted += 1
                    try:
                        record = self.collect_product(
                            canonical,
                            product_category=target.product_category,
                            domain=target.domain,
                            keyword=target.keyword,
                            tiki_category_id=target.tiki_category_id,
                            source_mode=source_mode,
                            config=cfg,
                        )
                        if record.product.post_id in known_ids:
                            rep.skipped_existing += 1
                            continue
                        known_ids.add(record.product.post_id)
                        saved_for_target += 1
                        yielded += 1
                        yield record
                    except AccessBlocked as exc:
                        LOG.error("Tiki access blocked on product %s: %s", canonical, exc)
                        rep.blocked.append({"url": canonical, "error": str(exc)})
                        rep.finished_at = utc_now()
                        return
                    except Exception as exc:  # noqa: BLE001
                        LOG.warning("Skipped product %s: %s", canonical, exc)
                        rep.failures.append({"url": canonical, "error": str(exc)})

                paging = listing.get("paging") if isinstance(listing.get("paging"), dict) else {}
                last_page = paging.get("last_page")
                if isinstance(last_page, int) and page >= last_page:
                    break

        rep.finished_at = utc_now()

    def run(
        self,
        targets: Sequence[CrawlTarget],
        *,
        sink: PipelineSink,
        config: CrawlConfig | None = None,
        run_report_dir: Path | None = None,
    ) -> CrawlReport:
        """Execute a full batch crawl into `sink` and return a `CrawlReport`."""
        cfg = config or CrawlConfig()
        report = CrawlReport()
        seen = sink.seen_ids()
        try:
            for record in self.iter_records(targets, config=cfg, seen_ids=seen, report=report):
                if sink.write(record):
                    report.saved += 1
                    domain_key = record.domain or "unspecified"
                    report.saved_by_domain[domain_key] = report.saved_by_domain.get(domain_key, 0) + 1
                    LOG.info(
                        "Saved %s (%s/%s)",
                        record.product.post_id,
                        report.saved,
                        cfg.max_products_limit or "inf",
                    )
        finally:
            if report.finished_at is None:
                report.finished_at = utc_now()
            if report.exit_code == 0 and hasattr(sink, "ensure_file"):
                sink.ensure_file()
            if run_report_dir is not None:
                name = report.started_at.replace(":", "-") + ".json"
                write_json(run_report_dir / name, report.to_dict())
        return report
