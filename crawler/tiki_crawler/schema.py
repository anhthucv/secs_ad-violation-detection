"""Tiki API payload parsing and schema mapping compatible with Kafka, Spark, and Data Adapter v0.2.0."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, urlsplit

POST_FIELDS: tuple[str, ...] = (
    "post_id",
    "platform",
    "post_date",
    "post_text",
    "media_path",
    "post_url",
    "comments",
    "likes",
    "shares",
    "product_category",
    "claim_text",
    "claim_type",
    "evidence_url",
    "evidence_excerpt",
    "label",
    "annotator",
    "annotation_reason",
    "review_status",
)

_TIKI_FOOTER_RE = re.compile(
    r"Giá sản phẩm trên Tiki đã bao gồm thuế theo luật hiện hành\..*?(?:1 triệu đồng\)?\.+|(?=\n|$))",
    re.IGNORECASE | re.DOTALL,
)


def _strip_surrogates(text: str) -> str:
    return text.encode("utf-8", "ignore").decode("utf-8")


class _HTMLContentParser(HTMLParser):
    """Extract readable plain text and embedded image URLs from Tiki HTML descriptions."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.images: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag in {"script", "style"}:
            self.hidden += 1
        if tag in {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")
        if tag == "img" and not self.hidden:
            src = attr_map.get("data-src") or attr_map.get("src") or ""
            if src:
                self.images.append(src)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"}:
            self.hidden = max(0, self.hidden - 1)
        if tag in {"p", "div", "li", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)


def strip_tiki_footer(text: str) -> str:
    """Remove Tiki's site-wide tax notice from product descriptions."""
    if not text:
        return ""
    cleaned = _TIKI_FOOTER_RE.sub("", text)
    return _strip_surrogates(
        "\n".join(line for raw in cleaned.splitlines() if (line := " ".join(raw.split())))
    )


def clean_text(value: Any, *, remove_tiki_footer: bool = True) -> str:
    if not isinstance(value, str):
        return ""
    parser = _HTMLContentParser()
    parser.feed(value)
    text = _strip_surrogates(
        "\n".join(
            line
            for raw in unescape("".join(parser.parts)).splitlines()
            if (line := " ".join(raw.split()))
        )
    )
    return strip_tiki_footer(text) if remove_tiki_footer else text


def extract_html_image_urls(value: Any) -> list[str]:
    if not isinstance(value, str) or not value:
        return []
    parser = _HTMLContentParser()
    parser.feed(value)
    return normalize_urls(parser.images)


def normalize_urls(value: Any) -> list[str]:
    result: list[str] = []
    entries = value if isinstance(value, list) else [value]
    for entry in entries:
        if isinstance(entry, dict):
            entry = entry.get("base_url") or entry.get("large_url") or entry.get("url") or entry.get("contentUrl")
        if not isinstance(entry, str):
            continue
        candidate = entry.strip()
        if not candidate:
            continue
        if candidate.startswith("//"):
            candidate = "https:" + candidate
        parsed = urlsplit(candidate)
        if parsed.scheme in {"http", "https"} and parsed.netloc:
            result.append(candidate)
    return list(dict.fromkeys(result))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def iso_date(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        if isinstance(value, (int, float)):
            dt = datetime.fromtimestamp(value, timezone.utc)
        else:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            # Do not guess a timezone when the marketplace omits it.
            if dt.tzinfo is None:
                return None
        return dt.astimezone(timezone.utc).isoformat()
    except (ValueError, TypeError, OverflowError, OSError):
        return None


def parse_tiki_url(value: str) -> tuple[str, str | None, str]:
    """Parse a Tiki product URL, API URL, or stable ID into `(product_id, spid, canonical_url)`."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a non-empty Tiki product URL or ID")
    raw = value.strip()

    # Accept bare IDs like "275286435", "275286435.275286436", or "tiki:275286435.275286436".
    bare = raw.removeprefix("tiki:")
    if re.fullmatch(r"\d+(?:\.\d+)?", bare):
        parts = bare.split(".")
        pid = parts[0]
        spid = parts[1] if len(parts) == 2 else None
        suffix = f"?spid={spid}" if spid else ""
        return pid, spid, f"https://tiki.vn/product-p{pid}.html{suffix}"

    parsed = urlsplit(raw)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password:
        raise ValueError(f"Expected a public HTTP(S) Tiki URL: {value}")
    if host not in {"tiki.vn", "www.tiki.vn", "api.tiki.vn"}:
        raise ValueError(f"Unsupported host for Tiki crawler: {value}")

    query_spid = parse_qs(parsed.query).get("spid", [""])[0].strip()
    spid = query_spid if query_spid.isdigit() else None

    match = re.search(r"-p(\d+)\.html$", parsed.path)
    if not match:
        match = re.fullmatch(r"/api/v2/products/(\d+)/?", parsed.path)
    if not match:
        raise ValueError(f"Unsupported Tiki product URL format: {value}")

    pid = match.group(1)
    suffix = f"?spid={spid}" if spid else ""
    return pid, spid, f"https://tiki.vn/product-p{pid}.html{suffix}"


def canonical_tiki_url(product_id: str, spid: str | None = None) -> str:
    suffix = f"?spid={spid}" if spid else ""
    return f"https://tiki.vn/product-p{product_id}.html{suffix}"


def _extract_quantity_sold(payload: dict[str, Any]) -> int | None:
    qty = payload.get("all_time_quantity_sold")
    if isinstance(qty, int):
        return qty
    sold_obj = payload.get("quantity_sold")
    if isinstance(sold_obj, dict) and isinstance(sold_obj.get("value"), int):
        return sold_obj["value"]
    return None


@dataclass
class ProductDetail:
    product_id: str
    spid: str | None
    url: str
    title: str
    description: str = ""
    short_description: str = ""
    gallery_images: list[str] = field(default_factory=list)
    description_images: list[str] = field(default_factory=list)
    videos: list[str] = field(default_factory=list)
    published_at: str | None = None
    price: int | float | None = None
    original_price: int | float | None = None
    discount_rate: int | float | None = None
    rating_average: float | None = None
    review_count: int | None = None
    favourite_count: int | None = None
    quantity_sold: int | None = None
    sku: str | None = None
    slug_url: str | None = None
    brand: dict[str, Any] | str | None = None
    seller: dict[str, Any] | None = None
    specifications: list[dict[str, Any]] = field(default_factory=list)
    categories: dict[str, Any] | None = None
    breadcrumbs: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def stable_id(self) -> str:
        return f"{self.product_id}.{self.spid}" if self.spid else self.product_id

    @property
    def post_id(self) -> str:
        return f"tiki:{self.stable_id}"

    @property
    def images(self) -> list[str]:
        return list(dict.fromkeys([*self.gallery_images, *self.description_images]))

    @classmethod
    def from_api_payload(
        cls,
        payload: dict[str, Any],
        *,
        expected_product_id: str | None = None,
        requested_spid: str | None = None,
    ) -> ProductDetail:
        if not isinstance(payload, dict):
            raise TypeError("Product payload must be a JSON object")

        raw_id = payload.get("id")
        if raw_id is None or not str(raw_id).isdigit():
            raise ValueError("Missing numeric product id in Tiki API response")
        product_id = str(raw_id)
        if expected_product_id and product_id != str(expected_product_id):
            raise ValueError(f"Mismatched product id: expected {expected_product_id}, got {product_id}")

        current_seller = payload.get("current_seller") if isinstance(payload.get("current_seller"), dict) else None
        seller_pid = current_seller.get("product_id") if current_seller else None
        resolved_spid = requested_spid
        if not resolved_spid and seller_pid is not None and str(seller_pid).isdigit():
            resolved_spid = str(seller_pid)

        title = clean_text(payload.get("name"), remove_tiki_footer=False)
        if not title:
            raise ValueError(f"Missing product name in Tiki response for product {product_id}")

        raw_description = payload.get("description") or ""
        description = clean_text(raw_description, remove_tiki_footer=True)
        short_description = clean_text(payload.get("short_description"), remove_tiki_footer=True)
        description_images = extract_html_image_urls(raw_description)
        gallery_images = normalize_urls(payload.get("images", []))
        if not gallery_images and payload.get("thumbnail_url"):
            gallery_images = normalize_urls([payload.get("thumbnail_url")])

        warnings: list[str] = []
        if not description and short_description:
            description = short_description
            warnings.append("used_short_description_fallback")
        elif not description:
            warnings.append("missing_description_text")
        if description_images:
            warnings.append("has_description_images")

        videos = normalize_urls(payload.get("videos") or payload.get("video_url") or [])
        url_path = payload.get("url_path")
        slug_url = f"https://tiki.vn/{url_path.lstrip('/')}" if isinstance(url_path, str) and url_path.strip() else None

        published_at = iso_date(payload.get("date_created")) or iso_date(payload.get("created_at"))
        specs = payload.get("specifications")
        specifications = specs if isinstance(specs, list) else []
        crumbs = payload.get("breadcrumbs")
        breadcrumbs = crumbs if isinstance(crumbs, list) else []
        categories = payload.get("categories") if isinstance(payload.get("categories"), dict) else None

        return cls(
            product_id=product_id,
            spid=resolved_spid,
            url=canonical_tiki_url(product_id, resolved_spid),
            title=title,
            description=description,
            short_description=short_description,
            gallery_images=gallery_images,
            description_images=description_images,
            videos=videos,
            published_at=published_at,
            price=payload.get("price"),
            original_price=payload.get("original_price"),
            discount_rate=payload.get("discount_rate"),
            rating_average=payload.get("rating_average"),
            review_count=payload.get("review_count"),
            favourite_count=payload.get("favourite_count"),
            quantity_sold=_extract_quantity_sold(payload),
            sku=str(payload["sku"]) if payload.get("sku") is not None else None,
            slug_url=slug_url,
            brand=payload.get("brand"),
            seller=current_seller,
            specifications=specifications,
            categories=categories,
            breadcrumbs=breadcrumbs,
            warnings=warnings,
        )

    def to_post(
        self,
        category: str,
        media_path: str | None = None,
        *,
        search_keyword: str | None = None,
    ) -> dict[str, Any]:
        """Build a flat JSONL record compatible with `posts.raw`, Spark `streaming/`, and Data Adapter v0.2.0."""
        text_parts = [part for part in (self.title, self.description) if part]
        post_text = "\n\n".join(dict.fromkeys(text_parts))
        return {
            "post_id": self.post_id,
            "platform": "tiki",
            "post_date": self.published_at,
            "post_text": post_text,
            "media_path": media_path,
            "post_url": self.url,
            "comments": None,
            "likes": None,
            "shares": None,
            "product_category": category,
            "claim_text": None,
            "claim_type": None,
            "evidence_url": None,
            "evidence_excerpt": None,
            "label": None,
            "annotator": None,
            "annotation_reason": None,
            "review_status": "unreviewed",
            "search_keyword": search_keyword,
        }


@dataclass
class CrawlRecord:
    """Complete unit emitted by the pipeline crawler for sinks and downstream stages."""

    product: ProductDetail
    product_category: str
    domain: str | None = None
    keyword: str | None = None
    tiki_category_id: str | None = None
    source_mode: str = "api_search"
    collected_at: str = field(default_factory=utc_now)
    media_paths: list[str] = field(default_factory=list)
    failed_image_urls: list[str] = field(default_factory=list)
    raw_payload: dict[str, Any] | None = None

    def to_post(self) -> dict[str, Any]:
        """Emit the flat post record consumed by Kafka Producer (`posts.raw`), Data Adapter, and Spark."""
        primary_media: str | None = self.media_paths[0] if self.media_paths else None
        return self.product.to_post(
            self.product_category,
            primary_media,
            search_keyword=self.keyword,
        )

    def to_metadata(self) -> dict[str, Any]:
        assignment = "seed_file" if self.source_mode == "seed" else (
            "tiki_category" if self.source_mode == "api_category" else "search_keyword"
        )
        return {
            "post_id": self.product.post_id,
            "collected_at": self.collected_at,
            "url": self.product.url,
            "slug_url": self.product.slug_url,
            "transport": "tiki_api",
            "source_mode": self.source_mode,
            "keyword": self.keyword,
            "tiki_category_id": self.tiki_category_id,
            "product_category": self.product_category,
            "category_assignment": assignment,
            "category_review_status": "unreviewed",
            "domain": self.domain,
            "domain_assignment": assignment if self.domain else None,
            "domain_review_status": "unreviewed" if self.domain else None,
            "title": self.product.title,
            "sku": self.product.sku,
            "price": self.product.price,
            "original_price": self.product.original_price,
            "discount_rate": self.product.discount_rate,
            "rating": self.product.rating_average,
            "review_count": self.product.review_count,
            "favourite_count": self.product.favourite_count,
            "quantity_sold": self.product.quantity_sold,
            "brand": self.product.brand,
            "seller": self.product.seller,
            "categories": self.product.categories,
            "breadcrumbs": self.product.breadcrumbs,
            "seller_attributes": self.product.specifications,
            "image_urls": self.product.images,
            "gallery_image_urls": self.product.gallery_images,
            "description_image_urls": self.product.description_images,
            "video_urls": self.product.videos,
            "media_paths": self.media_paths,
            "failed_image_urls": self.failed_image_urls,
            "description_present": bool(self.product.description),
            "warnings": self.product.warnings,
        }

    def to_pipeline_event(self, *, include_raw: bool = False) -> dict[str, Any]:
        """Optional rich metadata envelope for offline analysis (NOT for direct `posts.raw` Kafka ingestion)."""
        event: dict[str, Any] = {
            "post": self.to_post(),
            "provenance": {
                "domain": self.domain,
                "keyword": self.keyword,
                "tiki_category_id": self.tiki_category_id,
                "source_mode": self.source_mode,
                "collected_at": self.collected_at,
                "transport": "tiki_api",
            },
            "product_metadata": {
                "product_id": self.product.product_id,
                "spid": self.product.spid,
                "sku": self.product.sku,
                "title": self.product.title,
                "short_description": self.product.short_description,
                "price": self.product.price,
                "original_price": self.product.original_price,
                "discount_rate": self.product.discount_rate,
                "rating_average": self.product.rating_average,
                "review_count": self.product.review_count,
                "favourite_count": self.product.favourite_count,
                "quantity_sold": self.product.quantity_sold,
                "brand": self.product.brand,
                "seller": self.product.seller,
                "categories": self.product.categories,
                "breadcrumbs": self.product.breadcrumbs,
                "specifications": self.product.specifications,
                "image_urls": self.product.images,
                "gallery_image_urls": self.product.gallery_images,
                "description_image_urls": self.product.description_images,
                "video_urls": self.product.videos,
                "media_paths": self.media_paths,
                "warnings": self.product.warnings,
            },
        }
        if include_raw and self.raw_payload is not None:
            event["raw_payload"] = self.raw_payload
        return event
