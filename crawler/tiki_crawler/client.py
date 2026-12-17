"""HTTP client for Tiki's public storefront JSON APIs."""

from __future__ import annotations

import gzip
import json
import logging
import random
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, build_opener

LOG = logging.getLogger(__name__)

SEARCH_API_URL = "https://tiki.vn/api/v2/products"
LISTINGS_API_URL = "https://tiki.vn/api/personalish/v1/blocks/listings"
DETAIL_API_URL = "https://tiki.vn/api/v2/products/{product_id}"
REVIEWS_API_URL = "https://tiki.vn/api/v2/reviews"

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

# Keep only image suffixes supported by adapter/post_event.py (no .avif).
IMAGE_SUFFIXES = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/pjpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
_SUPPORTED_EXTENSIONS = (".jpg", ".png", ".webp", ".gif")

_BLOCK_PATH_RE = re.compile(
    r"/(?:login|signup|captcha|punish|verify|checkpoint)(?:/|\?|$)",
    re.IGNORECASE,
)
_BLOCK_HTML_RE = re.compile(
    r"captcha|access denied|verify you are human|unusual traffic|xác minh",
    re.IGNORECASE,
)


class TikiAPIError(RuntimeError):
    """Raised when a Tiki API request fails or returns an invalid payload."""

    def __init__(self, message: str, *, status_code: int | None = None, url: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.url = url


class AccessBlocked(TikiAPIError):
    """Raised when Tiki refuses access (HTTP 401/403/429 or verification gate)."""


class TikiAPIClient:
    """Stateless, rate-limited client for Tiki public storefront APIs."""

    def __init__(
        self,
        *,
        delay: float = 1.0,
        jitter: float = 0.35,
        timeout: float = 20.0,
        max_retries: int = 2,
        backoff_base: float = 1.5,
        guest_token: str | None = None,
        user_agent: str | None = None,
        headers: dict[str, str] | None = None,
        opener: Any = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if delay < 0 or jitter < 0 or timeout <= 0 or max_retries < 0:
            raise ValueError("Invalid delay, jitter, timeout, or retry configuration")
        self.delay = delay
        self.jitter = jitter
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.last_request = 0.0
        self.opener = opener or build_opener()
        self._sleep = sleep_fn or time.sleep

        base_headers = {
            "User-Agent": user_agent or DEFAULT_USER_AGENT,
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
            "Referer": "https://tiki.vn/",
        }
        if guest_token:
            base_headers["x-guest-token"] = guest_token
        if headers:
            base_headers.update(headers)
        self.headers = base_headers

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def _throttle(self) -> None:
        if self.delay <= 0 and self.jitter <= 0:
            return
        wait_target = self.delay + (random.uniform(0.0, self.jitter) if self.jitter > 0 else 0.0)
        elapsed = time.monotonic() - self.last_request
        remaining = wait_target - elapsed
        if self.last_request > 0 and remaining > 0:
            self._sleep(remaining)
        self.last_request = time.monotonic()

    def _request_bytes(
        self,
        url: str,
        *,
        headers_override: dict[str, str] | None = None,
        max_bytes: int = 6_000_000,
    ) -> tuple[bytes, str, str, int]:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password:
            raise ValueError(f"Expected a public HTTP(S) URL: {url}")

        req_headers = dict(self.headers)
        if headers_override:
            req_headers.update(headers_override)

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                request = Request(url, headers=req_headers)
                with self.opener.open(request, timeout=self.timeout) as response:
                    final_url = getattr(response, "url", url)
                    if _BLOCK_PATH_RE.search(urlsplit(final_url).path):
                        raise AccessBlocked(
                            f"Tiki redirected to verification/login at {final_url}",
                            url=final_url,
                        )
                    raw = response.read(max_bytes + 1)
                    if len(raw) > max_bytes:
                        raise TikiAPIError(f"Response exceeds {max_bytes} byte limit", url=url)
                    content_encoding = (response.headers.get("content-encoding") or "").lower()
                    if "gzip" in content_encoding:
                        raw = gzip.decompress(raw)
                    status = getattr(response, "status", 200)
                    content_type = response.headers.get("content-type", "")
                    return raw, content_type, final_url, status
            except AccessBlocked:
                raise
            except HTTPError as exc:
                if exc.code in {401, 403, 429}:
                    raise AccessBlocked(
                        f"Tiki returned HTTP {exc.code} at {url}; stopping without bypass",
                        status_code=exc.code,
                        url=url,
                    ) from exc
                if exc.code in {500, 502, 503, 504} and attempt < self.max_retries:
                    last_exc = exc
                    self._sleep(self.backoff_base ** attempt)
                    continue
                raise TikiAPIError(
                    f"HTTP {exc.code} at {url}",
                    status_code=exc.code,
                    url=url,
                ) from exc
            except (URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    self._sleep(self.backoff_base ** attempt)
                    continue
                raise TikiAPIError(f"Network error at {url}: {exc}", url=url) from exc

        raise TikiAPIError(f"Request failed at {url}: {last_exc}", url=url)

    def _get_json(self, url: str, *, referer: str | None = None) -> dict[str, Any]:
        override = {"Referer": referer} if referer else None
        raw, content_type, final_url, _ = self._request_bytes(url, headers_override=override)
        text = raw.decode("utf-8", errors="replace")
        if "html" in content_type.lower() or text.lstrip().startswith("<"):
            if _BLOCK_HTML_RE.search(text[:2000]):
                raise AccessBlocked(f"Tiki returned verification HTML at {final_url}", url=final_url)
            raise TikiAPIError(f"Expected JSON from {url}, got HTML/non-JSON ({content_type})", url=url)
        try:
            payload = json.loads(text)
        except ValueError as exc:
            raise TikiAPIError(f"Invalid JSON from {url}: {exc}", url=url) from exc
        if not isinstance(payload, dict):
            raise TikiAPIError(f"Expected JSON object from {url}, got {type(payload).__name__}", url=url)
        return payload

    def search_products(
        self,
        *,
        keyword: str | None = None,
        category_id: int | str | None = None,
        page: int = 1,
        limit: int = 40,
        sort: str = "default",
        aggregations: int = 2,
    ) -> dict[str, Any]:
        """Query `https://tiki.vn/api/v2/products` by keyword and/or Tiki category ID."""
        if page < 1:
            raise ValueError("page must be >= 1")
        if not 1 <= limit <= 48:
            raise ValueError("limit must be between 1 and 48")
        if not (keyword and keyword.strip()) and category_id is None:
            raise ValueError("Either keyword or category_id must be provided")

        params: dict[str, Any] = {
            "limit": limit,
            "page": page,
            "aggregations": aggregations,
        }
        if keyword and keyword.strip():
            params["q"] = keyword.strip()
        if category_id is not None:
            params["category"] = str(category_id)
        if sort and sort != "default":
            params["sort"] = sort

        url = f"{SEARCH_API_URL}?{urlencode(params)}"
        referer = (
            f"https://tiki.vn/search?{urlencode({'q': keyword.strip()})}"
            if keyword and keyword.strip()
            else f"https://tiki.vn/c{category_id}"
        )
        return self._get_json(url, referer=referer)

    def list_category_blocks(
        self,
        category_id: int | str,
        *,
        url_key: str = "category",
        page: int = 1,
        limit: int = 48,
        sort: str = "default",
    ) -> dict[str, Any]:
        """Query `https://tiki.vn/api/personalish/v1/blocks/listings` for a Tiki category."""
        if page < 1:
            raise ValueError("page must be >= 1")
        if not 1 <= limit <= 48:
            raise ValueError("limit must be between 1 and 48")
        params: dict[str, Any] = {
            "limit": limit,
            "include": "advertisement",
            "aggregations": 2,
            "version": "home-customize",
            "urlKey": url_key,
            "category": str(category_id),
            "page": page,
        }
        if sort and sort != "default":
            params["sort"] = sort
        url = f"{LISTINGS_API_URL}?{urlencode(params)}"
        return self._get_json(url, referer=f"https://tiki.vn/{url_key}/c{category_id}")

    def get_product_detail(
        self,
        product_id: int | str,
        *,
        spid: int | str | None = None,
        version: int = 3,
    ) -> dict[str, Any]:
        """Fetch full product JSON from `https://tiki.vn/api/v2/products/{product_id}`."""
        pid = str(product_id).strip()
        if not pid.isdigit():
            raise ValueError(f"Invalid Tiki product_id: {product_id!r}")
        params: dict[str, Any] = {"platform": "web", "version": version}
        if spid is not None and str(spid).strip().isdigit():
            params["spid"] = str(spid).strip()
        url = DETAIL_API_URL.format(product_id=pid) + "?" + urlencode(params)
        referer = f"https://tiki.vn/product-p{pid}.html" + (f"?spid={params['spid']}" if "spid" in params else "")
        return self._get_json(url, referer=referer)

    def get_reviews(
        self,
        product_id: int | str,
        *,
        spid: int | str | None = None,
        page: int = 1,
        limit: int = 10,
        sort: str = "score|desc",
    ) -> dict[str, Any]:
        """Optional helper for `https://tiki.vn/api/v2/reviews` (separate from product post text)."""
        pid = str(product_id).strip()
        if not pid.isdigit():
            raise ValueError(f"Invalid Tiki product_id: {product_id!r}")
        params: dict[str, Any] = {
            "product_id": pid,
            "limit": limit,
            "page": page,
            "sort": sort,
        }
        if spid is not None and str(spid).strip().isdigit():
            params["spid"] = str(spid).strip()
        url = f"{REVIEWS_API_URL}?{urlencode(params)}"
        return self._get_json(url, referer=f"https://tiki.vn/product-p{pid}.html")

    def download_image(self, url: str, *, max_bytes: int = 20_000_000) -> tuple[bytes, str]:
        """Download one image and return `(bytes, file_extension)`."""
        raw, content_type, _, _ = self._request_bytes(
            url,
            headers_override={"Accept": "image/jpeg,image/png,image/webp,image/gif,*/*"},
            max_bytes=max_bytes,
        )
        mime = content_type.split(";")[0].strip().lower()
        suffix = IMAGE_SUFFIXES.get(mime)
        if not suffix or not raw:
            raise TikiAPIError(f"Invalid image response ({content_type}) from {url}", url=url)
        return raw, suffix

    def download_images(
        self,
        image_urls: list[str],
        folder: Path,
        limit: int,
        *,
        filename_prefix: str = "image",
    ) -> tuple[list[str], list[str]]:
        """Download up to `limit` images to `folder`, returning `(saved_paths, failed_urls)`."""
        if limit <= 0 or not image_urls:
            return [], []
        saved: list[str] = []
        failures: list[str] = []
        folder.mkdir(parents=True, exist_ok=True)
        for index, img_url in enumerate(image_urls[:limit], start=1):
            existing = next(
                (
                    folder / f"{filename_prefix}_{index:02d}{ext}"
                    for ext in _SUPPORTED_EXTENSIONS
                    if (folder / f"{filename_prefix}_{index:02d}{ext}").is_file()
                    and (folder / f"{filename_prefix}_{index:02d}{ext}").stat().st_size > 0
                ),
                None,
            )
            if existing is not None:
                saved.append(str(existing.resolve()))
                continue
            try:
                body, suffix = self.download_image(img_url)
                target = folder / f"{filename_prefix}_{index:02d}{suffix}"
                target.write_bytes(body)
                saved.append(str(target.resolve()))
            except AccessBlocked:
                raise
            except Exception as exc:  # noqa: BLE001 - retain text record if an image CDN fails
                LOG.warning("Image download failed (%s): %s", img_url, exc)
                failures.append(img_url)
        return saved, failures
