"""Domain search/category targets and conservative relevance filters."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Any

DOMAINS: tuple[str, ...] = ("healthcare", "pharmaceuticals", "cosmetics", "dietary_supplements")
DEFAULT_HEALTH_BEAUTY_CATEGORY_ID = "1520"
DEFAULT_EXCLUDED_CATEGORY_IDS: tuple[str, ...] = ("4384", "1882")


def normalize_tokens(text: str) -> set[str]:
    """Fold Vietnamese diacritics and case into ASCII alphanumeric tokens."""
    if not isinstance(text, str):
        return set()
    normalized = unicodedata.normalize("NFKD", text.lower().replace("đ", "d"))
    stripped = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return set(re.findall(r"[a-z0-9]+", stripped))


_STOP_TOKENS = normalize_tokens("viên uống hỗ trợ sản phẩm chính hãng")


@dataclass(frozen=True)
class CrawlTarget:
    """Single unit of discovery or direct collection for the Tiki pipeline."""

    mode: str  # "search" | "category" | "seed"
    product_category: str
    domain: str | None = None
    keyword: str | None = None
    tiki_category_id: str | None = None
    url_key: str | None = None
    seed_url: str | None = None
    allowed_category_ids: tuple[str, ...] = ()
    excluded_category_ids: tuple[str, ...] = DEFAULT_EXCLUDED_CATEGORY_IDS
    match_any_groups: tuple[tuple[str, ...], ...] = ()
    label: str | None = None


def title_matches_query(
    title: str,
    keyword: str,
    *,
    match_any_groups: tuple[tuple[str, ...], ...] = (),
    strict: bool = False,
) -> bool:
    """Verify product title relevance while allowing configured Vietnamese synonyms."""
    title_tokens = normalize_tokens(title)
    if not title_tokens:
        return False
    if not strict and match_any_groups:
        return any(set(group).issubset(title_tokens) for group in match_any_groups if group)
    required = normalize_tokens(keyword) - _STOP_TOKENS
    return bool(required) and required.issubset(title_tokens)


def extract_item_category_ids(item: dict[str, Any]) -> set[str]:
    """Collect numeric Tiki category IDs from summary or detail payload fields."""
    ids: set[str] = set()
    path = item.get("primary_category_path")
    if isinstance(path, str):
        for part in path.split("/"):
            part = part.strip()
            if part.isdigit():
                ids.add(part)
    for raw in item.get("category_ids") or []:
        if raw is not None and str(raw).isdigit():
            ids.add(str(raw))
    cat_obj = item.get("categories")
    if isinstance(cat_obj, dict) and cat_obj.get("id") is not None:
        ids.add(str(cat_obj["id"]))
    for crumb in item.get("breadcrumbs") or []:
        if isinstance(crumb, dict) and crumb.get("category_id") not in (None, 0):
            ids.add(str(crumb["category_id"]))
    return ids


def item_matches_target(
    item: dict[str, Any],
    target: CrawlTarget,
    *,
    strict_title: bool = False,
) -> bool:
    """Filter Tiki search/category candidates before detail fetching or storage."""
    cat_ids = extract_item_category_ids(item)
    if cat_ids and target.excluded_category_ids and (cat_ids & set(target.excluded_category_ids)):
        return False
    if target.allowed_category_ids and (not cat_ids or not (cat_ids & set(target.allowed_category_ids))):
        return False

    if target.mode == "search" and target.keyword:
        title = item.get("name") or item.get("title") or ""
        return title_matches_query(
            str(title),
            target.keyword,
            match_any_groups=target.match_any_groups,
            strict=strict_title,
        )
    return True


def _as_str_tuple(values: Any) -> tuple[str, ...]:
    if not values:
        return ()
    return tuple(str(v).strip() for v in values if v is not None and str(v).strip())


def _as_match_groups(values: Any) -> tuple[tuple[str, ...], ...]:
    if not values:
        return ()
    groups: list[tuple[str, ...]] = []
    for group in values:
        if isinstance(group, (list, tuple)) and group:
            tokens = tuple(str(tok).strip().lower() for tok in group if str(tok).strip())
            if tokens:
                groups.append(tokens)
    return tuple(groups)


def load_domain_targets(
    path: Path,
    selected: list[str],
    categories: dict[str, Any],
    *,
    mode: str = "search",
    category_filter: list[str] | None = None,
) -> list[CrawlTarget]:
    """Load interleaved domain targets from `domains.json` for search and/or category modes."""
    if mode not in {"search", "category", "both"}:
        raise ValueError(f"Unsupported domain crawl mode: {mode}")
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict) or set(config) != set(DOMAINS):
        raise ValueError(f"Domain config must define exactly: {', '.join(DOMAINS)}")

    resolved_domains = list(DOMAINS) if "all" in selected else list(dict.fromkeys(selected))
    unknown = set(resolved_domains) - set(DOMAINS)
    if unknown:
        raise ValueError(f"Unknown domains: {sorted(unknown)}")

    groups: list[list[CrawlTarget]] = []
    for domain in resolved_domains:
        spec = config[domain]
        if not isinstance(spec, dict):
            raise TypeError(f"Domain {domain} must be a JSON object")
        domain_cat_id = (
            str(spec["tiki_category_id"])
            if spec.get("tiki_category_id") is not None
            else DEFAULT_HEALTH_BEAUTY_CATEGORY_ID
        )
        domain_allowed = _as_str_tuple(spec.get("allowed_category_ids"))
        domain_excluded = _as_str_tuple(spec.get("excluded_category_ids")) or DEFAULT_EXCLUDED_CATEGORY_IDS

        group: list[CrawlTarget] = []
        if mode in {"search", "both"}:
            queries = spec.get("queries")
            if not isinstance(queries, list) or not queries:
                raise ValueError(f"Domain {domain} requires a non-empty queries list")
            for entry in queries:
                if not isinstance(entry, dict):
                    raise TypeError(f"Invalid query entry in domain {domain}")
                keyword = entry.get("keyword")
                product_category = entry.get("product_category")
                if not isinstance(keyword, str) or not keyword.strip() or product_category not in categories:
                    raise ValueError(f"Invalid keyword or unknown product_category in domain {domain}")
                if category_filter and product_category not in category_filter:
                    continue
                tiki_cat = str(entry["tiki_category_id"]) if entry.get("tiki_category_id") is not None else domain_cat_id
                allowed = _as_str_tuple(entry.get("allowed_category_ids")) or domain_allowed
                excluded = _as_str_tuple(entry.get("excluded_category_ids")) or domain_excluded
                group.append(
                    CrawlTarget(
                        mode="search",
                        domain=domain,
                        product_category=product_category,
                        keyword=keyword.strip(),
                        tiki_category_id=tiki_cat,
                        allowed_category_ids=allowed,
                        excluded_category_ids=excluded,
                        match_any_groups=_as_match_groups(entry.get("match_any_groups")),
                    )
                )

        if mode in {"category", "both"}:
            cat_entries = spec.get("tiki_categories")
            if not isinstance(cat_entries, list) or not cat_entries:
                raise ValueError(f"Domain {domain} requires a non-empty tiki_categories list for category mode")
            for entry in cat_entries:
                if not isinstance(entry, dict):
                    raise TypeError(f"Invalid tiki_category entry in domain {domain}")
                tiki_cat = entry.get("tiki_category_id")
                product_category = entry.get("product_category")
                if tiki_cat is None or not str(tiki_cat).isdigit() or product_category not in categories:
                    raise ValueError(f"Invalid tiki_category_id or product_category in domain {domain}")
                if category_filter and product_category not in category_filter:
                    continue
                group.append(
                    CrawlTarget(
                        mode="category",
                        domain=domain,
                        product_category=product_category,
                        tiki_category_id=str(tiki_cat),
                        url_key=entry.get("url_key") or "category",
                        allowed_category_ids=domain_allowed,
                        excluded_category_ids=domain_excluded,
                        label=entry.get("label"),
                    )
                )
        groups.append(group)

    targets = [item for batch in zip_longest(*groups) for item in batch if item is not None]
    if not targets:
        raise ValueError("No targets match the selected domains and product categories")
    return targets


def load_keyword_targets(
    categories: dict[str, list[str]],
    selected_categories: list[str] | None = None,
    custom_keywords: list[str] | None = None,
    *,
    tiki_category_id: str | None = DEFAULT_HEALTH_BEAUTY_CATEGORY_ID,
) -> list[CrawlTarget]:
    """Build search targets from `keywords.json` or custom `--keyword` overrides."""
    selected = selected_categories or list(categories)
    unknown = set(selected) - set(categories)
    if unknown:
        raise ValueError(f"Unknown categories: {sorted(unknown)}")
    if custom_keywords and len(selected) != 1:
        raise ValueError("--keyword requires exactly one --category")

    targets: list[CrawlTarget] = []
    for cat in selected:
        words = custom_keywords if custom_keywords else categories[cat]
        for word in words:
            targets.append(
                CrawlTarget(
                    mode="search",
                    domain=None,
                    product_category=cat,
                    keyword=word.strip(),
                    tiki_category_id=tiki_category_id,
                    excluded_category_ids=DEFAULT_EXCLUDED_CATEGORY_IDS,
                )
            )
    return targets
