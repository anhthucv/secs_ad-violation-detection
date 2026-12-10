"""Pipeline-ready Tiki storefront API crawler compatible with `posts.raw`, Spark, and Data Adapter v0.2.0."""

from .client import AccessBlocked, TikiAPIClient, TikiAPIError
from .pipeline import CrawlConfig, CrawlReport, TikiPipelineCrawler
from .schema import (
    POST_FIELDS,
    CrawlRecord,
    ProductDetail,
    clean_text,
    parse_tiki_url,
    strip_tiki_footer,
)
from .scope import (
    DOMAINS,
    CrawlTarget,
    item_matches_target,
    load_domain_targets,
    load_keyword_targets,
    title_matches_query,
)
from .storage import JsonlSink, PipelineSink, PostStore, StdoutSink, write_json

__all__ = [
    "DOMAINS",
    "POST_FIELDS",
    "AccessBlocked",
    "CrawlConfig",
    "CrawlRecord",
    "CrawlReport",
    "CrawlTarget",
    "JsonlSink",
    "PipelineSink",
    "PostStore",
    "ProductDetail",
    "StdoutSink",
    "TikiAPIClient",
    "TikiAPIError",
    "TikiPipelineCrawler",
    "clean_text",
    "item_matches_target",
    "load_domain_targets",
    "load_keyword_targets",
    "parse_tiki_url",
    "strip_tiki_footer",
    "title_matches_query",
    "write_json",
]
