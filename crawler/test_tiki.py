"""Offline unit and pipeline-integration tests for the Tiki API crawler."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

CRAWLER_DIR = Path(__file__).resolve().parent
REPO_ROOT = CRAWLER_DIR.parent
for path_entry in (str(REPO_ROOT), str(CRAWLER_DIR)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

import tiki as tiki_cli  # noqa: E402
from adapter.post_event import to_post_event  # noqa: E402
from streaming.schema import ParsedRecord, parse_record  # noqa: E402
from tiki_crawler import (  # noqa: E402
    DOMAINS,
    POST_FIELDS,
    AccessBlocked,
    CrawlConfig,
    CrawlRecord,
    CrawlReport,
    CrawlTarget,
    JsonlSink,
    PostStore,
    ProductDetail,
    StdoutSink,
    TikiAPIClient,
    TikiAPIError,
    TikiPipelineCrawler,
    clean_text,
    item_matches_target,
    load_domain_targets,
    parse_tiki_url,
    strip_tiki_footer,
    title_matches_query,
)
from tiki_crawler.__main__ import build_parser, load_targets, main  # noqa: E402
from tiki_crawler.client import IMAGE_SUFFIXES  # noqa: E402

TIKI_PACKAGE_DIR = CRAWLER_DIR / "tiki_crawler"


def _fake_http_response(
    body: bytes,
    *,
    url: str = "https://tiki.vn/api/v2/products/30",
    content_type: str = "application/json; charset=utf-8",
    status: int = 200,
):
    resp = Mock()
    resp.url = url
    resp.status = status
    resp.headers = {"content-type": content_type}
    resp.read.return_value = body
    ctx = Mock()
    ctx.__enter__ = Mock(return_value=resp)
    ctx.__exit__ = Mock(return_value=False)
    return ctx


def _sample_product_payload(
    *,
    pid: int = 275286435,
    spid: int = 275286436,
    name: str = "Máy đo huyết áp cổ tay Maxvi BSX312",
    description: str = (
        '<p><img src="https://vdcn.tikicdn.com/ts/tmp/desc.png" /></p>'
        "<p>Đọc chỉ số huyết áp tự động.</p>"
        "<p>Giá sản phẩm trên Tiki đã bao gồm thuế theo luật hiện hành. "
        "Bên cạnh đó, tuỳ vào loại sản phẩm, hình thức và địa chỉ giao hàng "
        "mà có thể phát sinh thêm chi phí khác như phí vận chuyển, phụ phí hàng cồng kềnh, "
        "thuế nhập khẩu (đối với đơn hàng giao từ nước ngoài có giá trị trên 1 triệu đồng).....</p>"
    ),
    short_description: str = "Máy đo huyết áp gọn nhẹ",
) -> dict:
    return {
        "id": pid,
        "sku": "SKU-123",
        "name": name,
        "url_path": f"may-do-huyet-ap-p{pid}.html?spid={spid}",
        "short_description": short_description,
        "description": description,
        "price": 450000,
        "original_price": 600000,
        "discount_rate": 25,
        "rating_average": 4.8,
        "review_count": 42,
        "favourite_count": 15,
        "all_time_quantity_sold": 120,
        "day_ago_created": 200,
        "images": [
            {"base_url": "https://salt.tikicdn.com/ts/product/gallery1.jpg"},
            {"base_url": "https://salt.tikicdn.com/ts/product/gallery2.png"},
        ],
        "brand": {"id": 10, "name": "Maxvi", "slug": "maxvi"},
        "current_seller": {"id": 99, "name": "Y Tế Chính Hãng", "product_id": str(spid)},
        "specifications": [{"name": "Content", "attributes": [{"code": "origin", "name": "Xuất xứ", "value": "Trung Quốc"}]}],
        "categories": {"id": 8168, "name": "Máy đo huyết áp"},
        "breadcrumbs": [
            {"category_id": 1520, "name": "Làm Đẹp - Sức Khỏe"},
            {"category_id": 2307, "name": "Máy Massage & Thiết bị chăm sóc sức khỏe"},
            {"category_id": 8168, "name": "Máy đo huyết áp"},
        ],
    }


class SchemaAndParsingTests(unittest.TestCase):
    def test_parse_tiki_url_variants_and_rejections(self):
        self.assertEqual(
            parse_tiki_url("https://tiki.vn/serum-p30.html?spid=40&utm_source=x"),
            ("30", "40", "https://tiki.vn/product-p30.html?spid=40"),
        )
        self.assertEqual(
            parse_tiki_url("https://tiki.vn/api/v2/products/30?spid=40"),
            ("30", "40", "https://tiki.vn/product-p30.html?spid=40"),
        )
        self.assertEqual(
            parse_tiki_url("tiki:30.40"),
            ("30", "40", "https://tiki.vn/product-p30.html?spid=40"),
        )
        self.assertEqual(
            parse_tiki_url("30"),
            ("30", None, "https://tiki.vn/product-p30.html"),
        )
        for bad in (
            "https://shopee.vn/product/10/20",
            "https://evil-tiki.vn/item-p30.html",
            "https://tiki.vn/search?q=serum",
            "file:///tmp/product-p30.html",
            "https://user:pass@tiki.vn/item-p30.html",
            "",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_tiki_url(bad)

    def test_posts_jsonl_schema_exact_match_and_clean_description(self):
        payload = _sample_product_payload()
        payload["video_url"] = "https://sand.tikicdn.com/ts/video/sample.mp4"
        product = ProductDetail.from_api_payload(payload, expected_product_id="275286435", requested_spid="275286436")
        record = CrawlRecord(
            product=product,
            product_category="khac",
            keyword="máy đo huyết áp",
            media_paths=["media/Tiki_275286435_275286436_01.jpg"],
        )
        post = record.to_post()

        self.assertEqual(tuple(post.keys())[:len(POST_FIELDS)], POST_FIELDS)
        self.assertEqual(post["post_id"], "tiki:275286435.275286436")
        self.assertEqual(post["platform"], "tiki")
        self.assertEqual(post["media_path"], "media/Tiki_275286435_275286436_01.jpg")
        self.assertEqual(post["search_keyword"], "máy đo huyết áp")
        self.assertIsNone(post["post_date"])
        self.assertIsNone(post["comments"])
        self.assertIsNone(post["likes"])
        self.assertIsNone(post["shares"])
        self.assertIsNone(post["label"])
        self.assertEqual(post["review_status"], "unreviewed")
        self.assertIn("Đọc chỉ số huyết áp tự động.", post["post_text"])
        self.assertNotIn("Giá sản phẩm trên Tiki đã bao gồm thuế", post["post_text"])
        self.assertEqual(
            product.images,
            [
                "https://salt.tikicdn.com/ts/product/gallery1.jpg",
                "https://salt.tikicdn.com/ts/product/gallery2.png",
                "https://vdcn.tikicdn.com/ts/tmp/desc.png",
            ],
        )

    def test_media_path_is_str_or_none_never_list_or_external_video_url(self):
        with_video = ProductDetail.from_api_payload({
            **_sample_product_payload(),
            "video_url": "https://sand.tikicdn.com/ts/video/v.mp4",
        })
        no_video = ProductDetail.from_api_payload(_sample_product_payload())

        self.assertIsNone(
            CrawlRecord(product=with_video, product_category="khac", media_paths=[]).to_post()["media_path"],
        )
        self.assertEqual(
            CrawlRecord(
                product=no_video,
                product_category="khac",
                media_paths=["media/Tiki_275286435_275286436_01.jpg", "media/Tiki_275286435_275286436_02.png"],
            ).to_post()["media_path"],
            "media/Tiki_275286435_275286436_01.jpg",
        )
        self.assertIsNone(
            CrawlRecord(product=no_video, product_category="khac", media_paths=[]).to_post()["media_path"],
        )

    def test_clean_text_strips_lone_surrogates_for_spark_utf8(self):
        cleaned = clean_text("<p>Sản phẩm\ud800 hỗ trợ sức khỏe</p>")
        self.assertEqual(cleaned, "Sản phẩm hỗ trợ sức khỏe")
        cleaned.encode("utf-8")

    def test_short_description_fallback_when_html_is_footer_only(self):
        footer_only = (
            "<p>Giá sản phẩm trên Tiki đã bao gồm thuế theo luật hiện hành. "
            "Bên cạnh đó, tuỳ vào loại sản phẩm, hình thức và địa chỉ giao hàng "
            "mà có thể phát sinh thêm chi phí khác như phí vận chuyển, phụ phí hàng cồng kềnh, "
            "thuế nhập khẩu (đối với đơn hàng giao từ nước ngoài có giá trị trên 1 triệu đồng).....</p>"
        )
        self.assertEqual(strip_tiki_footer(clean_text(footer_only, remove_tiki_footer=False)), "")
        product = ProductDetail.from_api_payload(_sample_product_payload(description=footer_only, short_description="Mô tả ngắn hợp lệ"))
        self.assertEqual(product.description, "Mô tả ngắn hợp lệ")
        self.assertIn("used_short_description_fallback", product.warnings)

    def test_mismatched_product_id_raises(self):
        with self.assertRaises(ValueError):
            ProductDetail.from_api_payload(_sample_product_payload(pid=999), expected_product_id="123")


class ClientTests(unittest.TestCase):
    def test_stateless_headers_and_query_params(self):
        opener = Mock()
        opener.open.return_value = _fake_http_response(json.dumps({"data": [], "paging": {}}).encode("utf-8"))
        client = TikiAPIClient(delay=0, jitter=0, opener=opener, sleep_fn=lambda _: None)
        client.search_products(keyword="kem chống nắng", category_id=1582, page=2, limit=20)
        req = opener.open.call_args.args[0]
        self.assertIn("api/v2/products", req.full_url)
        self.assertIn("category=1582", req.full_url)
        self.assertIn("page=2", req.full_url)
        self.assertIn("limit=20", req.full_url)
        self.assertIsNone(req.get_header("Cookie"))
        self.assertIsNone(req.get_header("Authorization"))

    def test_access_blocked_stops_immediately_without_retry(self):
        for code in (401, 403, 429):
            opener = Mock()
            opener.open.side_effect = HTTPError("https://tiki.vn/api/v2/products", code, "Blocked", {}, None)
            client = TikiAPIClient(delay=0, jitter=0, max_retries=2, opener=opener, sleep_fn=lambda _: None)
            with self.subTest(code=code), self.assertRaises(AccessBlocked):
                client.search_products(keyword="vitamin C")
            self.assertEqual(opener.open.call_count, 1)

        with self.subTest("404 raises TikiAPIError without AccessBlocked"):
            opener = Mock()
            opener.open.side_effect = HTTPError("https://tiki.vn/api/v2/products/1", 404, "Not Found", {}, None)
            client = TikiAPIClient(delay=0, jitter=0, max_retries=2, opener=opener, sleep_fn=lambda _: None)
            with self.assertRaises(TikiAPIError) as ctx:
                client.get_product_detail("1")
            self.assertNotIsInstance(ctx.exception, AccessBlocked)
            self.assertEqual(opener.open.call_count, 1)

    def test_html_verification_shell_raises_access_blocked(self):
        opener = Mock()
        opener.open.return_value = _fake_http_response(
            b"<html><title>Security Verification</title><body>Verify you are human</body></html>",
            content_type="text/html; charset=utf-8",
        )
        client = TikiAPIClient(delay=0, jitter=0, opener=opener, sleep_fn=lambda _: None)
        with self.assertRaises(AccessBlocked):
            client.get_product_detail("865648")

    def test_transient_network_error_retries_then_succeeds(self):
        opener = Mock()
        opener.open.side_effect = [
            URLError("temporary timeout"),
            _fake_http_response(json.dumps(_sample_product_payload()).encode("utf-8")),
        ]
        sleeps: list[float] = []
        client = TikiAPIClient(delay=0, jitter=0, max_retries=2, opener=opener, sleep_fn=sleeps.append)
        payload = client.get_product_detail("275286435", spid="275286436")
        self.assertEqual(payload["id"], 275286435)
        self.assertEqual(opener.open.call_count, 2)
        self.assertEqual(len(sleeps), 1)

    def test_download_images_excludes_avif_uses_unique_prefix_and_reuses_existing(self):
        self.assertNotIn("image/avif", IMAGE_SUFFIXES)
        self.assertNotIn(".avif", IMAGE_SUFFIXES.values())

        opener = Mock()
        opener.open.return_value = _fake_http_response(b"\xff\xd8\xff\xd9", content_type="image/jpg; charset=binary")
        client = TikiAPIClient(delay=0, jitter=0, opener=opener, sleep_fn=lambda _: None)
        with tempfile.TemporaryDirectory() as tmp:
            saved, failed = client.download_images(
                ["https://salt.tikicdn.com/a.jpg"],
                Path(tmp),
                1,
                filename_prefix="Tiki_275286435_275286436",
            )
            self.assertEqual(failed, [])
            self.assertEqual(len(saved), 1)
            self.assertEqual(Path(saved[0]).name, "Tiki_275286435_275286436_01.jpg")
            req = opener.open.call_args.args[0]
            self.assertNotIn("avif", req.get_header("Accept").lower())

            # Second call reuses existing non-empty file without another HTTP request.
            saved2, failed2 = client.download_images(
                ["https://salt.tikicdn.com/a.jpg"],
                Path(tmp),
                1,
                filename_prefix="Tiki_275286435_275286436",
            )
            self.assertEqual(failed2, [])
            self.assertEqual(saved2, saved)
            self.assertEqual(opener.open.call_count, 1)


class ScopeAndRelevanceTests(unittest.TestCase):
    def setUp(self):
        self.categories = json.loads((TIKI_PACKAGE_DIR / "keywords.json").read_text(encoding="utf-8"))
        self.domains_path = TIKI_PACKAGE_DIR / "domains.json"

    def test_domains_load_search_and_category_targets(self):
        search_targets = load_domain_targets(self.domains_path, ["all"], self.categories, mode="search")
        cat_targets = load_domain_targets(self.domains_path, ["all"], self.categories, mode="category")
        self.assertEqual([t.domain for t in search_targets[:4]], list(DOMAINS))
        self.assertEqual({t.domain for t in cat_targets}, set(DOMAINS))
        self.assertTrue(all(t.product_category in self.categories for t in (*search_targets, *cat_targets)))
        self.assertTrue(all(t.tiki_category_id for t in (*search_targets, *cat_targets)))

    def test_aquarium_and_cross_domain_items_are_rejected(self):
        targets = load_domain_targets(self.domains_path, ["dietary_supplements"], self.categories, mode="search")
        probiotic_target = next(t for t in targets if t.keyword == "men vi sinh")
        aquarium_item = {"name": "Men vi sinh làm trong nước bể cá", "primary_category_path": "1/2/4384/5451/8326"}
        human_item = {"name": "Men vi sinh bào tử lợi khuẩn tiêu hóa", "primary_category_path": "1/2/1520/2322/11869/56019"}
        self.assertFalse(item_matches_target(aquarium_item, probiotic_target))
        self.assertTrue(item_matches_target(human_item, probiotic_target))

    def test_synonym_groups_accept_real_tiki_titles_while_strict_rejects(self):
        targets = load_domain_targets(self.domains_path, ["cosmetics", "healthcare"], self.categories, mode="search")
        melasma = next(t for t in targets if t.keyword == "serum trị nám")
        massager = next(t for t in targets if t.keyword == "máy massage giảm đau xương khớp")
        self.assertTrue(item_matches_target({"name": "Tế bào gốc trị nám tàn nhang", "primary_category_path": "1/2/1520/1582"}, melasma))
        self.assertTrue(item_matches_target({"name": "Máy massage cổ vai gáy Philips", "primary_category_path": "1/2/1520/2307"}, massager))
        self.assertFalse(title_matches_query("Tế bào gốc trị nám tàn nhang", "serum trị nám", strict=True))


class PipelineAndIntegrationTests(unittest.TestCase):
    def test_streaming_generator_spark_parser_and_adapter_v020_compatibility(self):
        client = Mock()
        client.search_products.return_value = {
            "data": [
                {"id": 100, "seller_product_id": 101, "name": "Máy đo huyết áp A", "primary_category_path": "1/2/1520/2307"},
                {"id": 300, "seller_product_id": 301, "name": "Máy đo huyết áp B", "primary_category_path": "1/2/1520/2307"},
                {"id": 200, "seller_product_id": 201, "name": "Nồi cơm điện", "primary_category_path": "1/2/1882"},
            ],
            "paging": {"current_page": 1, "last_page": 1},
        }
        client.get_product_detail.side_effect = [
            _sample_product_payload(pid=100, spid=101, name="Máy đo huyết áp A"),
            {
                **_sample_product_payload(
                    pid=300,
                    spid=301,
                    name="Máy đo huyết áp B",
                    description="<p>Hỗ trợ đo\ud800 tại nhà</p>",
                ),
                "video_url": "https://sand.tikicdn.com/ts/video/b.mp4",
            },
        ]

        def fake_download(urls, folder, limit, *, filename_prefix="image"):
            folder.mkdir(parents=True, exist_ok=True)
            # First product gets an image; second product tests no-image + video URL fallback isolation.
            if "100_101" in filename_prefix:
                p = folder / f"{filename_prefix}_01.jpg"
                p.write_bytes(b"\xff\xd8\xff\xd9")
                return [str(p.resolve())], []
            return [], list(urls[:limit])

        client.download_images.side_effect = fake_download

        crawler = TikiPipelineCrawler(client)
        target = CrawlTarget(
            mode="search",
            domain="healthcare",
            product_category="khac",
            keyword="máy đo huyết áp",
            tiki_category_id="2307",
            match_any_groups=(("do", "huyet", "ap"),),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "tiki"
            out_jsonl = out_dir / "posts.jsonl"
            pipe_jsonl = out_dir / "events.jsonl"
            sink = JsonlSink(out_jsonl, pipeline_output=pipe_jsonl, artifact_root=out_dir / "posts_artifacts")
            cfg = CrawlConfig(
                max_products=5,
                max_images=1,
                media_dir=out_dir / "media",
                artifact_root=out_dir / "posts_artifacts",
                relative_media_base=out_dir,
            )
            report = crawler.run([target], sink=sink, config=cfg, run_report_dir=out_dir / "runs")

            self.assertEqual(report.exit_code, 0)
            self.assertEqual(report.saved, 2)
            self.assertEqual(len(report.rejected_irrelevant), 1)
            self.assertEqual(client.get_product_detail.call_count, 2)

            lines = out_jsonl.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)

            # Verify every JSONL line passes Spark streaming/schema.py::parse_record.
            parsed_rows = [parse_record(line) for line in lines]
            self.assertTrue(all(isinstance(res, ParsedRecord) for res in parsed_rows))

            row1, row2 = (res.data for res in parsed_rows)
            self.assertEqual(row1["media_path"], "media/Tiki_100_101_01.jpg")
            self.assertTrue((out_dir / row1["media_path"]).is_file())
            self.assertEqual(row1["search_keyword"], "máy đo huyết áp")
            self.assertIsNone(row2["media_path"])

            # Verify every JSONL line passes adapter/post_event.py::to_post_event with distinct MinIO URIs.
            ev1 = to_post_event(
                row1,
                event_id="ev-1",
                replay_run_id="run-1",
                ingested_at="2026-12-10T00:00:00Z",
                media_uri_prefix="s3://posts-media/",
            )
            ev2 = to_post_event(
                row2,
                event_id="ev-2",
                replay_run_id="run-1",
                ingested_at="2026-12-10T00:00:00Z",
                media_uri_prefix="s3://posts-media/",
            )
            self.assertEqual(ev1["content_type"], "text_image")
            self.assertEqual(ev1["media_items"], [{"type": "image", "path": "s3://posts-media/Tiki_100_101_01.jpg"}])
            self.assertEqual(ev1["source_post_id"], "100.101")
            self.assertEqual(ev1["platform"], "tiki")
            self.assertEqual(ev2["content_type"], "text")
            self.assertEqual(ev2["media_items"], [])
            for forbidden in ("label", "search_keyword", "product_category", "media_path"):
                self.assertNotIn(forbidden, ev1)
                self.assertNotIn(forbidden, ev2)

            # Second run resumes idempotently without fetching product detail again.
            client.get_product_detail.side_effect = None
            sink2 = JsonlSink(out_jsonl, pipeline_output=pipe_jsonl, artifact_root=out_dir / "posts_artifacts")
            report2 = crawler.run([target], sink=sink2, config=cfg)
            self.assertEqual(report2.saved, 0)
            self.assertEqual(report2.skipped_existing, 2)
            self.assertEqual(report2.exit_code, 0)
            self.assertEqual(client.get_product_detail.call_count, 2)

            event_row = json.loads(pipe_jsonl.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(event_row["post"], row1)
            self.assertEqual(event_row["provenance"]["domain"], "healthcare")
            self.assertEqual(event_row["product_metadata"]["price"], 450000)

    def test_unique_media_filenames_across_two_products(self):
        client = Mock()
        client.get_product_detail.side_effect = [
            _sample_product_payload(pid=100, spid=101),
            _sample_product_payload(pid=200, spid=201),
        ]
        client.download_images.side_effect = lambda urls, folder, limit, *, filename_prefix="image": (
            [str((folder / f"{filename_prefix}_01.jpg").resolve())],
            [],
        )
        crawler = TikiPipelineCrawler(client)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = CrawlConfig(max_images=1, media_dir=out_dir / "media", relative_media_base=out_dir)
            r1 = crawler.collect_product("100.101", config=cfg).to_post()
            r2 = crawler.collect_product("200.201", config=cfg).to_post()
            self.assertNotEqual(r1["media_path"], r2["media_path"])
            self.assertEqual(r1["media_path"], "media/Tiki_100_101_01.jpg")
            self.assertEqual(r2["media_path"], "media/Tiki_200_201_01.jpg")

    def test_stdout_sink_emits_ndjson_for_pipes(self):
        buf = io.StringIO()
        sink = StdoutSink(buf, event_mode=True)
        client = Mock()
        client.get_product_detail.return_value = _sample_product_payload(pid=55, spid=56)
        crawler = TikiPipelineCrawler(client)
        rec = crawler.collect_product("55.56", product_category="khac", domain="healthcare", config=CrawlConfig(max_images=0))
        self.assertTrue(sink.write(rec))
        self.assertFalse(sink.write(rec))
        parsed = json.loads(buf.getvalue().strip())
        self.assertEqual(parsed["post"]["post_id"], "tiki:55.56")
        self.assertEqual(parsed["provenance"]["domain"], "healthcare")

    def test_post_store_skips_corrupt_lines_and_fixes_missing_newline(self):
        with tempfile.TemporaryDirectory() as tmp:
            corrupt = Path(tmp) / "corrupt.jsonl"
            corrupt.write_text('{"post_id":"tiki:1"}\n{"post_id":', encoding="utf-8")
            store = PostStore(corrupt)
            self.assertEqual(store.seen, {"tiki:1"})
            self.assertFalse(store.append({"post_id": "tiki:1"}))
            self.assertTrue(store.append({"post_id": "tiki:2"}))
            lines = corrupt.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)
            self.assertEqual(json.loads(lines[-1])["post_id"], "tiki:2")

    def test_crawl_report_exit_codes(self):
        self.assertEqual(CrawlReport().exit_code, 0)
        self.assertEqual(CrawlReport(saved=1).exit_code, 0)
        self.assertEqual(CrawlReport(skipped_existing=2, failures=[{"error": "x"}]).exit_code, 0)
        self.assertEqual(CrawlReport(failures=[{"error": "x"}]).exit_code, 1)
        self.assertEqual(CrawlReport(saved=1, blocked=[{"error": "403"}]).exit_code, 2)

    def test_module_cli_dry_run_and_wrapper_cli_empty_run(self):
        args = build_parser().parse_args(["crawl", "--domain", "all", "--mode", "both", "--dry-run"])
        categories = json.loads((TIKI_PACKAGE_DIR / "keywords.json").read_text(encoding="utf-8"))
        targets = load_targets(args, categories)
        self.assertGreater(len(targets), 20)

        with patch("sys.argv", ["crawler.tiki_crawler", "crawl", "--domain", "all", "--dry-run"]):
            self.assertEqual(main(), 0)

        self.assertEqual(tiki_cli.main(["--domain", "healthcare", "--dry-run"]), 0)
        self.assertEqual(tiki_cli.main(["--skip-media", "--dry-run", "--", "viên uống xương khớp"]), 0)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "tiki_out"
            fake_client = Mock()
            fake_client.search_products.return_value = {"data": [], "paging": {"last_page": 1}}
            with patch.object(tiki_cli, "TikiAPIClient", return_value=fake_client):
                code = tiki_cli.main([
                    "--out", str(out_dir),
                    "--skip-media",
                    "--pages", "1",
                    "--", "viên uống xương khớp",
                ])
            self.assertEqual(code, 0)
            self.assertTrue((out_dir / "posts.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
