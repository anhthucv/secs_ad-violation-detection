# Tiki API Crawler (`crawler/tiki_crawler`)

Thu thập bài đăng/sản phẩm theo domain từ Tiki public storefront API (`tiki.vn/api/v2/products`, `tiki.vn/api/personalish/v1/blocks/listings`, `tiki.vn/api/v2/products/{id}`) để chạy **song song với luồng Facebook** và đẩy chung vào **Kafka (`posts.raw`) -> Spark (`streaming/pipeline.py`)**.

- Không phụ thuộc thư viện bên thứ ba hay Playwright (chỉ dùng Python stdlib `>= 3.11`).
- Không xung đột với các file Facebook (`fb_feed.py`, `ad_library.py`, `crawl_posts.py`).

## Kiến trúc 2 luồng (Facebook + Tiki)

- **Luồng Facebook (teammate):** ghi vào `data/fb_feed/posts.jsonl` hoặc `data/ad_library/posts.jsonl`, ảnh lưu `media/Facebook_*.jpg`.
- **Luồng Tiki:** ghi vào `data/tiki/posts.jsonl` (tách file để `producer/checkpoint.py` khóa và hash offset độc lập), ảnh lưu `media/Tiki_<product_id>_<spid>_01.<ext>`.
- **Kafka & Spark:** Cả hai luồng cùng đẩy vào Kafka topic `posts.raw` (phân biệt nguồn qua `platform="tiki"` / `"facebook"` / `"facebookads"` và `post_id` prefix).

## Chạy nhanh qua CLI

Từ thư mục gốc repo `secs_ad-violation-detection/`:

```bash
# 1. Dry-run kiểm tra kế hoạch crawl
python crawler/tiki.py --domain all --mode search --dry-run

# 2. Crawl theo domain ra data/tiki/posts.jsonl + data/tiki/media/Tiki_*.jpg
python crawler/tiki.py --out data/tiki --domain all --mode search --max-products 40

# 3. Crawl theo từ khóa tùy chọn (giống ad_library.py)
python crawler/tiki.py --out data/tiki --skip-media -- "viên uống xương khớp" "collagen"

# 4. Đẩy vào Kafka (chạy trên Linux / WSL / Docker)
python -m producer --input data/tiki/posts.jsonl --topic posts.raw

# Hoặc chuẩn hóa sang Post Event v0.2.0 kèm URI MinIO:
python -m producer --input data/tiki/posts.jsonl --topic posts.raw --adapt --media-uri-prefix s3://posts-media/
```

Có thể chạy trực tiếp dưới dạng module cho các tác vụ nâng cao (`inspect`, `--seeds`, `--stdout`):

```bash
python -m crawler.tiki_crawler crawl --domain all --mode both --dry-run
python -m crawler.tiki_crawler inspect "https://tiki.vn/product-p865648.html?spid=865964"
```

> **Lưu ý quan trọng:** Chỉ đưa file `posts.jsonl` phẳng (định dạng từ `CrawlRecord.to_post()`) vào `producer` / Kafka / Spark. Tùy chọn `--pipeline-jsonl` (`to_pipeline_event()`) tạo cấu trúc lồng `{post, provenance, product_metadata}` chỉ dùng cho phân tích offline, **không dùng cho topic `posts.raw`**.

## Airflow DAG (`tiki_crawl_to_kafka`)

DAG `airflow/dags/tiki_crawl_to_kafka.py` chạy độc lập với `crawl_to_kafka.py` (Facebook), ghi output vào `/opt/airflow/data/tiki/posts.jsonl` rồi publish lên `posts.raw`.

## Kiểm thử

```bash
pytest crawler/ -v
python -m unittest streaming/tests/test_parser.py -v
```
