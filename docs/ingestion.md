# Tài liệu Kỹ thuật: Luồng Ingestion Dữ liệu

Tài liệu mô tả kiến trúc và cơ chế vận hành của phân hệ **Ingestion** trong dự án **VietRegGuard**, bao gồm quá trình đọc tệp JSONL từ crawler, chuyển đổi sang hợp đồng dữ liệu chuẩn qua **Data Adapter**, đẩy vào **Apache Kafka**, và tiếp nhận trên **Spark Structured Streaming**.

---

## 1. Tổng quan kiến trúc luồng Ingestion

```mermaid
flowchart LR
    RAW["JSONL từ Crawler<br/>(posts.jsonl)"] --> PROD["Kafka Producer<br/>(producer/ingestion.py)"]
    PROD -->|"--adapt (DAG luôn bật)"| ADP["Data Adapter (DATA-01)<br/>(adapter/post_event.py)"]
    ADP -->|"Post Event v0.2.0"| PROD
    PROD -->|"Idempotent + acks=all<br/>Topic: posts.raw"| KF["Apache Kafka"]
    PROD <-->|"Checkpoint & fcntl lock"| CP["*.kafka-checkpoint.json"]
    KF --> SPK["Spark Structured Streaming<br/>(streaming/job.py)"]
    SPK -->|"valid / invalid + raw_value"| OUT["Lưu trữ cục bộ & Checkpoint"]
```

---

## 2. Chi tiết các thành phần

### 2.1. Data Adapter (`adapter/post_event.py` — DATA-01)

Data Adapter chịu trách nhiệm chuyển đổi bản ghi thô từ crawler sang chuẩn **Post Event v0.2.0** được định nghĩa tại [`contracts/post-event.schema.json`](../contracts/post-event.schema.json).

- **Hàm chính:** `to_post_event(row, *, event_id, replay_run_id, ingested_at, media_uri_prefix=None)`
- **Cơ chế Whitelist (chống rò rỉ nhãn):** Chỉ sao chép các trường được phép trong hợp đồng. Toàn bộ trường Ground Truth (`label`, `claim_text`, `claim_type`, `evidence_url`, `evidence_excerpt`, `annotator`, `annotation_reason`, `review_status`) và metadata nội bộ (`search_keyword`, `product_category`, `media_path`) đều bị loại bỏ.
- **Các quy tắc chuẩn hóa dữ liệu:**
  - **Trường bắt buộc (`post_id`, `post_text`):** Chuỗi khác rỗng và khác `"None"`; nếu thiếu sẽ ném `ValueError`.
  - **`source_post_id`:** Trích phần sau dấu `:` của `post_id` (ví dụ `facebookads:123` $\rightarrow$ `123`), bỏ qua nếu phần sau dấu `:` bị rỗng.
  - **`media_items` & `content_type`:** Chuẩn hóa dấu phân tách Windows (`\` $\rightarrow$ `/`), phân loại `image` (`.jpg`, `.jpeg`, `.png`, `.webp`, `.gif`) hoặc `video` (`.mp4`, `.mov`, `.webm`, `.mkv`); phần mở rộng lạ sẽ ném `ValueError`. Khi truyền `media_uri_prefix` (ví dụ `s3://posts-media/`), hàm chuẩn hóa dấu `/` cuối và ghép cùng tên tệp gốc.
  - **Mốc thời gian (`post_date`, `crawled_at`):** Chỉ giữ chuỗi ISO-8601 có múi giờ (`Z` hoặc `±HH:MM`); chuỗi thiếu giờ/múi giờ (như `YYYY-MM-DD`) bị lược bỏ để tuân thủ `format: "date-time"`.
  - **Đường dẫn URL (`post_url`, `publisher_url`, `landing_page_url`):** Chỉ giữ URI tuyệt đối (có cả `scheme` và `netloc`).
  - **Số lượng tương tác (`like_count`, `comment_count`, `share_count`, `view_count`):** Ánh xạ từ `likes`, `comments`, `shares`, `views`; chấp nhận số nguyên $\ge 0$ hoặc chuỗi số nguyên; loại bỏ `bool` và bỏ trường thay vì ghi `null` khi thiếu dữ liệu.

---

### 2.2. Kafka Producer (`producer/`)

Bao gồm [`producer/__main__.py`](../producer/__main__.py), [`producer/ingestion.py`](../producer/ingestion.py) và `producer/checkpoint.py`.

#### Tham số CLI

| Cờ CLI | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `--input` | *(Bắt buộc)* | Đường dẫn tệp JSONL UTF-8 đầu vào (chỉ đọc tệp thông thường). |
| `--topic` | `posts.raw` | Kafka topic đích. |
| `--bootstrap-servers` | `KAFKA_BOOTSTRAP_SERVERS` hoặc `localhost:9092` | Danh sách Kafka broker. |
| `--dry-run` | `False` | Đọc và kiểm tra từ byte 0, không gửi tới Kafka và không ghi checkpoint. |
| `--replay` | `False` | Bỏ qua tiến độ cũ, phát lại từ byte 0 và ghi đè checkpoint khi Kafka xác nhận. |
| `--adapt` | `False` | Bật chuyển đổi từng dòng qua `to_post_event` (Post Event v0.2.0) trước khi gửi. |
| `--replay-run-id` | Tự sinh theo UTC (`run-YYYYMMDDTHHMMSSZ`) | Gán `replay_run_id` khi bật `--adapt`. |
| `--media-uri-prefix` | `None` | Tiền tố URI cho `media_items` khi bật `--adapt` (ví dụ `s3://posts-media/`). |

#### Cơ chế tin cậy & Checkpoint
- **Cấu hình Kafka Producer:** Bật `enable_idempotence=True`, `acks="all"`, `allow_auto_create_topics=False` và đồng bộ `.get(timeout=12)` cho từng bản ghi trước khi cập nhật checkpoint. Khóa bản tin (`key`) là `post_id` mã hóa UTF-8.
- **Quản lý tiến độ (`checkpoint.py`):**
  - Khóa tệp checkpoint bằng `fcntl` (vận hành trên môi trường POSIX: Linux / WSL / Docker).
  - Lưu `identity` (`st_dev`, `st_ino`), vị trí `offset` theo byte và hàm băm `digest` để phát hiện tệp bị thay thế hoặc cắt ngắn khi resume.
  - Nếu dòng cuối chưa kết thúc bằng `\n` (crawler đang ghi dở), producer tăng bộ đếm `deferred` và dừng an toàn thay vì làm hỏng bản tin.
- **Bộ đếm đầu ra:** `read`, `valid`, `sent`, `failed`, `skipped`, `deferred`.
- **Mã thoát (Exit code):**
  - `0`: Thành công, không có bản ghi lỗi.
  - `1`: Lỗi hệ thống / I/O / kết nối hoặc gửi Kafka / lỗi cập nhật checkpoint.
  - `2`: Hoàn tất không lỗi nghiêm trọng nhưng có bản ghi không hợp lệ bị bỏ qua (`skipped > 0`). Hai DAG `crawl_to_kafka` và `tiki_crawl_to_kafka` chạy producer với `--adapt --media-uri-prefix s3://posts-media/` (ghi đè qua `AIRFLOW_MEDIA_URI_PREFIX`) và chỉ ghi cảnh báo khi gặp mã này: bài không có chữ (khoảng 0,9% dữ liệu crawl thô) không thể thành Post Event, và checkpoint đã đi qua các dòng đó.

---

### 2.3. Spark Structured Streaming (`streaming/`)

Bao gồm [`streaming/job.py`](../streaming/job.py) và [`streaming/schema.py`](../streaming/schema.py).

- **Đọc luồng:** Dùng `spark.readStream.format("kafka")` (`org.apache.spark:spark-sql-kafka-0-10_2.13:4.3.0`) đọc từ topic `posts.raw`. Hỗ trợ `SPARK_KAFKA_JARS` cho môi trường offline.
- **Xử lý bản tin (`parse_messages`):**
  - Giữ lại toàn bộ Kafka metadata (`topic`, `partition`, `offset`, `timestamp`, `timestampType`, `key`) cùng `raw_value` gốc.
  - Áp dụng UDF `_parse_value` gọi `parse_record` để kiểm tra mỗi bản tin theo **Post Event v0.2.0** và phân loại thành `status = "valid"` hoặc `"invalid"` kèm `error_reason` và `error_field`. Các lý do lỗi: `null_kafka_value`, `invalid_utf8`, `malformed_json`, `expected_json_object`, `forbidden_field` (khóa nhãn như `label`, `claim_text` lọt vào luồng), `missing_required_field`, `invalid_field_type`, `invalid_field_value` (chuỗi rỗng, số âm), `unsupported_schema_version`, `blank_post_id`, `invalid_media_item`, `content_type_mismatch`, `invalid_unicode`, `integer_out_of_range`.
  - Bản tin hợp lệ được chiếu vào cột struct `event` gồm các trường của hợp đồng; `media_items` là `array<struct<type,path>>`. Khóa mở rộng ngoài hợp đồng được giữ trong `raw_value` nhưng không chiếu ra cột.
  - Ép `output` và `checkpoint` là hai thư mục tách biệt để bảo đảm khả năng khôi phục khi khởi động lại.

---

## 3. Hướng dẫn chạy nhanh & Kiểm thử

Chạy các lệnh sau từ thư mục gốc của repo (`secs_ad-violation-detection/`):

```bash
# 1. Chạy unit test cho Data Adapter (kiểm tra cả FormatChecker date-time & uri)
python -m unittest discover -s adapter -t . -v

# 2. Chạy unit test cho Producer (trên Linux / WSL / Docker)
python -m unittest discover -s producer -p "test_*.py" -v

# 3. Kiểm tra thử đầu vào JSONL (dry-run có chuẩn hóa Post Event v0.2.0)
python -m producer --input ../crawler/data/raw/posts.jsonl --dry-run --adapt --replay-run-id run-0001

# 4. Đẩy dữ liệu replay vào Kafka kèm URI media trên MinIO
python -m producer --input ../crawler/data/raw/posts.jsonl --replay --adapt --replay-run-id run-0001 --media-uri-prefix s3://posts-media/
```
