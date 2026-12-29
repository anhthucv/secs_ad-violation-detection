# T29 · Spark Batch

> **Output chỉ dùng nội bộ, chưa đủ điều kiện công khai.** Job chỉ che SĐT, email và link Zalo. Tên người, địa chỉ, CCCD, ID và URL bài đăng vẫn còn.

T29 đọc JSONL dạng flat do crawler xuất, kiểm tra dữ liệu và media, lọc phạm vi, khử trùng lặp, che thông tin liên hệ và sinh vector dense BGE-M3. Spark lưu kết quả Parquet trên MinIO qua S3A. Facebook và TMĐT đi qua cùng một job. Cột `platform` giữ nguyên giá trị crawler, còn `source` là phạm vi khử trùng và thống kê: `facebook` (Facebook/Facebook Ads), Tiki, Shopee, Lazada, TikTok Shop và nền tảng khác mỗi nơi là một nguồn riêng, thiếu `platform` thì ghi `không xác định`. Khóa bản ghi là (`source`, `post_id`). Các cột `source`, `model_version` và `dataset_version` là tên mới của T29.

## Chuẩn bị

Dùng Python 3.12, Java 21 và chạy từ gốc repo. Spark 4.3.0 dùng chung dependency và cấu hình với `streaming/`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
export JAVA_HOME="$(/usr/libexec/java_home -v 21)"
python -m pip install -r dataset/t29/requirements.txt
python -m unittest discover -s dataset/t29/tests -v
```

Trên Linux, đặt `JAVA_HOME` theo JDK 21 đã cài. Test có fixture Facebook Ads và Tiki, Spark MLlib thật, Parquet local thật và encoder stub để kiểm tra wiring, schema và round-trip vector.

## Check và tiền xử lý local

Điền các đường dẫn JSONL thật và thư mục chứa media tương ứng. `--base` chấp nhận một giá trị dùng chung hoặc một giá trị cho mỗi `--input`. Media tương đối được tính từ base. Job đọc từng JSONL UTF-8, hỗ trợ BOM. Trong cùng `source`, thứ tự các `--input` rồi thứ tự dòng trong file quyết định bản ghi được giữ khi trùng nội dung.

```bash
export T29_FACEBOOK_JSONL=/path/to/facebook/raw/posts.jsonl
export T29_ECOMMERCE_JSONL=/path/to/ecommerce/raw/posts.jsonl
export T29_FACEBOOK_BASE=/path/to/facebook
export T29_ECOMMERCE_BASE=/path/to/ecommerce
export T29_DATASET_VERSION=dataset-v1

T29_LOCAL="$(mktemp -d)"
python -m dataset.t29.job \
  --input "$T29_FACEBOOK_JSONL" --input "$T29_ECOMMERCE_JSONL" \
  --base "$T29_FACEBOOK_BASE" --base "$T29_ECOMMERCE_BASE" \
  --dataset-version "$T29_DATASET_VERSION" \
  --output "$T29_LOCAL/run" --preprocess-only

python -m dataset.t29.verify --output "$T29_LOCAL/run" --preprocess-only
```

Dùng `--check-only` thay cho `--preprocess-only` và chọn output mới nếu chỉ cần bước check. Khi có manifest gốc của từng input, thêm `--compare-manifest /path/to/facebook-manifest.csv --compare-manifest /path/to/ecommerce-manifest.csv`. CSV dùng header `path,size` và chấp nhận hàng `__rows__` từ script 1. So sánh manifest tìm các file dưới `<base>/data/media` theo quy tắc gốc. Media rỗng, thiếu hoặc JSONL lỗi làm bước check thất bại với mã thoát 1. Khi chưa có file media, thêm `--allow-missing-media`: file thiếu vẫn được ghi `missing` trong `media_manifest/` và đếm trong `input_checks/`, job chạy tiếp và không bài nào bị loại vì thiếu media. Dấu `\` trong `media_path` được đổi thành `/` khi kiểm tra. `media_path` là danh sách thì từng đường dẫn được kiểm tra riêng, URL web ghi `external` và không tính là thiếu. Cột `media_path` của `posts/` khi đó chứa mảng JSON dạng chuỗi, `record_json` giữ danh sách gốc. ID lặp và media thừa được đếm như ở script 1.

Nếu media_path trong file chứa URI `s3://` hoặc `s3a://` và các đường dẫn CLI đều local, thêm `--minio-media` và nạp cấu hình S3A ở phần dưới. Job kiểm tra kích thước object qua S3A. Với base `s3a://bucket/prefix`, path tương đối được nối vào prefix đó.

## Chạy đầy đủ với BGE-M3 và MinIO

Cần snapshot BAAI/bge-m3 đầy đủ đã có sẵn trên máy và bucket MinIO đã được cấp quyền. Job tái sử dụng encoder T15 với pooling CLS, L2 normalization và tối đa 1024 token. Mỗi lần chỉ nạp một model trong một Spark worker. Trên máy 8 GB, bắt đầu với batch size 1 sau khi kiểm tra RAM và ổ đĩa. `--model-revision` là commit hash đủ 40 ký tự của snapshot, không nhận `latest` hay `main`. Job đối chiếu hash với metadata Hugging Face trong thư mục model nếu có và cảnh báo nếu không có. Cột `model_version` lưu `BAAI/bge-m3@<commit>`. Thiếu trọng số, `torch` hoặc `transformers` thì job dừng trước khi mở Spark.

```bash
python -m pip install -r dataset/t29/requirements-embedding.txt

export T29_MODEL_PATH=/path/to/bge-m3/snapshot
export T29_MODEL_REVISION=40-character-commit-hash
export T29_MINIO_ENV=/path/to/private-minio.env
set -a
source "$T29_MINIO_ENV"
set +a

export T29_BUCKET=approved-t29-bucket
export T29_OUTPUT="s3a://${T29_BUCKET}/t29/$(date -u +%Y%m%dT%H%M%SZ)-$$"

python -m dataset.t29.job \
  --input "$T29_FACEBOOK_JSONL" --input "$T29_ECOMMERCE_JSONL" \
  --base "$T29_FACEBOOK_BASE" --base "$T29_ECOMMERCE_BASE" \
  --dataset-version "$T29_DATASET_VERSION" \
  --model-path "$T29_MODEL_PATH" --model-revision "$T29_MODEL_REVISION" \
  --device cpu --batch-size 1 --output "$T29_OUTPUT"

python -m dataset.t29.verify --output "$T29_OUTPUT"
```

File môi trường riêng cần cung cấp `VIETREGGUARD_MINIO_ENDPOINT`, `AWS_ACCESS_KEY_ID` và `AWS_SECRET_ACCESS_KEY`, có thể thêm `AWS_REGION`. Với MinIO local theo T07, API mặc định ở `http://127.0.0.1:9000`. Có thể cung cấp `SPARK_S3A_JARS` như luồng SPARK-04 nếu máy đã có các JAR tương thích Hadoop 3.5.0. Spark sẽ tải connector và AWS SDK bundle (vài trăm MB) từ Maven khi biến này vắng mặt. Thiếu biến MinIO thì job nêu tên biến và dừng. Job từ chối ghi vào bucket `posts-media`. Dùng một prefix riêng cho mỗi lần chạy. Job từ chối prefix đã tồn tại. Nếu job bị gián đoạn, dùng prefix mới khi chạy lại và chỉ đọc kết quả có `run_summary` hoàn tất.

Trong Console MinIO T07, cổng local mặc định 9001, mở **Buckets** → bucket T29 → prefix tương ứng. Xem file `part-*.parquet` trong `posts/` và các bảng chẩn đoán. Lệnh `verify` đọc trực tiếp Parquet từ cùng đích S3A, kiểm tra các bảng, đối chiếu ID và provenance với `decisions`, kiểm tra vector và in thống kê.

## Chạy BGE-M3 trên Google Colab

Dùng khi máy local không đủ ổ đĩa hoặc RAM. `export` tạo gói từ một output `--preprocess-only`, notebook tạo vector bằng `Encoder` nguyên bản của T15, `merge` kiểm tra rồi ghép vector theo (`source`, `post_id`, SHA-256 của text đã che) thành output mới và chạy `verify`. 

```bash
python -m dataset.t29.colab export --run /path/to/preprocess-run --package /path/outside/repo/colab
python -m dataset.t29.colab merge --run /path/to/preprocess-run --vectors /path/to/t29_vectors.npz --output /path/to/new-run
```

Trên GPU, `Encoder` chạy float16, còn CPU chạy float32. `run_summary` lưu thiết bị, kiểu số và phiên bản thư viện ở `embedding_runtimes`, số bài bị cắt ở `truncated_posts`. `merge` chỉ ghi thư mục local.

## Đối chiếu từng bước

| Công đoạn | Kiểm tra | PASS / FAIL |
|---|---|---|
| Check | `input_checks/`, `media_manifest/`, `invalid_records/` khi lỗi | PASS nếu tất cả `passed=true`, media tham chiếu có kích thước dương và manifest khớp khi được cung cấp. FAIL nếu thiếu/rỗng media, JSONL lỗi hoặc manifest lệch. |
| Scope | `decisions/` theo `status`, `reject_reason`, `product_category` | PASS nếu nhóm giữ/loại và thứ tự ưu tiên lý do khớp script 2. Bài không có chữ nhưng có media mang mã `rong_can_ocr`. |
| Dedup | `decisions/` với `status=duplicate`, `dup_of`, `dup_of_input_index`, `dup_of_line_number` | PASS nếu MinHash tạo ứng viên trong cùng `source`, chỉ loại khi khóa sau khi gộp khoảng trắng và hạ chữ thường giống hệt, và luôn giữ dòng đầu. Bản trùng giữa hai `source` được giữ cả hai và đếm ở `cross_source_duplicate_groups`/`cross_source_duplicate_rows` trong summary. Cùng (`source`, `post_id`) nhưng khác nội dung cũng được giữ và liệt kê ở `id_conflicts/`. FAIL nếu bỏ sót bản sao chính xác hoặc gộp biến thể khác khóa. `duplicate_only_media` trong summary cho biết số đường dẫn chỉ được bài trùng tham chiếu theo quy tắc script 3. |
| Anonymize | `posts/`, đối chiếu `post_text`, `phone_masks`, `email_masks`, `zalo_masks` với dòng nguồn | PASS nếu che đúng số điện thoại, email và link Zalo, gồm chữ số Unicode mà script 4 nhận diện. Quy tắc script 4 áp dụng cho mọi trường chữ, gồm `claim_text`, `evidence_excerpt` và trường mở rộng trong `record_json`. ID, đường dẫn, URL, ngày và nhãn giữ nguyên để không làm hỏng dãy số. Ba cột `*_masks` chỉ đếm trong `post_text`. Tên người, địa chỉ và CCCD chưa được che, đúng giới hạn của script 4. |
| BGE-M3 | `posts/` và `verify` | PASS tích hợp khi chạy với snapshot thật, mỗi dòng giữ lại có `array<float>` 1024 chiều, hữu hạn, norm L2 lệch tối đa 0,001, `model_version` và `dataset_version` phù hợp. Dữ liệu đầu vào của encoder chỉ là `post_text` đã che. |
| Parquet | `run_summary/` và `verify` trên đích `s3a://` | PASS MinIO khi job ghi và đọc lại từ MinIO thật, xác nhận schema kiểu cột, số lượng, ID và toàn bộ giá trị hàng, gồm vector. Job đối chiếu dữ liệu trước ghi với dữ liệu đọc lại trước khi công bố summary. |
| Nguồn và nhãn | `source_statistics/` (đầu vào, sau check, sau scope, sau dedup; `level=source` là từng nguồn, `level=platform` tách `facebook`/`facebookads`, `level=group` là tổng TMĐT), `removal_reasons/`, `statistics/` hoặc kết quả `verify` | PASS nếu tổng theo stage khớp `decisions` và `posts`. Dùng `platform` để công bố theo nền tảng hoặc `source` để tổng hợp theo nguồn. `row_count` đếm dòng, `distinct_post_ids` đếm ID khác nhau trong từng nhóm. |

`decisions` có một dòng cho mỗi dòng trong input đã qua bước check thành công, cùng `input_index`, `source_file` và `line_number` để truy về bản ghi gốc. Khi check thất bại, job dừng ở chẩn đoán đầu vào. `posts` giữ bản ghi đã xử lý dưới các cột phẳng và `record_json` để bảo toàn trường mở rộng và kiểu nhãn gốc. `label` dùng để đọc, `label_json` phân biệt kiểu nguồn và để null khi thiếu nhãn. T29 giữ nguyên nhãn đầu vào và đếm các nhóm nhãn hiện có. Với dataset nhiều claim trên cùng bài, dùng `distinct_post_ids` theo nhóm nhãn và công bố rõ một bài có thể thuộc nhiều nhóm. Phân loại `product_category` ở bước scope là nhóm sản phẩm, còn `label` là nhãn được bàn giao.

## Nghiệm thu dữ liệu thật

Dùng JSONL Facebook từ T01, JSONL TMĐT từ T30, media và URI hoặc manifest từ T09. Xác nhận mỗi nguồn có dữ liệu thật và có bài vượt qua lọc trước khi nghiệm thu embedding. Số liệu từ fixture dùng cho kiểm thử phần mềm. Số liệu công bố lấy từ `statistics` của lần chạy trên dataset thật.
