# Hạ tầng (T07)

Hai môi trường dùng chung một bộ phiên bản dịch vụ và cùng một file `.env` (sao từ `.env.example` ở gốc repo):

| Môi trường | Cách chạy | Dịch vụ |
|---|---|---|
| Máy cá nhân (có Docker) | `compose.kafka.yaml`, `compose.storage.yaml`, `compose.airflow.yaml` | Kafka, MinIO, Redis, Qdrant, Neo4j (profile `knowledge`), Airflow |
| Server dùng chung (không có Docker) | `server/build_minio.sh`, `server/start.sh`, `server/stop.sh` | MinIO, Qdrant, Neo4j (khi đặt `NEO4J_PASSWORD`) |

Mọi cổng chỉ mở ở `127.0.0.1`. Từ máy cá nhân, truy cập dịch vụ trên server qua SSH tunnel, ví dụ `ssh -L 9000:localhost:9000 -L 6333:localhost:6333 -L 7474:localhost:7474 -L 7687:localhost:7687 <user>@<server>`. Neo4j Browser mở ở `http://127.0.0.1:7474`.

## MinIO tự build

Từ năm 2026, MinIO không còn phát hành bản binary mã nguồn mở (`dl.min.io` trả về `410 Gone`) và kho mã đã được lưu trữ. Repo build commit cuối cùng `7aac2a2`, giấy phép AGPL-3.0, không còn bản vá bảo mật; vì vậy MinIO chỉ được mở ở `127.0.0.1`. `Dockerfile.minio` và `server/build_minio.sh` build cùng một commit.

## Máy cá nhân

Chạy từ thư mục gốc repo:

```bash
cp .env.example .env                      # rồi đặt mật khẩu thật
docker compose --env-file .env -f infra/compose.kafka.yaml up -d --wait
docker compose --env-file .env -f infra/compose.storage.yaml up -d --wait
docker compose --env-file .env -f infra/compose.storage.yaml --profile knowledge up -d --wait   # thêm Neo4j
docker compose --env-file .env -f infra/compose.airflow.yaml up -d --build
```

`--wait` chờ đến khi mọi healthcheck chuyển sang healthy. Lần đầu, `compose.storage.yaml` build image MinIO mất vài phút.

## Server

1. Trong `.env` trên server, đặt `SE363_SERVICES_DIR` (thư mục chứa binary, dữ liệu, log và pid, nằm ngoài repo) cùng `MINIO_ROOT_USER`, `MINIO_ROOT_PASSWORD`. Muốn chạy Neo4j thì đặt thêm `NEO4J_PASSWORD` (ít nhất 8 ký tự) và chạy `start.sh` trong conda env có OpenJDK 17 hoặc 21 (env `se363` đã có).
2. Build MinIO một lần (cần Go >= 1.24, cài qua conda, không cần root):

   ```bash
   conda create -p ~/envs/go -c conda-forge go -y
   export PATH=~/envs/go/bin:$PATH
   bash infra/server/build_minio.sh
   ```

3. Bật và tắt dịch vụ. `start.sh` tự tải Qdrant (bản musl tĩnh) và Neo4j Community ở lần đầu, chạy lại không bật trùng tiến trình. Lần cài Neo4j đầu tiên đặt mật khẩu từ `NEO4J_PASSWORD` và cố định cổng trong `$SE363_SERVICES_DIR/neo4j/conf/neo4j.conf`:

   ```bash
   bash infra/server/start.sh
   bash infra/server/stop.sh
   ```

   Nếu đã có Neo4j bật tay từ tarball, tắt nó trước (`bin/neo4j stop` trong thư mục cài đặt). Neo4j cũ giữ cổng 7474 thì `start.sh` vẫn báo healthy dù bản mới không khởi động được.

## Sự cố trên server

| Triệu chứng | Nguyên nhân | Cách xử lý |
|---|---|---|
| `ImportError: ... _sqlite3 ... undefined symbol: sqlite3_deserialize` khi import `qdrant_client`, vLLM, Celery | Env conda chỉ có `libsqlite3.so.3.55.0`, thiếu symlink `libsqlite3.so.0`, nên Python nạp libsqlite3 cũ của hệ thống | `ln -s libsqlite3.so.3.55.0 $CONDA_PREFIX/lib/libsqlite3.so.0`, hoặc tạm thời `export LD_PRELOAD=$CONDA_PREFIX/lib/libsqlite3.so.3.55.0` |
| vLLM: `EngineCore failed to start`, phía trên là `ninja ... flashinfer ... sampling` lỗi | FlashInfer không JIT-compile được kernel sampling trong env | Đặt `VLLM_USE_FLASHINFER_SAMPLER=0` trong `.env` (có sẵn trong `.env.example`) |
| vLLM hết bộ nhớ hoặc chạy nhầm card | Server có job GPU của người khác (ví dụ một vLLM ở cổng 8100 dùng 95% VRAM của một card); không tắt job đó | Xem `nvidia-smi`, rồi `export CUDA_DEVICE_ORDER=PCI_BUS_ID` và `VLLM_CUDA_VISIBLE_DEVICES=<card trống> bash infra/server/start_vllm.sh` |
| `set: pipefail: invalid option name` | File `.sh` bị đổi sang CRLF khi sửa hoặc chép từ Windows | `sed -i 's/\r$//' infra/server/*.sh` |
| Lỗi thật của vLLM bị cắt khỏi log mà script in ra | Script chỉ in 40 dòng cuối, lỗi gốc nằm ở tiến trình `EngineCore` | Chạy `python -m vllm.entrypoints.openai.api_server ...` trực tiếp ở terminal và lọc dòng `ERROR` |

Dịch vụ bật bằng `nohup` không tự chạy lại khi server khởi động lại; chạy lại `start.sh` và `start_vllm.sh`.

## Nạp dữ liệu

```bash
# Media lên MinIO (T09), chạy từ data_claw/ với biến VIETREGGUARD_MINIO_ENDPOINT, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY
python scripts/5_upload_media.py data/media
# Dictionary cho Spark S2, với biến VIETREGGUARD_REDIS_URL
python -m streaming.dictionary streaming/dictionaries/dictionary-v1.json
```
