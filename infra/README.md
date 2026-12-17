# Hạ tầng (T07)

Hai môi trường dùng chung một bộ phiên bản dịch vụ và cùng một file `.env` (sao từ `.env.example` ở gốc repo):

| Môi trường | Cách chạy | Dịch vụ |
|---|---|---|
| Máy cá nhân (có Docker) | `compose.kafka.yaml`, `compose.storage.yaml`, `compose.airflow.yaml` | Kafka, MinIO, Redis, Qdrant, Neo4j (profile `knowledge`), Airflow |
| Server dùng chung (không có Docker) | `server/build_minio.sh`, `server/start.sh`, `server/stop.sh` | MinIO, Qdrant |

Mọi cổng chỉ mở ở `127.0.0.1`. Từ máy cá nhân, truy cập dịch vụ trên server qua SSH tunnel, ví dụ `ssh -L 9000:localhost:9000 -L 6333:localhost:6333 <user>@<server>`.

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

1. Trong `.env` trên server, đặt `SE363_SERVICES_DIR` (thư mục chứa binary, dữ liệu, log và pid, nằm ngoài repo) cùng `MINIO_ROOT_USER`, `MINIO_ROOT_PASSWORD`.
2. Build MinIO một lần (cần Go >= 1.24, cài qua conda, không cần root):

   ```bash
   conda create -p ~/envs/go -c conda-forge go -y
   export PATH=~/envs/go/bin:$PATH
   bash infra/server/build_minio.sh
   ```

3. Bật và tắt dịch vụ. `start.sh` tự tải Qdrant (bản musl tĩnh) ở lần đầu, chạy lại không bật trùng tiến trình:

   ```bash
   bash infra/server/start.sh
   bash infra/server/stop.sh
   ```

## Nạp dữ liệu

```bash
# Media lên MinIO (T09), chạy từ data_claw/ với biến VIETREGGUARD_MINIO_ENDPOINT, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY
python scripts/5_upload_media.py data/media
# Dictionary cho Spark S2, với biến VIETREGGUARD_REDIS_URL
python -m streaming.dictionary streaming/dictionaries/dictionary-v1.json
```
