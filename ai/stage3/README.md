# Stage 3: OCR / ASR Worker + vLLM Claim Decomposition (T13 / T14)

Module này nối phần **ASR PhoWhisper-small (`ai/asr/`)** và **OCR (`ocr_text`)** với **Celery GPU Worker** và **vLLM OpenAI API (`Qwen/Qwen2.5-7B-Instruct-AWQ`)** để trích xuất `atomic claims C1..Cn` trên server Linux GPU (không dùng Docker).

---

## 1. Cấu trúc module

- `infra/server/start_vllm.sh`, `stop_vllm.sh`: bật/tắt `vllm.entrypoints.openai.api_server` trên `127.0.0.1:8000` (tối ưu `--gpu-memory-utilization 0.60`, `--max-model-len 4096`, `--max-num-seqs 8` để chạy chung GPU 24GB với PhoWhisper).
- `ai/stage3/media_io.py`: đọc đường dẫn local hoặc tải `s3://posts-media/...` từ MinIO về file tạm và tự dọn sau khi xử lý.
- `ai/stage3/enrichment.py`: tái sử dụng `ocr_text` sẵn có (hoặc chạy EasyOCR nếu bật `--enable-live-ocr`) và chạy `ai.asr.transcribe` cho video `.mp4` với cache model theo process.
- `ai/stage3/claim_decomposer.py`: tách claim theo `--backend vllm` (JSON schema strict + parser chống markdown code-fence) hoặc `--backend rule`.
- `ai/stage3/celery_app.py` & `ai/stage3/tasks.py`: Celery app (`worker_concurrency=1`, queue `stage3.gpu` và `stage3.claims`) + 3 task `stage3.enrich_media`, `stage3.decompose_claims`, `stage3.process_post`.
- `ai/stage3/run_stage3.py`: CLI chạy batch JSONL theo `--mode local` hoặc `--mode celery`.

---

## 2. Cài đặt & chạy thật trên Server Linux GPU

### Bước 1: Cài thư viện trong conda env GPU
```bash
conda activate se363   # hoặc env GPU của server
pip install -r ai/stage3/requirements.txt
pip install -r ai/asr/requirements.txt
pip install vllm
```

### Bước 2: Cấu hình `.env` trên server
Bổ sung từ `.env.example` các biến Stage 3:
- `SE363_SERVICES_DIR=/mnt/hdd2/.../services`
- `VLLM_MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ`
- `VLLM_GPU_MEMORY_UTILIZATION=0.60`
- `CELERY_BROKER_URL=redis://127.0.0.1:6379/1`
- `CELERY_RESULT_BACKEND=redis://127.0.0.1:6379/2`
- `PHOWHISPER_MODEL_DIR=../models/phowhisper-small-ct2`
- `VIETREGGUARD_MINIO_ENDPOINT=http://127.0.0.1:9000` (cùng `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`)

### Bước 3: Bật Redis, MinIO và vLLM Server
```bash
# 1. MinIO + Qdrant
bash infra/server/start.sh

# 2. Redis (nếu server chưa chạy redis-server)
redis-server --daemonize yes --port 6379

# 3. vLLM Server (chờ ~1-3 phút lần đầu tải Qwen2.5-7B-Instruct-AWQ)
bash infra/server/start_vllm.sh

# Kiểm tra endpoint vLLM & VRAM
python -m ai.stage3.run_stage3 --check-vllm
nvidia-smi
```

### Bước 4: Test nhanh chế độ local (chưa cần qua Celery)
```bash
python -m ai.stage3.run_stage3 \
  --input data/pilot_100/pilot_100_posts.jsonl \
  --out-jsonl ai/outputs/pilot_100_vllm_claims.jsonl \
  --mode local \
  --backend vllm \
  --limit 10 \
  --whisper-model-dir ../models/phowhisper-small-ct2
```

### Bước 5: Chạy Celery Worker thật & gửi job qua Redis
```bash
# Terminal 1: bật Celery Worker (--pool=solo an toàn nhất cho CUDA / CTranslate2)
set -a; source .env; set +a
celery -A ai.stage3.celery_app:app worker \
  -Q stage3.gpu,stage3.claims \
  --pool=solo -c 1 --loglevel=INFO

# Terminal 2: đẩy job và thu kết quả JSONL
set -a; source .env; set +a
python -m ai.stage3.run_stage3 \
  --input data/pilot_100/pilot_100_posts.jsonl \
  --out-jsonl ai/outputs/pilot_100_celery_vllm_claims.jsonl \
  --mode celery \
  --backend vllm \
  --limit 20 \
  --whisper-model-dir ../models/phowhisper-small-ct2 \
  --fallback-rule
```

Để tắt vLLM khi nhường GPU cho task train khác:
```bash
bash infra/server/stop_vllm.sh
```
