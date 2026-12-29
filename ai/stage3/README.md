# Stage 3: OCR / ASR Worker + vLLM Claim Decomposition (T13 / T14)

Module này nối phần **ASR PhoWhisper-small (`ai/asr/`)** và **OCR (`ocr_text`)** với **vLLM OpenAI API (`Qwen/Qwen2.5-7B-Instruct-AWQ`)** để trích xuất `atomic claims C1..Cn` trên server Linux GPU (không dùng Docker).

---

## 1. Cấu trúc module

- `infra/server/start_vllm.sh`, `stop_vllm.sh`: bật/tắt `vllm.entrypoints.openai.api_server` trên `127.0.0.1:8000` (tối ưu `--gpu-memory-utilization 0.60`, `--max-model-len 4096`, `--max-num-seqs 8` để chạy chung GPU 24GB với PhoWhisper).
- `ai/stage3/media_io.py`: đọc đường dẫn local hoặc tải `s3://posts-media/...` từ MinIO về file tạm và tự dọn sau khi xử lý.
- `ai/stage3/enrichment.py`: tái sử dụng `ocr_text` sẵn có (hoặc chạy EasyOCR nếu bật `--enable-live-ocr`) và chạy `ai.asr.transcribe` cho video `.mp4` với cache model theo process.
- `ai/stage3/claim_decomposer.py`: tách claim theo `--backend vllm` (JSON schema strict + parser chống markdown code-fence) hoặc `--backend rule`.
- `ai/stage3/tasks.py`: xử lý một bài bằng hàm Python thường (OCR/ASR rồi tách claim). Bước tách claim thử lại 2 lần, cách 3 giây, khi mất kết nối hoặc quá thời gian chờ.
- `ai/stage3/run_stage3.py`: CLI chạy lô JSONL, lần lượt từng bài.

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
- `PHOWHISPER_MODEL_DIR=../models/phowhisper-small-ct2`
- `VIETREGGUARD_MINIO_ENDPOINT=http://127.0.0.1:9000` (cùng `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`)

### Bước 3: Bật MinIO và vLLM Server
```bash
# 1. MinIO + Qdrant
bash infra/server/start.sh

# 2. vLLM Server (chờ ~1-3 phút lần đầu tải Qwen2.5-7B-Instruct-AWQ)
bash infra/server/start_vllm.sh

# Kiểm tra endpoint vLLM & VRAM
python -m ai.stage3.run_stage3 --check-vllm
nvidia-smi
```

### Bước 4: Chạy thử 10 bài
```bash
set -a; source .env; set +a
python -m ai.stage3.run_stage3 \
  --input data/pilot_100/pilot_100_posts.jsonl \
  --out-jsonl ai/outputs/pilot_100_vllm_claims.jsonl \
  --backend vllm \
  --limit 10 \
  --whisper-model-dir ../models/phowhisper-small-ct2
```

### Bước 5: Chạy hết, hoặc chạy tiếp lô bị ngắt
Giữ nguyên `--out-jsonl`, bỏ `--limit` và thêm `--resume`:
```bash
python -m ai.stage3.run_stage3 \
  --input data/pilot_100/pilot_100_posts.jsonl \
  --out-jsonl ai/outputs/pilot_100_vllm_claims.jsonl \
  --backend vllm \
  --whisper-model-dir ../models/phowhisper-small-ct2 \
  --max-consecutive-errors 5 \
  --resume
```

Để tắt vLLM khi nhường GPU cho task train khác:
```bash
bash infra/server/stop_vllm.sh
```

---

## 3. Kết quả, lỗi và chạy tiếp

- **File kết quả:** mỗi bài xong được ghi ngay vào `--out-jsonl`. File đã có dữ liệu mà thiếu `--resume` thì CLI báo lỗi, không ghi đè.
- **`--resume`:** bỏ qua bài đã có trong file kết quả, chạy lại bài lỗi tách claim và bài chưa làm. Đổi model hoặc `--backend` thì dùng `--out-jsonl` khác, vì CLI không kiểm tra cấu hình cũ.
- **File lỗi `<tên file ra>.errors.jsonl`** (ví dụ `pilot_100_vllm_claims.errors.jsonl`): mỗi dòng gồm `post_id`, `stage` (`ocr`, `asr`, `claims`), `error_type`, `failed_at`. File được ghi nối qua các lần chạy.
- **Lỗi OCR/ASR:** bài vẫn được ghi vào file kết quả và tính là thành công, nên `--resume` không chạy lại.
- **`--max-consecutive-errors`** (mặc định 5): dừng sớm khi từng đó bài liên tiếp lỗi tách claim, thường do vLLM đang tắt.
- **`--fallback-rule`:** vLLM lỗi thì tách claim bằng luật và ghi `claim_status=fallback_rule`. Bài đó tính là thành công, nên lô không dừng sớm khi vLLM tắt.

| Mã thoát | Ý nghĩa |
|---|---|
| 0 | Không có lỗi tách claim (có thể có lỗi OCR/ASR) |
| 1 | Có bài lỗi tách claim hoặc dừng sớm |
| 2 | Sai tham số, thiếu file đầu vào, file ra đã có dữ liệu hoặc bị hỏng, `post_id` thiếu hoặc trùng |
