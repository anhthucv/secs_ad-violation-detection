# Stage 5 Tier-A PhoBERT Classifier (T19)

Fine-tune `vinai/phobert-base-v2` làm bộ lọc nhanh **Tầng A** của kiến trúc Cascade:
- `p_flag < tau` → chốt nhanh `COMPLIANT` ngay trên **CPU ONNX**.
- `p_flag >= tau` → đẩy sang **Tầng B** (`Dual-RAG + LangGraph + vLLM`).
- Ngưỡng `tau` được hiệu chỉnh tự động trên `dev` để đạt **`Recall >= 0.95`**, tối ưu tỷ lệ xử lý ở Tầng A mà không bỏ sót quảng cáo vi phạm.

---

## 1. Dữ liệu dùng để fine-tune

`load_claim_split` hỗ trợ trực tiếp cả `.jsonl` lẫn `.csv`:
1. **Chạy demo ngay (hiện có sẵn):**
   - `data/pilot_100/splits_70_15_15/train.jsonl` (385 claims / 70 bài)
   - `data/pilot_100/splits_70_15_15/dev.jsonl` (81 claims / 15 bài)
   - `data/pilot_100/splits_70_15_15/test.jsonl` (80 claims / 15 bài)
2. **Chạy full khi có Silver `T18`:** chỉ cần trỏ `--train ai/outputs/silver_train_claims.jsonl` (giữ nguyên `--dev` & `--test` đóng băng của `T12`).

---

## 2. Chạy trên Server Linux GPU

```bash
conda activate se363
cd /mnt/hdd2/trung/projects/new_users/Nghia/secs_ad-violation-detection

# Kiểm tra thư viện ONNX đã có đủ chưa
python -m pip install -r ai/stage5/requirements.txt

# Lưu ý: nếu dùng GPU 0 đang bật vLLM thì tắt vLLM hoặc chọn GPU trống (ví dụ GPU 1)
export CUDA_VISIBLE_DEVICES=1

# 1. Fine-tune PhoBERT + hiệu chỉnh ngưỡng tau (Recall >= 0.95)
python -m ai.stage5.train_tier_a \
  --train data/pilot_100/splits_70_15_15/train.jsonl \
  --dev data/pilot_100/splits_70_15_15/dev.jsonl \
  --test data/pilot_100/splits_70_15_15/test.jsonl \
  --out-dir ai/checkpoints/phobert-tier-a-v0.1.0 \
  --segmenter-dir /mnt/hdd2/trung/projects/new_users/Nghia/cache/vncorenlp \
  --epochs 6 --batch-size 16 --fp16

# 2. Xuất ONNX + kiểm tra parity + đo tốc độ CPU
python -m ai.stage5.export_onnx \
  --checkpoint-dir ai/checkpoints/phobert-tier-a-v0.1.0 \
  --bundle-dir /mnt/hdd2/trung/projects/new_users/Nghia/models/phobert-tier-a-v0.1.0 \
  --segmenter-dir /mnt/hdd2/trung/projects/new_users/Nghia/cache/vncorenlp

# 3. Smoke test & kiểm chứng bundle ONNX trên tập test bằng CPU
python -m ai.stage5.inference \
  --bundle /mnt/hdd2/trung/projects/new_users/Nghia/models/phobert-tier-a-v0.1.0 \
  --input-jsonl data/pilot_100/splits_70_15_15/test.jsonl
```

Báo cáo ngưỡng `tau` và tỷ lệ ca đẩy sang Tầng B được xuất tại:
- `ai/checkpoints/phobert-tier-a-v0.1.0/calibration_report.md` (và `.json`)
- `<bundle_dir>/calibration_report.md`

---

## 3. Quy trình đầy đủ Gold 1000 (PhoBERT 3-seed + Model so sánh + TF-IDF + B2 + ONNX)

```bash
conda activate se363
cd /mnt/hdd2/trung/projects/new_users/Nghia/secs_ad-violation-detection

python -m pip install -r ai/stage5/requirements.txt

# Chạy toàn bộ 7 bước (mặc định dùng GPU 1, model so sánh uitnlp/visobert):
GPU_ID=1 ALT_MODEL=uitnlp/visobert bash infra/server/run_stage5_experiments.sh

# Hoặc đổi model so sánh sang XLM-RoBERTa:
# GPU_ID=1 ALT_MODEL=FacebookAI/xlm-roberta-base bash infra/server/run_stage5_experiments.sh
```

Script tự động:
1. Kiểm tra/chia tập `data/gold_1000/splits_70_15_15/` (`583` bài, `5,724` claims, `34` bài holdout ngoài `train`, kèm `post_{train,dev,test}.jsonl`).
2. Fine-tune `vinai/phobert-base-v2` với 3 seed (`42`, `100`, `2026`).
3. Fine-tune model so sánh (`--model-name`, mặc định `uitnlp/visobert`, `--segmentation identity`).
4. Train baseline `TF-IDF + LinearSVM` và `TF-IDF + LogReg` (`ai.stage5.train_tfidf`).
5. Train Baseline B2 `post_phobert` trên `post_{train,dev,test}.jsonl` (`--max-length 256 --batch-size 8 --grad-accum 2`).
6. Xuất bảng tổng hợp `mean ± std` (`ai/checkpoints/gold1000_stage5/comparison/tier_a_comparison.md`) và chọn seed tốt nhất **trên `dev`**.
7. Xuất 2 bundle ONNX CPU (`phobert-tier-a-v1.0.0`, `post-phobert-b2-v1.0.0`) và verify inference trên tập `test`.
