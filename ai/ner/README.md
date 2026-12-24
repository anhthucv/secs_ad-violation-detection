# T06 — PhoBERT-NER ONNX Bundle (`vinai/phobert-base-v2` + `vncorenlp`)

Bộ script đóng gói model **PhoBERT-NER ONNX** phục vụ bước NER trong Spark Structured Streaming ([`streaming/ner.py`](../../streaming/ner.py) & [`streaming/spark_ner.py`](../../streaming/spark_ner.py)) với 2 loại thực thể: `PRODUCT` và `ACTIVE_INGREDIENT`.

## 1. Cấu trúc module (`ai/ner/`)

- `constants.py`: Danh sách 5 nhãn BIO (`O`, `B-PRODUCT`, `I-PRODUCT`, `B-ACTIVE_INGREDIENT`, `I-ACTIVE_INGREDIENT`), `max_tokens=256`, `pad_id=1`.
- `lexicons.py` & `build_silver_dataset.py`: Chuẩn hóa bằng `streaming.normalization.normalize` + `dictionary-v1.json`, trích nhãn Silver (`Tiki` metadata + từ điển hoạt chất + cụm sản phẩm FB/Tiki), chia `train/dev/test` tách theo `post_id`.
- `phobert_tokenizer.py`: Chuyển `vocab.txt` + `bpe.codes` của `vinai/phobert-base-v2` sang `tokenizer.json` (Rust `tokenizers`) và đối chiếu khớp ID với `AutoTokenizer`.
- `train_phobert_ner.py`: Fine-tune `vinai/phobert-base-v2` trên GPU (dùng đúng VnCoreNLP `wseg` + `segmented_positions` như lúc Spark infer).
- `export_onnx.py`: Xuất `model.onnx` **1 file duy nhất** với dynamic `[batch_size, sequence_length]` + kiểm tra sai số PyTorch vs ONNX Runtime CPU (tùy chọn `--quantize-int8`).
- `pack_bundle.py`: Gom `model.onnx`, `tokenizer.json`, `segmenter/` (chỉ lấy asset `wseg`, cấm symlink) và sinh `manifest.json` đủ `sha256`, rồi tự kiểm bằng `verified_bundle()`.
- `verify_bundle.py`: Kiểm tra `verified_bundle()` + chạy `OnnxEngine` 1-thread CPU và đo latency (mục tiêu `< 200 ms/bài`).

## 2. Chạy toàn bộ luồng build trên server Linux

Đặt cache HuggingFace/VnCoreNLP ra `/mnt/hdd2/...` để không đầy home quota:

```bash
# 1. Tạo env GPU để train + export (1 lần)
conda create -n se363-ner-train python=3.12 -y
conda activate se363-ner-train
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r ai/ner/requirements-train.txt

export HF_HOME=/mnt/hdd2/trung/projects/new_users/Nghia/cache/hf
export TORCH_HOME=/mnt/hdd2/trung/projects/new_users/Nghia/cache/torch

# 2. Sinh dữ liệu Silver NER từ dữ liệu FB + Tiki đã clean
python -m ai.ner.build_silver_dataset \
  --tiki data/data_tiki/cleaned/tiki_cleaned_dedup.jsonl \
  --fb data/data_fb/cleaned/fb_cleaned_scoped_dedup.jsonl \
  --out-dir ai/outputs/silver_ner

# 3. Fine-tune PhoBERT-base-v2 + VnCoreNLP trên GPU (yêu cầu Java)
python -m ai.ner.train_phobert_ner \
  --data-dir ai/outputs/silver_ner \
  --out-dir ai/checkpoints/phobert-ner-v0.1.0 \
  --segmenter-dir /mnt/hdd2/trung/projects/new_users/Nghia/cache/vncorenlp \
  --epochs 6 --batch-size 16 --fp16

# 4. Export single-file ONNX + tokenizer.json (thêm --quantize-int8 nếu muốn nén ~4x chạy CPU nhanh hơn)
python -m ai.ner.export_onnx \
  --checkpoint-dir ai/checkpoints/phobert-ner-v0.1.0/best_model \
  --out-dir ai/checkpoints/phobert-ner-v0.1.0/onnx

# 5. Đóng gói bundle chuẩn + SHA-256 + verified_bundle()
python -m ai.ner.pack_bundle \
  --model-onnx ai/checkpoints/phobert-ner-v0.1.0/onnx/model.onnx \
  --tokenizer-json ai/checkpoints/phobert-ner-v0.1.0/onnx/tokenizer.json \
  --segmenter-dir /mnt/hdd2/trung/projects/new_users/Nghia/cache/vncorenlp \
  --out-dir /mnt/hdd2/trung/projects/new_users/Nghia/models/phobert-ner-v0.1.0 \
  --version phobert-ner-v0.1.0

# 6. Test CPU runtime giống Spark worker (khuyến nghị test trong env Spark)
python -m ai.ner.verify_bundle \
  /mnt/hdd2/trung/projects/new_users/Nghia/models/phobert-ner-v0.1.0 \
  --sample-jsonl data/data_fb/cleaned/fb_cleaned_scoped_dedup.jsonl --limit 32
```

Khi verify xong, truyền `--model-bundle /mnt/hdd2/.../models/phobert-ner-v0.1.0` vào `python -m streaming.pipeline`.
