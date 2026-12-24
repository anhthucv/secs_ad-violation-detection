# Evaluation Harness (T26)

Khung đánh giá chuẩn cho 4 cấu hình trên tập Gold `test.jsonl`:
- `single_llm`: chỉ dùng vLLM `Qwen2.5-7B-Instruct-AWQ`.
- `single_rag`: gọi FastAPI RAG (`mode=single_rag`, vector + BM25) + vLLM.
- `dual_rag`: gọi FastAPI RAG (`mode=dual_rag`, Qdrant + Neo4j KG + BM25) + vLLM.
- `cascade`: chạy **T19 PhoBERT ONNX CPU** trước (`p_flag < tau` chốt `COMPLIANT` với `0` token GPU) → ca nghi ngờ mới đẩy sang Tầng B (`T20` LangGraph + `T21` Guardrail).

---

## 1. Chạy ngay phần đã có (Single LLM + Cascade với Tier A)

```bash
# 1. Đảm bảo vLLM server đang chạy (bash infra/server/start_vllm.sh)
python -m eval.run_benchmark \
  --gold data/pilot_100/splits_70_15_15/test.jsonl \
  --systems single_llm cascade \
  --tier-a-bundle /mnt/hdd2/trung/projects/new_users/Nghia/models/phobert-tier-a-v0.1.0 \
  --out-dir eval/outputs_demo
```

---

## 2. Chạy đầy đủ cả 4 hệ thống 1 lệnh (`--in-process`, chỉ cần vLLM Server)

```bash
python -m eval.run_benchmark \
  --gold data/pilot_100/splits_70_15_15/test.jsonl \
  --systems single_llm single_rag dual_rag cascade \
  --in-process \
  --tier-a-bundle /mnt/hdd2/trung/projects/new_users/Nghia/models/phobert-tier-a-v0.1.0 \
  --out-dir eval/outputs_full
```

Hoặc chạy qua các HTTP service tách rời (`T17` + `T20/T21`):
```bash
python -m eval.run_benchmark \
  --gold data/pilot_100/splits_70_15_15/test.jsonl \
  --systems single_llm single_rag dual_rag cascade \
  --rag-url http://127.0.0.1:8010/query \
  --guardrail-url http://127.0.0.1:8020/predict \
  --tier-a-bundle /mnt/hdd2/trung/projects/new_users/Nghia/models/phobert-tier-a-v0.1.0 \
  --out-dir eval/outputs_full
```

Hoặc chấm tổng hợp lại nhiều file kết quả rời:
```bash
python -m eval.run_benchmark \
  --gold data/pilot_100/splits_70_15_15/test.jsonl \
  --merge-predictions \
    single_llm=eval/outputs/predictions_single_llm.jsonl \
    single_rag=eval/outputs/predictions_single_rag.jsonl \
    dual_rag=eval/outputs/predictions_dual_rag.jsonl \
    cascade=eval/outputs/predictions_cascade.jsonl \
  --out-dir eval/outputs_merged
```

Đầu ra tự sinh tại `--out-dir`:
- `benchmark_table.md`: bảng so sánh Recall, Binary F1, 6-class Macro-F1, Faithfulness, Latency, Token & % GPU savings.
- `error_analysis.md`: liệt kê chi tiết False Negatives, False Positives, sai trích dẫn.
- `summary.json` & `predictions_<system>.jsonl`.
