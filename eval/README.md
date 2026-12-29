# Evaluation Harness (T26)

Khung đánh giá các baseline, phép ablation và hệ thống đầy đủ trên tập test của Gold.

## 1. Các hệ thống

| `--systems` | Nội dung | Cần có |
|---|---|---|
| `phrase_filter` | B1: chỉ lọc cụm từ của Stage 2 | Không |
| `post_phobert` | B2: PhoBERT đọc toàn văn bài đăng | `--post-tier-a-bundle` |
| `single_llm` | B3: LLM đơn, không tra cứu | vLLM |
| `single_rag`, `dual_rag` | RAG + LLM | vLLM, `--in-process` hoặc `--rag-url` |
| `cascade` | Tầng A (PhoBERT ONNX) → Tầng B → Guardrail | như trên và `--tier-a-bundle` |

Hậu tố cho ablation A1, dùng được với mọi hệ thống (riêng `post_phobert` chỉ có `_raw`):
- `_post`: đưa cả bài vào như một claim, tức bỏ bước tách claim. Với hệ thống có LLM, bài bị cắt ở `--max-post-chars` ký tự để vừa `VLLM_MAX_MODEL_LEN=4096`.
- `_raw`: bỏ bước chuẩn hóa văn bản của Stage 2.

Ablation A2 (bỏ OCR/ASR) được tính sẵn từ kết quả đã lưu, không gọi thêm LLM.
`dual_rag` hiện chỉ gồm BM25 trên luật và `kg_triples.json`; chưa có PubMed (T15, T17).

## 2. Chia tập

```bash
python dataset/scripts/split_claims_70_15_15.py \
  --holdout-shared \
  --holdout-split-ids <split_ids.json của pilot> \
  --posts-jsonl data/gold_1000/gold_1000.jsonl
```

- `--holdout-shared` giữ các bài nhiều người cùng gán nhãn ngoài train; `--holdout-split-ids` giữ dev/test cũ ngoài train.
- `--posts-jsonl` ghi thêm `post_train.jsonl`, `post_dev.jsonl`, `post_test.jsonl` để train và chấm B2.
- Chỉ dùng dev để chọn `tau` và chỉnh prompt. Tập test chỉ dùng để báo cáo.

## 3. Chạy benchmark

```bash
python -m eval.run_benchmark \
  --systems phrase_filter single_llm single_rag dual_rag cascade cascade_post \
  --in-process \
  --tier-a-bundle <thư mục bundle T19> \
  --citation-sample 100 \
  --out-dir eval/outputs_full
```

- Chạy bị ngắt thì chạy lại đúng lệnh đó: phần đã xong được giữ, câu bị lỗi được gọi lại.
- Đổi model, dữ liệu hoặc commit thì phải dùng `--out-dir` khác; script từ chối trộn hai cấu hình.
- Gộp nhiều lần chạy thành một bảng: `--merge-predictions tên=đường_dẫn ...`.

Kết quả trong `--out-dir`:
- `benchmark_table.md`, `summary.json`: chỉ số theo claim, theo bài, Tầng A, trích dẫn, độ trễ.
- `comparisons.json`: kiểm định McNemar cho từng cặp hệ thống.
- `error_analysis.md`: lỗi theo nhãn, nguồn claim, nền tảng.
- `citation_sample.csv`: các cặp claim và đoạn trích để chấm tay cột `verdict` (ủng hộ, bác bỏ, không liên quan).
- `run_meta.json`: commit, model, `tau`, mã băm dữ liệu, GPU.

`error_analysis.md` và `citation_sample.csv` có nội dung bài đăng (có thể chứa số điện thoại), không commit.

## 4. Cách đọc chỉ số

- **Violation**: bốn nhãn vi phạm so với phần còn lại; NEI không tính là vi phạm. **Flagged+NEI**: mục tiêu của Tầng A, NEI cũng phải chuyển lên Tầng B.
- Lệnh gọi lỗi bị loại khỏi mọi chỉ số chất lượng và báo riêng ở đầu bảng.
- Khoảng tin cậy 95% lấy mẫu lại theo bài, vì các claim trong một bài không độc lập. Cũng vì lý do đó, nên ưu tiên McNemar mức bài khi kết luận.
- Độ đúng trích dẫn đo trên trích dẫn model tự viết; sau guardrail, con số này gần 100% theo thiết kế.
- `cascade` chỉ có tổng token, chưa tách token vào và ra, vì `TierBAgent` chưa trả về.

## 5. Đo tải và VRAM

```bash
python -m eval.bench_system --system cascade --in-process --tier-a-bundle <bundle> \
  --limit 200 --concurrency 1 4 8 --gpu-index 0 --out eval/outputs_full/bench_cascade.json
```

vLLM giữ sẵn VRAM theo `VLLM_GPU_MEMORY_UTILIZATION`, nên `gpu_peak_mb` là mức chiếm dụng của cấu hình, không phải mức tối thiểu model cần. Số này gồm cả tiến trình của người khác trên cùng GPU.
