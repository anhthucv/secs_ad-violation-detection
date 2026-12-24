# Tool gán nhãn 1000 bài

Mỗi người chấm **phần chung** trước (cả ba cùng chấm, ẩn nhãn máy, dùng tính Kappa), rồi duyệt **phần riêng** (nhãn máy điền sẵn, chỉ sửa chỗ sai). Khoảng bài của từng người nằm trong [`data/gold_1000/assignments.json`](../../data/gold_1000/assignments.json).

## Cài lần đầu

```bash
pip install -r dataset/annotation_tool/requirements.txt
```

Đặt dữ liệu vào `data/gold_1000/` (không commit vì bài crawl có số điện thoại):

| File | Bắt buộc | Nguồn |
|---|---|---|
| `gold_1000.csv` | Có | Tải tab `gold_1000_annotation` của Google Sheet dạng CSV |
| `posts_full.jsonl` | Nên có | Toàn văn bài và OCR; thiếu thì chỉ thấy bản rút gọn |
| `asr_1000.jsonl` | Nên có | Lời nói trong video, do `augment_claims.py asr` tạo |
| `media/` | Không | Ảnh/video; thiếu thì bấm "Mở bài gốc" |

## Gán nhãn

```bash
git pull --rebase
streamlit run dataset/annotation_tool/app.py
```

Chọn tên, chọn phần việc, gán rồi bấm **Lưu và sang bài kế**. Claim bị thiếu thì thêm ở bảng cuối trang; claim tách sai thì chọn "Không phải claim". Tiêu chí: [`docs/annotation_guideline.md`](../../docs/annotation_guideline.md).

## Đưa lên GitHub

Mỗi người chỉ commit file của mình nên không bị xung đột (thay `Phuoc` bằng tên bạn):

```bash
git add data/gold_1000/annotations/Phuoc.jsonl
git commit -m "chore(annotation): update Phuoc labels"
git pull --rebase
git push
```

Đừng sửa tay file JSONL. Muốn đổi nhãn thì mở lại bài trong tool và lưu lại, dòng mới nhất được dùng.

## Gộp và tính Kappa

```bash
python dataset/annotation_tool/store.py
```

Kết quả ở `data/gold_1000/gold_merged.csv`. `review_status`: `reviewed` là đã chốt, `conflict` là bất đồng cần họp, `unreviewed` là chưa ai chấm.
