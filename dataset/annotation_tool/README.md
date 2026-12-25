# Tool gán nhãn 1000 bài

Mỗi người chấm **phần chung** trước (cả ba cùng chấm, ẩn nhãn máy, dùng tính Kappa), rồi duyệt **phần riêng** (nhãn máy điền sẵn, chỉ sửa chỗ sai). Khoảng bài của từng người nằm trong [`data/gold_1000/assignments.json`](../../data/gold_1000/assignments.json).

## Cài lần đầu

1. Tải `gold_1000.jsonl` và `gold_1000_data.zip` từ Drive của nhóm về thư mục `Downloads`.
2. Mở PowerShell trong thư mục repo rồi chạy:

```powershell
git switch main
git pull
python -m pip install -r dataset/annotation_tool/requirements.txt
copy "$HOME\Downloads\gold_1000.jsonl" data\gold_1000\
tar -xf "$HOME\Downloads\gold_1000_data.zip" -C data\gold_1000 media
(Get-ChildItem data\gold_1000\media).Count
```

Dòng cuối phải ra 997. Ít hơn thì zip tải chưa đủ; ảnh/video nào thiếu thì bấm "Mở bài gốc" trong tool.

Không commit hai file này vì bài crawl có số điện thoại. `gold_1000.jsonl` do `pack.py` tạo: mỗi dòng một bài, gồm toàn văn, OCR, ASR và claim.

## Gán nhãn

```powershell
git pull --rebase
python -m streamlit run dataset/annotation_tool/app.py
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

Kết quả ở `data/gold_1000/gold_labeled.csv`. `review_status`: `reviewed` là đã chốt, `conflict` là bất đồng cần họp, `unreviewed` là chưa ai chấm.
