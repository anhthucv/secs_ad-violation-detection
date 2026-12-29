# Hướng dẫn chạy BGE-M3 trên Google Colab

Dành cho người chưa dùng Colab. Bạn cần một tài khoản Google và trình duyệt Chrome.

## Chuẩn bị

Trong thư mục `--package` của lệnh `export` có:

| File | Dùng để |
|---|---|
| `colab_bge_m3.ipynb` | Notebook, mở bằng Colab |
| `t29_colab_input.zip` | Dữ liệu và code, tải lên ở ô 3. Không cần giải nén |
| `COLAB.md` | Hướng dẫn này |

> Dữ liệu đã che SĐT, email và link Zalo, nhưng có thể còn tên người và địa chỉ. Đừng bấm **Share** notebook và đừng đưa file zip lên nơi công khai.

## Các bước

1. Mở <https://colab.research.google.com> và đăng nhập.
2. Chọn tab **Upload** (Tải lên), rồi chọn file `colab_bge_m3.ipynb`.
3. Vào menu **Runtime → Change runtime type** (Thời gian chạy → Thay đổi loại thời gian chạy), chọn **T4 GPU**, bấm **Save**.
4. Chạy từng ô từ trên xuống: bấm nút ▶ ở góc trái của ô, đợi ô chạy xong (có dấu ✓) rồi mới bấm ô tiếp theo. Nếu Colab hỏi về notebook không do Google tạo, chọn **Run anyway**.

| Ô | Việc bạn làm | Kết quả đúng |
|---|---|---|
| 1. Kiểm tra GPU | Bấm ▶ | Hiện `GPU: ...` |
| 2. Cài thư viện | Bấm ▶ | Chạy xong, không có dòng `ERROR`. Nếu Colab yêu cầu **Restart session** thì đồng ý, rồi chạy lại từ ô 1 |
| 3. Tải file lên | Bấm ▶, bấm **Choose Files**, chọn `t29_colab_input.zip` | `Số bài: N`, bằng số bài lệnh `export` đã in |
| 4. Tải model | Bấm ▶, đợi tải khoảng 2,3 GB về máy ảo Colab (không tốn ổ máy bạn) | Hiện `Phiên bản model:` và 40 ký tự |
| 5. Thử 20 bài | Bấm ▶ | `ĐẠT: 20 vector, 1024 chiều` và thời gian ước tính |
| 6. Chạy toàn bộ | Bấm ▶, giữ tab mở và máy không ngủ | `Đã xong N/N bài` |
| 7. Tải kết quả | Bấm ▶ | Máy tải về `t29_vectors.npz` |

5. Ở ô 6, cứ 1.000 bài Colab tự tải về một file `t29_progress_*.zip`. Khi Chrome hỏi về việc tải nhiều file, chọn **Allow** (Cho phép). Giữ file mới nhất đến khi có `t29_vectors.npz`.
6. Chụp hoặc chép lại kết quả ô 5 và ô 7 (không có nội dung bài) để báo cáo.
7. Có `t29_vectors.npz` rồi thì vào **Runtime → Disconnect and delete runtime** để xóa dữ liệu trên máy ảo.

## Khi bị ngắt giữa chừng

**Ô 6 dừng nhưng máy ảo còn** (ô 5 vẫn chạy được): chạy lại ô 6. Phần đã xong được bỏ qua.

**Mất máy ảo** (báo biến không tồn tại, hoặc phải kết nối lại từ đầu):

1. Chạy lại từ ô 1.
2. Ở ô 3, chọn cùng lúc hai file: `t29_colab_input.zip` **và** `t29_progress_*.zip` mới nhất (số lớn nhất). Giữ phím ⌘ để chọn nhiều file.
3. Kiểm tra dòng `đã có vector từ trước`, rồi chạy tiếp các ô còn lại.

**Muốn chủ động dừng:** bấm nút dừng ở ô 6, đợi dừng hẳn, rồi chạy ô cuối cùng của notebook để tải các phần đã xong.

## Lỗi thường gặp

| Thông báo | Cách xử lý |
|---|---|
| `CHƯA CÓ GPU` | Làm lại bước 3 rồi chạy lại từ ô 1 |
| Không chọn được GPU, báo hết hạn mức | Đợi vài giờ đến một ngày, hoặc dùng tài khoản Google khác |
| Cảnh báo `HF_TOKEN` | Bỏ qua |
| `CUDA out of memory` | Ở ô 5 đổi `BATCH_SIZE = 16` thành `4`, chạy lại ô 5 rồi ô 6 |
| `parts are not finished` ở ô 7 | Chạy lại ô 6 |
| `belongs to another input file` | File `t29_progress` không khớp gói đang dùng, chọn đúng file rồi chạy lại từ đầu |

## Ghép kết quả trên Mac

Chép `t29_vectors.npz` vừa tải về vào thư mục gói để không nhầm với file của lần trước. Mở Terminal, thay các đường dẫn cho đúng lần chạy rồi chạy:

```bash
cd ~/Documents/corner/secs_ad-violation-detection
export JAVA_HOME="$(/usr/libexec/java_home -v 21)"
~/venv-t29/bin/python -m dataset.t29.colab merge \
  --run /path/to/preprocess-run \
  --vectors /path/to/package/t29_vectors.npz \
  --output /path/to/new-run
```

Kết quả đúng có `"status": "verified"` và dòng cuối `merged -> ...`. Lệnh báo lỗi và không ghi đè nếu vector thiếu, thừa, lặp, sai text, sai số chiều hoặc thiếu phiên bản model. Nếu chưa có `~/venv-t29`, tạo lại môi trường theo phần "Chuẩn bị" trong `README.md` rồi thay đường dẫn Python.
