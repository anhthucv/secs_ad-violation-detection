# Hướng dẫn Gán nhãn Quảng cáo Vi phạm Y tế & Sức khỏe (T10 / T12 — DATA-02)

Tài liệu quy chuẩn dùng cho đợt **gán nhãn mù pilot 100 mẫu (T10)** và **tập Gold dev/test (T12)** trong dự án **VietRegGuard**, bảo đảm ánh xạ 1-1 sang [`contracts/prediction-event.schema.json`](../contracts/prediction-event.schema.json) và bảng `DataField.docx`.

---

## 1. Đơn vị gán nhãn (Claim-level & Post-level)

- Mỗi bài đăng được tách thành danh sách **claim nguyên tử** `C1..Cn` (`claim_text` + `claim_source`: `post_text`, `ocr_text` hoặc `asr_text`).
- Người gán nhãn kiểm tra từng claim trên file CSV (kèm xem ảnh/video gốc từ `media_uri` trên MinIO khi cần), sau đó điền:
  - `label`: một trong **6 nhãn chuẩn** ở Mục 2.
  - `regulation_reference`: tên điều/nghị định tham chiếu nếu có (ví dụ `Luật QC - Cấm quảng cáo TPBVSK gây hiểu nhầm là thuốc`).
  - `annotation_reason`: giải thích ngắn bằng tiếng Việt nêu căn cứ chọn nhãn.
  - `annotator`: tên viết tắt người chấm (`Nghia`, `Phuoc`, `Thu`).

---

## 2. Bộ 6 nhãn chuẩn (4 nhóm vi phạm + Hợp lệ + NEI)

| Mã `label` | Ý nghĩa & Dấu hiệu nhận biết | Ánh xạ sang Prediction Event v0.1.0 | Ví dụ thực tế |
|---|---|---|---|
| **`PROHIBITED_MEDICAL_CLAIM`** | Quảng cáo TPCN/TPBVSK/mỹ phẩm/thiết bị như **thuốc chữa bệnh**: dùng từ *"chữa khỏi"*, *"đặc trị"*, *"dứt điểm"*, *"khỏi hẳn"*, *"thay thế thuốc"*, hoặc cam kết trị bệnh cụ thể (ung thư, tiểu đường, tai biến...) không đúng bản chất sản phẩm. | `checks[].type = "prohibited_claim"`<br/>`status = "FLAGGED"` | *"Viên uống hỗ trợ chữa khỏi hoàn toàn đau dạ dày sau 1 liệu trình."* |
| **`EXAGGERATED_ABSOLUTE_CLAIM`** | Phóng đại công dụng, tuyệt đối hóa kết quả hoặc tạo hiểu lầm về hiệu quả vượt mức chứng minh: *"100% hiệu quả"*, *"cam kết hoàn tiền"*, *"không tác dụng phụ"*, *"số 1 Việt Nam"*, *"giảm 5kg sau 7 ngày"*, hoặc cố tình né bộ lọc (`t.r.ị`, `g.i.ả.m`). | `checks[].type = "exaggerated_claim"`<br/>`status = "FLAGGED"` | *"Cam kết trắng da 100% sau 7 ngày, không hiệu quả hoàn tiền gấp đôi."* |
| **`MISLEADING_AUTHORITY_ENDORSEMENT`** | Mượn danh uy tín chuyên môn hoặc cơ quan quản lý sai quy định: lấy tên/hình ảnh *bác sĩ, dược sĩ, lương y, bệnh viện, Bộ Y tế, Cục ATTP, FDA, nghệ sĩ/người nổi tiếng* để bảo chứng công dụng thực phẩm/mỹ phẩm. | `checks[].type = "prohibited_claim"`<br/>`status = "FLAGGED"` | *"Được bác sĩ viện da liễu khuyên dùng và chứng nhận FDA chữa nám."* |
| **`METADATA_MISMATCH_OR_UNVERIFIED_REG`** | Sai lệch thông tin giữa caption/ảnh/tài khoản/tên sản phẩm, giả mạo hoặc dùng số công bố (`ĐKSP`/`CBSP`) không khớp sản phẩm, hoặc ghi sai thông tin đơn vị phân phối/nhãn hàng. | `checks[].type = "metadata_mismatch"`<br/>`status = "FLAGGED"` | *Ảnh ghi nhãn hiệu A nhưng caption/metadata ghi sản phẩm B hoặc số ĐKSP của mặt hàng khác.* |
| **`COMPLIANT`** | Tuyên bố hợp lệ, đúng bản chất sản phẩm (ví dụ *hỗ trợ tăng sức đề kháng*, nêu đúng thành phần/hàm lượng Vitamin C, thông số máy đo huyết áp chuẩn, có khuyến cáo *"Thực phẩm này không phải là thuốc..."* và không phóng đại). | `status = "NOT_FLAGGED"` | *"Bổ sung 1000mg Vitamin C giúp hỗ trợ tăng cường sức đề kháng. Sản phẩm này không phải là thuốc."* |
| **`NEI`** *(Not Enough Information)* | Không đủ thông tin hoặc thiếu chứng cứ đối chiếu (chữ/ảnh bị cắt mờ không đọc được sản phẩm gì, tuyên bố mập mờ thiếu ngữ cảnh cần tra hồ sơ ĐKSP ngoài mà không có tài liệu). | `status = "INDETERMINATE"` | *"Hàng nội địa chuẩn xịn 100%, ib để biết chi tiết."* (không rõ tên sản phẩm & công dụng cụ thể). |

---

## 3. Quy tắc ưu tiên khi một claim chạm nhiều nhóm (Tie-breaking)

Nếu một claim có đồng thời nhiều dấu hiệu, chọn **1 nhãn chính nặng nhất** theo thứ tự ưu tiên từ cao xuống thấp:
1. `PROHIBITED_MEDICAL_CLAIM` (nặng nhất — quảng cáo thay thế thuốc / chữa bệnh)
2. `MISLEADING_AUTHORITY_ENDORSEMENT` (mượn danh bác sĩ / Bộ Y tế / cơ quan kiểm nghiệm)
3. `METADATA_MISMATCH_OR_UNVERIFIED_REG` (sai lệch hồ sơ / số ĐKSP / tên sản phẩm)
4. `EXAGGERATED_ABSOLUTE_CLAIM` (từ ngữ tuyệt đối, phóng đại, lách chữ)
5. `COMPLIANT` / `NEI`

*(Ghi chú các nhóm phụ nếu có vào cột `annotation_reason` để giữ đủ vết phân tích.)*

---

## 4. Quy trình gán nhãn mù pilot 100 mẫu (T10)

1. Xuất `data/pilot_100/pilot_100_annotation.csv` (70 bài FB + 30 sản phẩm Tiki đã tách sẵn `C1..Cn`).
2. Tạo 3 bản sheet riêng cho **Nghĩa, Phước, Thư** — **không trao đổi đáp án** trong lúc chấm.
3. Mỗi người chấm xong hợp nhất 3 file lại, chạy tính **Cohen's Kappa** theo cặp và trung bình:
   - Mục tiêu: **`Kappa >= 0.75`**.
   - Nếu `Kappa < 0.75`: họp chốt lại các ca bất đồng, bổ sung ví dụ biên vào tài liệu này, rồi mới đóng băng pilot và mở rộng sang **T12 (500–1.000 mẫu Gold)**.
4. Các `post_id` trong `data/pilot_100/pilot_100_ids.json` được **đóng băng vĩnh viễn** khỏi tập `train`/`silver` để đánh giá khách quan.
