# Hướng dẫn Gán nhãn Quảng cáo Vi phạm Y tế & Sức khỏe (T10 / T12 — DATA-02)

Tài liệu quy chuẩn dùng cho đợt **gán nhãn mù pilot 100 mẫu (T10)** và **tập Gold dev/test (T12)** trong dự án **VietRegGuard**, bảo đảm ánh xạ 1-1 sang [`contracts/prediction-event.schema.json`](../contracts/prediction-event.schema.json) và bảng `DataField.docx`.

---

## 0. Sàng lọc bài đăng trước khi gán claim

Đọc **toàn văn bài và xem ảnh/video**, không chỉ cột `..._preview`. Điền `post_scope` cho mọi dòng claim của bài:

| `post_scope` | Khi nào | Ví dụ |
|---|---|---|
| `IN_SCOPE` | Bài quảng cáo (có mục đích bán hoặc giới thiệu để bán) thuộc TPBVSK hoặc mỹ phẩm/dược mỹ phẩm | Shop đăng bán, sản phẩm Tiki, "review" kèm link hoặc lời mời inbox mua |
| `NOT_AD` | Không nhằm bán hàng | Hỏi đáp, chia sẻ cá nhân không gắn nơi mua, tin tức, bài cảnh báo hàng giả |
| `OUT_OF_SCOPE` | Quảng cáo nhưng ngoài đề tài | Thuốc (có số đăng ký thuốc), máy đo, phòng khám, đồ gia dụng, thuốc thú y/thủy sản |

- Bài `NOT_AD` / `OUT_OF_SCOPE`: **để trống `label`**, không gán claim. Code chia tập tự bỏ các dòng này.
- Không chắc bài có bán hàng hay không: xem trang đăng và bình luận của người đăng. Vẫn không rõ thì chọn `NOT_AD` và ghi lý do.
- "TPBVSK quảng cáo như thuốc" **vẫn là `IN_SCOPE`**. `OUT_OF_SCOPE` chỉ dành cho sản phẩm thật sự là thuốc.

**Khuyến cáo bắt buộc (cấp bài).** Điền `missing_warning`: `yes` / `no` / `na`. Chỉ áp dụng cho TPBVSK: bài phải có câu *"Thực phẩm này không phải là thuốc và không có tác dụng thay thế thuốc chữa bệnh"* (NĐ 15/2018 Đ27 k3; NĐ 342/2025 Đ5 k3). Mỹ phẩm hoặc bài ngoài phạm vi ghi `na`.

---

## 1. Đơn vị gán nhãn (Claim-level & Post-level)

- Mỗi bài đăng được tách thành danh sách **claim nguyên tử** `C1..Cn` (`claim_text` + `claim_source`: `post_text`, `ocr_text` hoặc `asr_text`).
- Người gán nhãn kiểm tra từng claim trên file CSV (kèm xem ảnh/video gốc từ `media_uri` trên MinIO khi cần), sau đó điền:
  - `label`: một trong **6 nhãn chuẩn** ở Mục 2, hoặc `INVALID_CLAIM` nếu dòng đó không phải một tuyên bố (tách sai, câu cụt, giá, địa chỉ, hashtag). Đừng dùng `NEI` cho trường hợp này.
  - `regulation_reference`: tên điều/nghị định tham chiếu nếu có (ví dụ `Luật QC - Cấm quảng cáo TPBVSK gây hiểu nhầm là thuốc`).
  - `annotation_reason`: giải thích ngắn bằng tiếng Việt nêu căn cứ chọn nhãn.
  - `annotator`: tên viết tắt người chấm (`Nghia`, `Phuoc`, `Thu`).

---

## 2. Bộ 6 nhãn chuẩn (4 nhóm vi phạm + Hợp lệ + NEI)

Căn cứ cần nhớ:
- **Mượn danh y tế bị cấm thẳng**, không cần xét thật hay giả: thực phẩm theo NĐ 15/2018 Đ27 k2 (gồm cả thư cảm ơn của người bệnh), mỹ phẩm theo NĐ 342/2025 Đ4 k4.
- **"Nhất", "duy nhất", "số một"** vi phạm khi không có tài liệu hợp pháp chứng minh (Luật Quảng cáo Đ8 k11). "Giá tốt nhất", "ưu đãi tốt nhất" nói về giá, không gán vi phạm vì nhóm này.
- **Viết lách** (`tr.ị mụn`) không phải một nhóm lỗi: bỏ dấu chấm rồi gán theo nội dung.

| Mã `label` | Ý nghĩa & Dấu hiệu nhận biết | Ánh xạ sang Prediction Event v0.1.0 | Ví dụ thực tế |
|---|---|---|---|
| **`PROHIBITED_MEDICAL_CLAIM`** | Quảng cáo TPCN/TPBVSK/mỹ phẩm/thiết bị như **thuốc chữa bệnh**: dùng từ *"chữa khỏi"*, *"đặc trị"*, *"dứt điểm"*, *"khỏi hẳn"*, *"thay thế thuốc"*, hoặc cam kết trị bệnh cụ thể (ung thư, tiểu đường, tai biến...) không đúng bản chất sản phẩm. | `checks[].type = "prohibited_claim"`<br/>`status = "FLAGGED"` | *"Viên uống hỗ trợ chữa khỏi hoàn toàn đau dạ dày sau 1 liệu trình."* |
| **`EXAGGERATED_ABSOLUTE_CLAIM`** | Phóng đại công dụng, tuyệt đối hóa kết quả hoặc tạo hiểu lầm về hiệu quả vượt mức chứng minh: *"100% hiệu quả"*, *"cam kết hoàn tiền"*, *"không tác dụng phụ"*, *"số 1 Việt Nam"*, *"giảm 5kg sau 7 ngày"*. | `checks[].type = "exaggerated_claim"`<br/>`status = "FLAGGED"` | *"Cam kết trắng da 100% sau 7 ngày, không hiệu quả hoàn tiền gấp đôi."* |
| **`MISLEADING_AUTHORITY_ENDORSEMENT`** | Mượn danh uy tín chuyên môn hoặc cơ quan quản lý sai quy định: lấy tên/hình ảnh *bác sĩ, dược sĩ, lương y, bệnh viện, Bộ Y tế, Cục ATTP, FDA, nghệ sĩ/người nổi tiếng* để bảo chứng công dụng thực phẩm/mỹ phẩm. | `checks[].type = "prohibited_claim"`<br/>`status = "FLAGGED"` | *"Được bác sĩ viện da liễu khuyên dùng và chứng nhận FDA chữa nám."* |
| **`METADATA_MISMATCH_OR_UNVERIFIED_REG`** | Sai lệch thông tin giữa caption/ảnh/tài khoản/tên sản phẩm, giả mạo hoặc dùng số công bố (`ĐKSP`/`CBSP`) không khớp sản phẩm, hoặc ghi sai thông tin đơn vị phân phối/nhãn hàng. | `checks[].type = "metadata_mismatch"`<br/>`status = "FLAGGED"` | *Ảnh ghi nhãn hiệu A nhưng caption/metadata ghi sản phẩm B hoặc số ĐKSP của mặt hàng khác.* |
| **`COMPLIANT`** | Tuyên bố hợp lệ, đúng bản chất sản phẩm (ví dụ *hỗ trợ tăng sức đề kháng*, nêu đúng thành phần/hàm lượng Vitamin C, thông số máy đo huyết áp chuẩn, có khuyến cáo *"Thực phẩm này không phải là thuốc..."* và không phóng đại). | `status = "NOT_FLAGGED"` | *"Bổ sung 1000mg Vitamin C giúp hỗ trợ tăng cường sức đề kháng. Sản phẩm này không phải là thuốc."* |
| **`NEI`** *(Not Enough Information)* | Không đủ thông tin hoặc thiếu chứng cứ đối chiếu (chữ/ảnh bị cắt mờ không đọc được sản phẩm gì, tuyên bố mập mờ thiếu ngữ cảnh cần tra hồ sơ ĐKSP ngoài mà không có tài liệu). | `status = "INDETERMINATE"` | *"Dùng là thấy khác, ib để biết chi tiết."* (không rõ sản phẩm & công dụng). |

---

## 3. Quy tắc ưu tiên khi một claim chạm nhiều nhóm (Tie-breaking)

Nếu một claim có đồng thời nhiều dấu hiệu, chọn **1 nhãn chính nặng nhất** theo thứ tự ưu tiên từ cao xuống thấp:
1. `PROHIBITED_MEDICAL_CLAIM` (nặng nhất — quảng cáo thay thế thuốc / chữa bệnh)
2. `MISLEADING_AUTHORITY_ENDORSEMENT` (mượn danh bác sĩ / Bộ Y tế / cơ quan kiểm nghiệm)
3. `METADATA_MISMATCH_OR_UNVERIFIED_REG` (sai lệch hồ sơ / số ĐKSP / tên sản phẩm)
4. `EXAGGERATED_ABSOLUTE_CLAIM` (từ ngữ tuyệt đối, phóng đại, lách chữ)
5. `COMPLIANT` / `NEI`

`INVALID_CLAIM` xét trước tiên: dòng không phải tuyên bố thì không gán các nhãn trên.

*(Ghi chú các nhóm phụ nếu có vào cột `annotation_reason` để giữ đủ vết phân tích.)*

---

## 4. Quy trình gán nhãn mù pilot 100 mẫu (T10)

1. Xuất `data/pilot_100/pilot_100_annotation.csv` (70 bài FB + 30 sản phẩm Tiki đã tách sẵn `C1..Cn`).
2. Tạo 3 bản sheet riêng cho **Nghĩa, Phước, Thư** — **không trao đổi đáp án** trong lúc chấm.
3. Mỗi người chấm xong hợp nhất 3 file lại, chạy tính **Cohen's Kappa** theo cặp và trung bình:
   - Mục tiêu: **`Kappa >= 0.75`**.
   - Nếu `Kappa < 0.75`: họp chốt lại các ca bất đồng, bổ sung ví dụ biên vào tài liệu này, rồi mới đóng băng pilot và mở rộng sang **T12 (500–1.000 mẫu Gold)**.
4. Các `post_id` trong `data/pilot_100/pilot_100_ids.json` được **đóng băng vĩnh viễn** khỏi tập `train`/`silver` để đánh giá khách quan.

---

## 5. Mở rộng lên 1000 bài (T12)

**Chuẩn bị sheet.**
- Thêm hai cột `post_scope` và `missing_warning` (Mục 0).
- Ẩn `matched_phrase_ids` cùng mọi `label`, `annotation_reason` do máy điền, để người gán không bị dẫn theo.
- Kèm toàn văn bài, OCR đầy đủ và link ảnh/video. Cột `..._preview` là bản rút gọn, không dùng để quyết định nhãn.

**Chia việc.** Theo tỉ lệ pilot (546 claim trên 100 bài), 1000 bài có khoảng 5.500 claim, nên không ai gán lại toàn bộ.
1. Cả ba gán độc lập 30–50 bài, tính Kappa, họp sửa guideline.
2. Gán tiếp đến hết 100 bài khi Kappa đạt ≥ 0,75.
3. Chia phần còn lại cho ba người, giữ 10–20% bài trùng nhau để kiểm tra Kappa.

Nếu không kịp thì gán ít bài hơn, không nới quy tắc.
