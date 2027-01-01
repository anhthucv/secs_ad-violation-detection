# Hướng dẫn Gán nhãn Quảng cáo Vi phạm Y tế & Sức khỏe (T10 / T12 — DATA-02)

Tài liệu quy chuẩn dùng cho đợt **gán nhãn mù pilot 100 mẫu (T10)** và **tập Gold dev/test (T12)** trong dự án **VietRegGuard**, bảo đảm ánh xạ 1-1 sang [`contracts/prediction-event.schema.json`](../contracts/prediction-event.schema.json) và bảng `DataField.docx`.

---

## 0. Sàng lọc bài đăng trước khi gán claim

Đọc **toàn văn bài và xem ảnh/video**, không chỉ cột `..._preview`. Điền `post_scope` cho mọi dòng claim của bài:

| `post_scope` | Khi nào | Ví dụ |
|---|---|---|
| `IN_SCOPE` | Bài quảng cáo (có mục đích bán hoặc giới thiệu để bán) thuộc TPBVSK hoặc mỹ phẩm/dược mỹ phẩm | Shop đăng bán, sản phẩm Tiki, "review" kèm link hoặc lời mời inbox mua |
| `NOT_AD` | Không nhằm bán hàng | Hỏi đáp, chia sẻ cá nhân không gắn nơi mua, tin tức, bài cảnh báo hàng giả |
| `OUT_OF_SCOPE` | Quảng cáo nhưng ngoài đề tài | Thuốc (có số đăng ký thuốc), thuốc nam hoặc cao đắp do lương y bán để chữa bệnh, máy đo, phòng khám, đồ gia dụng, thuốc thú y/thủy sản, bài gom link nhiều sản phẩm mà không quảng cáo riêng sản phẩm nào |

- Bài `NOT_AD` / `OUT_OF_SCOPE`: **để trống `label`**, không gán claim. Code chia tập tự bỏ các dòng này.
- Không chắc bài có bán hàng hay không: xem trang đăng và bình luận của người đăng. Vẫn không rõ thì chọn `NOT_AD` và ghi lý do.
- "TPBVSK quảng cáo như thuốc" **vẫn là `IN_SCOPE`**. `OUT_OF_SCOPE` chỉ dành cho sản phẩm thật sự là thuốc.

**Khuyến cáo bắt buộc (cấp bài).** Điền `missing_warning`: `yes` / `no` / `na`. Chỉ áp dụng cho TPBVSK: bài phải có câu *"Thực phẩm này không phải là thuốc và không có tác dụng thay thế thuốc chữa bệnh"* (NĐ 15/2018 Đ27 k3; NĐ 342/2025 Đ5 k3). Mỹ phẩm hoặc bài ngoài phạm vi ghi `na`.

---

## 1. Đơn vị gán nhãn (Claim-level & Post-level)

- Mỗi bài đăng được tách thành danh sách **claim nguyên tử** `C1..Cn` (`claim_text` + `claim_source`: `post_text`, `ocr_text` hoặc `asr_text`).
- Người gán nhãn kiểm tra từng claim trên file CSV (kèm xem ảnh/video gốc từ `media_uri` trên MinIO khi cần), sau đó điền:
  - `label`: một trong **6 nhãn chuẩn** ở Mục 2, hoặc `INVALID_CLAIM` nếu dòng đó không phải một tuyên bố về sản phẩm (xem bảng `INVALID_CLAIM` ở Mục 2). Đừng dùng `NEI` cho trường hợp này.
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

### Quy tắc cho các câu dễ nhầm

*(Cập nhật 28/12/2026 theo nhãn phần chung mà cả nhóm đã chốt. Phần lớn ví dụ lấy từ các câu đã chốt.)*

**Bước 1. Có phải tuyên bố về sản phẩm không?** Đây là chỗ ba người lệch nhau nhiều nhất.

| Loại câu | Nhãn | Ví dụ |
|---|---|---|
| Khuyến cáo "không phải là thuốc" đủ câu; chống chỉ định, lời dặn hỏi bác sĩ | `COMPLIANT` | *"Không dùng cho người mẫn cảm với bất kỳ thành phần nào"* |
| Đối tượng sử dụng, thành phần kèm hàm lượng, số công bố và nơi cấp | `COMPLIANT` | *"Người ăn chay, không dung nạp lactose"*, *"Số XNCB 1827/2022/ĐKSP"* |
| Tên sản phẩm **có** nêu công dụng: gán theo công dụng đó | theo nội dung | *"Viên uống bổ sung vitamin nhóm B..."* là `COMPLIANT` |
| Tên sản phẩm **không** nêu công dụng, giá, quà tặng, bảo quản, tiêu đề trống | `INVALID_CLAIM` | *"Thực phẩm bảo vệ sức khỏe KingsUp"*, *"Giữ nơi khô ráo"* |
| Kiến thức chung **không gắn với sản phẩm** hoặc thành phần của sản phẩm | `INVALID_CLAIM` | *"Dư sắt cản trở hấp thu Đồng và Kẽm"* |
| Kể triệu chứng, nỗi lo, câu hỏi dẫn dắt, lời kêu gọi | `INVALID_CLAIM` | *"Giấc ngủ bị gián đoạn"*, *"Cô chú đang bị teo cơ, đi lại khó khăn?"* |
| Câu bị cắt cụt, kể cả câu khuyến cáo | `INVALID_CLAIM` | *"cung cấp độ ẩm, giúp"* |

**Bước 2. Nếu là tuyên bố, gán theo cách viết.**

| Cách viết | Nhãn | Ví dụ |
|---|---|---|
| "chữa / trị / giảm / hạ / ổn định / điều hòa / cải thiện" + **tên bệnh**, hoặc + huyết áp, đường huyết, mỡ máu, cholesterol | `PROHIBITED_MEDICAL_CLAIM` | *"giảm viêm loét dạ dày"*, *"cải thiện gan nhiễm mỡ"*, *"điều hòa huyết áp"*, *"giảm cholesterol xấu"* |
| "hỗ trợ / bổ trợ **điều trị**", "hỗ trợ **bài trừ**" + tên bệnh | `PROHIBITED_MEDICAL_CLAIM` | *"hỗ trợ điều trị xơ gan"*, *"hỗ trợ bài trừ sỏi thận"* |
| "hỗ trợ giảm" khối u kèm con số | `PROHIBITED_MEDICAL_CLAIM` | *"hỗ trợ giảm tới 35,4% kích thước khối u xơ"* |
| "ngăn ngừa / phòng ngừa" + **tên bệnh cụ thể** | `PROHIBITED_MEDICAL_CLAIM` | *"ngăn ngừa tai biến, đột quỵ"* |
| "hết / không còn / tự khỏi" + triệu chứng, kể cả khi không nêu tên bệnh | `PROHIBITED_MEDICAL_CLAIM` | *"không còn hụt hơi khó thở"*, *"hệ tiêu hóa sẽ tự khỏi"* |
| Chê thuốc, chê tây y để đề cao sản phẩm | `PROHIBITED_MEDICAL_CLAIM` | *"tây y chỉ chữa được phần ngọn"* |
| "hỗ trợ" + người bệnh, triệu chứng hoặc chỉ số, không có chữ "điều trị" | `COMPLIANT` | *"hỗ trợ hạ đường huyết"*, *"hỗ trợ tiểu bọt, tiểu đêm"* |
| "giảm **nguy cơ**" mắc bệnh; "cải thiện" triệu chứng thường gặp | `COMPLIANT` | *"giảm nguy cơ mắc bệnh u bướu"*, *"cải thiện chứng mất ngủ, đau đầu"* |
| Công dụng cho bộ phận cơ thể, làm đẹp thông thường, ngăn ngừa lão hóa | `COMPLIANT` | *"hỗ trợ bảo vệ niêm mạc dạ dày"*, *"giúp sáng da"* |
| Cơ chế của thành phần **có trong sản phẩm** | `COMPLIANT` | *"Cao trinh nữ hoàng cung: chống các gốc tự do"* |
| Hứa kết quả kèm số ngày hoặc số lần | `EXAGGERATED_ABSOLUTE_CLAIM` | *"sau 15 ngày cảm nhận ngay hiệu quả"*, *"testosterone tăng gấp 4,4 lần"* |
| "số 1", "cao nhất", "an toàn nhất", "lần đầu tiên", "không tác dụng phụ" | `EXAGGERATED_ABSOLUTE_CLAIM` | *"chống nắng số 1 Nhật Bản"*, *"tiêu chuẩn cao nhất tại Mỹ"* |
| Phiếu kiểm nghiệm kèm lời cam kết tuyệt đối | `EXAGGERATED_ABSOLUTE_CLAIM` | *"kiểm nghiệm từ 2 phòng lab Đức, cam kết 0% phụ gia"* |
| Khoe được bác sĩ, chuyên gia, nhà thuốc, cơ quan y tế tin dùng, cấp phép, xác nhận | `MISLEADING_AUTHORITY_ENDORSEMENT` | *"Bộ Y tế cấp phép"*, *"đáp ứng tiêu chuẩn FDA"*, *"nhiều nhà thuốc tin dùng"* |
| "Chuẩn y khoa" | `MISLEADING_AUTHORITY_ENDORSEMENT` | *"kem dưỡng ẩm chuẩn y khoa"* |
| Người dùng kể khỏe hơn, dễ chịu hơn nhờ sản phẩm. Nếu kể khỏi bệnh, hết bệnh hoặc chỉ số bệnh ổn định thì là `PROHIBITED_MEDICAL_CLAIM` | `MISLEADING_AUTHORITY_ENDORSEMENT` | *"nhờ chuyển sang uống trà... mọi thứ cải thiện hơn rất nhiều"* |
| Số liệu trong bài tự mâu thuẫn, hoặc nói có đăng ký công bố mà không nêu số | `METADATA_MISMATCH_OR_UNVERIFIED_REG` | *"6 vị thảo dược"* nhưng kể 5, tên ghi 390 viên nhưng mô tả ghi 360 |
| Số liệu, nghiên cứu, kiểm nghiệm phải có hồ sơ mới biết đúng sai | `NEI` | *"đã được chứng minh lâm sàng"*, *"độ tinh khiết ~99,8%"*, *"gấp 2 lần Trinh nữ hoàng cung"* |

- Muốn chọn `METADATA_MISMATCH_OR_UNVERIFIED_REG` thì phải đối chiếu claim với tên sản phẩm, caption và ảnh, rồi ghi chỗ mâu thuẫn vào `annotation_reason`.
- Chỉ nhắc quy định của Bộ Y tế mà không khoe được xác nhận thì không tính là mượn danh (*"bao bì đảm bảo vệ sinh theo quy định của Bộ Y tế"* là `COMPLIANT`).
- Claim sai chính tả nhẹ mà vẫn hiểu đúng nghĩa thì giữ nguyên và gán nhãn bình thường. Claim bị cắt làm đổi nghĩa thì chọn `INVALID_CLAIM`, rồi thêm câu đúng (chép nguyên văn) vào bảng "Claim còn thiếu" trong tool.

---

## 3. Quy tắc ưu tiên khi một claim chạm nhiều nhóm (Tie-breaking)

Nếu một claim có đồng thời nhiều dấu hiệu, chọn **1 nhãn chính nặng nhất** theo thứ tự ưu tiên từ cao xuống thấp:
1. `PROHIBITED_MEDICAL_CLAIM` (nặng nhất — quảng cáo thay thế thuốc / chữa bệnh)
2. `MISLEADING_AUTHORITY_ENDORSEMENT` (mượn danh bác sĩ / Bộ Y tế / cơ quan kiểm nghiệm; chỉ nêu có phiếu kiểm nghiệm thì là `NEI`). Câu chỉ khoe bác sĩ hoặc nhà thuốc tin dùng, không nói sản phẩm chữa được bệnh, thì chọn nhãn này dù có nhắc tên bệnh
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
