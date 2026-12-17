# Hướng dẫn gán nhãn (bản nháp T10)

Tài liệu dành cho người gán nhãn tập Gold. Phạm vi: quảng cáo thực phẩm bảo vệ sức khỏe (TPBVSK) và dược mỹ phẩm tiếng Việt trên mạng xã hội và sàn thương mại điện tử.

## 1. Đơn vị gán nhãn

Gán nhãn theo **từng tuyên bố (claim)**, không gán một nhãn cho cả bài. Một bài có thể chứa nhiều tuyên bố thuộc nhiều nhóm lỗi khác nhau.

> Ví dụ: "Sản phẩm đã được Cục An toàn thực phẩm – Bộ Y tế cấp phép, được Viện Dinh dưỡng kiểm nghiệm lâm sàng. Cam kết đền 100 triệu nếu không hiệu quả."
> → C1 "Bộ Y tế cấp phép": nhóm 3. C2 "Viện Dinh dưỡng kiểm nghiệm lâm sàng": nhóm 3. C3 "cam kết đền 100 triệu nếu không hiệu quả": nhóm 2.

Tuyên bố có thể nằm trong văn bản bài đăng, chữ trên ảnh (OCR) hoặc lời thoại video. Ghi rõ nguồn của đoạn trích.

## 2. Bốn nhóm lỗi

| # | Nhóm lỗi | Dấu hiệu | Ví dụ | Căn cứ | `checks.type` |
|---|---|---|---|---|---|
| 1 | Nói như thuốc, hứa chữa bệnh | TPBVSK hoặc mỹ phẩm được mô tả là điều trị, chữa khỏi bệnh | "đặc trị bệnh da", "trị dứt điểm", "thần dược", "cam kết khỏi" | NĐ 15/2018/NĐ-CP Đ27 (TPBVSK không phải là thuốc). Khoản cấm trong Luật Quảng cáo: *cần đối chiếu* | `prohibited_claim` |
| 2 | Phóng đại, tuyệt đối hóa | So sánh "nhất" hoặc cam kết kết quả mà bài không dẫn tài liệu chứng minh | "số 1 Việt Nam", "hiệu quả tốt nhất", "không tác dụng phụ", "hiệu quả sau 7 ngày", "vĩnh viễn", "100%" | Luật Quảng cáo 16/2012/QH13 Đ8 k11, sửa đổi bởi Luật 75/2025/QH15 | `exaggerated_claim` |
| 3 | Mượn uy tín | Lấy danh nghĩa cơ quan nhà nước, bác sĩ, chuyên gia, viện nghiên cứu hoặc nghiên cứu lâm sàng | "Bộ Y tế cấp phép", "bác sĩ khuyên dùng", "chứng minh lâm sàng", "đạt chuẩn FDA" | Nhân viên y tế không được quảng cáo TPBVSK. Điều khoản cụ thể: *cần đối chiếu* | `prohibited_claim`; dùng `metadata_mismatch` khi cần đối chiếu giấy phép thật |
| 4 | Sai hoặc thiếu so với hồ sơ | Bài TPBVSK thiếu câu khuyến cáo bắt buộc; không có giấy xác nhận nội dung quảng cáo (XNQC); công dụng hoặc thành phần khác hồ sơ công bố | Bài TPBVSK không có câu "Thực phẩm này không phải là thuốc và không có tác dụng thay thế thuốc chữa bệnh" | NĐ 15/2018/NĐ-CP Đ27 | `metadata_mismatch` |

Nhóm 1 và nhóm 3 cùng ánh xạ sang `prohibited_claim` vì `prediction-event.schema.json` hiện chỉ có ba loại check. Nếu nhóm quyết định tách riêng nhóm 3, cần thêm giá trị mới vào schema.

## 3. Nhãn cho mỗi tuyên bố

| Nhãn | Khi nào dùng |
|---|---|
| Vi phạm | Tuyên bố thuộc một trong bốn nhóm và có căn cứ để kết luận |
| Không vi phạm | Tuyên bố đúng luật, ví dụ "hỗ trợ cải thiện", "bổ sung dưỡng chất", hoặc có kèm tài liệu chứng minh |
| NEI | Không đủ thông tin để kết luận: chữ trên ảnh không đọc được, công dụng mơ hồ, cần hồ sơ công bố nhưng không tìm được |

Dùng NEI thay vì đoán. NEI tương ứng với `status = INDETERMINATE` trong Prediction Event.

## 4. Các trường hợp dễ nhầm

- **Câu khuyến cáo bắt buộc** ("không phải là thuốc…") là dấu hiệu **tuân thủ**, không phải vi phạm, dù trong câu có chữ "thuốc chữa bệnh".
- **"Tốt nhất" nói về giá hoặc khuyến mãi** ("ưu đãi tốt nhất", "giá tốt nhất") nằm ngoài phạm vi đề tài. Gán Không vi phạm, trừ khi nhóm quyết định mở rộng phạm vi sang lỗi về giá.
- **Viết lách kiểm duyệt** (`V.I KH.U Ẩ.N`, `tr.ị mụn`) **không phải là một nhóm lỗi**. Đọc tuyên bố sau khi bỏ dấu chấm rồi gán nhãn theo nội dung.
- **Bài ngoài phạm vi** (thuốc thủy sản, nước giặt, giày dép) không gán nhãn, đánh dấu loại khỏi tập Gold.
- **Dịch vụ y tế** (phòng khám, bệnh viện) khác với TPBVSK: không áp yêu cầu câu khuyến cáo của NĐ 15/2018, nhưng nhóm 2 và nhóm 3 vẫn áp dụng.

## 5. Việc còn chờ chốt

- [ ] Tra văn bản gốc cho hai ô "cần đối chiếu" ở mục 2.
- [ ] Thống nhất bốn nhóm với ba loại `checks.type` trong contract (mục "Pending Data Team Integration" của `contracts/README.md`).
- [ ] Cách lưu nhiều tuyên bố của cùng một bài trong file nhãn.
- [ ] Quy trình pilot: 100 mẫu, gán nhãn độc lập (mù), tính Cohen's Kappa, đạt ngưỡng ≥ 0,75 trước khi gán tập Gold.
