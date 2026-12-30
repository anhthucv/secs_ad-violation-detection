# Contracts

## Prediction Event v0.1.0

Post Event mô tả bài đăng được replay vào `posts.raw`. Prediction Event mô tả kết quả AI Worker gửi vào `predictions.raw` để Spark xử lý tiếp. Kết quả ghi nhận dấu hiệu cần xem xét. Kết luận pháp lý cuối cùng cần được đánh giá riêng. [Post Event Schema](post-event.schema.json) · [Prediction Event Schema](prediction-event.schema.json)

### Field Reference Table

Trường tùy chọn được bỏ khỏi JSON khi không có giá trị phù hợp. Chuỗi không rỗng có độ dài tối thiểu 1.

#### Cấp event

| Field | Type | Required / Optional / Conditional | Khi nào có? | Khi nào không có? | Ý nghĩa |
| --- | --- | --- | --- | --- | --- |
| `schema_version` | Chuỗi cố định `0.1.0` | Required | Mọi event | — | Phiên bản contract do AI Worker dùng khi xuất payload. |
| `event_id` | Chuỗi không rỗng | Required | Mọi event | — | ID riêng do AI Worker tạo cho Prediction Event, ví dụ `prediction-0001`. |
| `source_event_id` | Chuỗi không rỗng | Required | Mọi event | — | AI Worker sao chép `event_id` của Post Event nguồn, ví dụ `event-0002`. |
| `post_id` | Chuỗi không rỗng | Required | Mọi event | — | AI Worker sao chép `post_id` từ Post Event nguồn, ví dụ `post-image-001`. |
| `replay_run_id` | Chuỗi không rỗng | Required | Mọi event | — | AI Worker sao chép phiên replay từ Post Event nguồn, ví dụ `run-0001`. |
| `inference_status` | Chuỗi `SUCCESS`, `PARTIAL` hoặc `FAILED` | Required | Mọi event | — | AI Worker tổng hợp mức hoàn thành của ba nhóm kiểm tra, ví dụ `SUCCESS` khi cả ba nhóm đã chạy xong. |
| `model_version` | Chuỗi không rỗng | Optional | Nên có khi AI Worker biết phiên bản mô hình hoặc cấu hình AI thực tế đã dùng. | Khi không có thông tin phiên bản thực tế, ví dụ lỗi trước khi tải mô hình. | Phiên bản để truy vết lần xử lý, ví dụ `demo-ai-config-v1`. |
| `processed_at` | Chuỗi `date-time` có múi giờ | Required | Mọi event, kể cả `FAILED` | — | Đồng hồ AI Worker ghi thời điểm chốt kết quả hoặc lỗi, ví dụ `2026-11-20T02:00:04Z`. |
| `processing_time_ms` | Số ≥ 0, có thể lẻ | Optional | Khi AI Worker đo được thời gian xử lý. | Khi chưa đo hoặc không thu được số đo. | Thời gian xử lý tính bằng mili giây, ví dụ `124.5`. |
| `checks` | Mảng object check, tối đa ba phần tử, mỗi loại tối đa một lần | Required | Mọi event. Mảng có ba check với `SUCCESS`, từ một đến ba với `PARTIAL` và rỗng với `FAILED`. | — | Kết quả của từng nhóm do AI Worker ghi lại, ví dụ `[]` khi tải mô hình thất bại trước khi có kết quả. |
| `error` | Object gồm `code` và `message` | Conditional | Bắt buộc với `FAILED`. Tùy chọn với `PARTIAL` để tóm tắt lỗi kỹ thuật chung ảnh hưởng đến các nhóm chưa hoàn thành. | Luôn bỏ với `SUCCESS`. Với `PARTIAL`, có thể bỏ khi lỗi ở cấp check đã đủ rõ hoặc không có lỗi chung cần tóm tắt. | Lỗi cấp event do AI Worker ghi nhận, ví dụ `{"code":"TRANSCRIPT_FAILED","message":"Không tạo được bản chép lời."}`. |

#### Cấp check

| Field | Type | Required / Optional / Conditional | Khi nào có? | Khi nào không có? | Ý nghĩa |
| --- | --- | --- | --- | --- | --- |
| `checks[].type` | Chuỗi `metadata_mismatch`, `prohibited_claim` hoặc `exaggerated_claim` | Required | Mọi check được liệt kê | — | Nhóm do AI Worker chạy, ví dụ `metadata_mismatch` để đối chiếu metadata. |
| `checks[].status` | Chuỗi `FLAGGED`, `NOT_FLAGGED`, `INDETERMINATE` hoặc `ERROR` | Required | Mọi check được liệt kê | — | Kết quả hoặc lỗi kỹ thuật do check trả về, ví dụ `INDETERMINATE` khi đã đối chiếu nhưng thiếu hồ sơ. |
| `checks[].confidence` | Số trong đoạn [0, 1] | Optional, cấm với `ERROR` | Khi có điểm tin cậy thực do mô hình cung cấp cho kết quả check. | Với lỗi kỹ thuật, check dựa trên luật hoặc kết quả mà mô hình không trả điểm. | Mức tin cậy của kết quả, ví dụ `0.8` cho dấu hiệu phóng đại. |
| `checks[].evidence` | Mảng object evidence | Required | Mọi check được liệt kê, kể cả khi giá trị là `[]`. | — | Đoạn trích hoặc mô tả do check thu thập từ bài đăng, dữ liệu trích xuất hoặc nguồn đối chiếu, ví dụ `[{"source":"ocr_text","text":"Túi chịu được mọi tải trọng, không bao giờ rách."}]`. |
| `checks[].reason` | Chuỗi không rỗng | Optional | Khi AI Worker có giải thích hữu ích về kết quả, thông tin còn thiếu hoặc lỗi kỹ thuật. Nên có nếu `FLAGGED` dùng mảng bằng chứng rỗng. | Khi kết quả và bằng chứng đã đủ rõ hoặc không có giải thích bổ sung. | Giải thích ngắn, ví dụ `Không tạo được bản chép lời video giới thiệu lớp làm gốm.` |

#### Cấp evidence

| Field | Type | Required / Optional / Conditional | Khi nào có? | Khi nào không có? | Ý nghĩa |
| --- | --- | --- | --- | --- | --- |
| `evidence[].claim_id` | Chuỗi 1 đến 64 ký tự | Optional | Khi bằng chứng là một claim đã được mô hình chấm. | Khi bằng chứng không gắn với claim nào. | Mã claim trong bài để người duyệt chọn đúng claim, ví dụ `C1`. |
| `evidence[].label` | Một trong sáu nhãn claim | Optional | Khi có `claim_id`. | Khi chưa có nhãn riêng cho claim. | Nhãn hệ thống chấm cho claim. Một check có thể chứa cả claim hợp lệ, nên đọc trường này để biết claim nào vi phạm, ví dụ `COMPLIANT`. |
| `evidence[].reason` | Chuỗi không rỗng | Optional | Khi có lý do cho riêng claim. | Khi không có lý do riêng. | Lý do của riêng claim, ví dụ `Nói sản phẩm chữa khỏi bệnh.` |
| `evidence[].source` | Chuỗi `post_text`, `ocr_text`, `transcript_text`, `metadata` hoặc `external_reference` | Required | Mỗi phần tử bằng chứng | — | Nguồn AI Worker ghi nhận, lần lượt là văn bản bài đăng, văn bản OCR, bản chép lời, metadata hoặc nguồn ngoài. Ví dụ `ocr_text`. |
| `evidence[].text` | Chuỗi không rỗng | Required | Mỗi phần tử bằng chứng | — | Đoạn trích hoặc mô tả từ nguồn đã ghi, ví dụ `Túi chịu được mọi tải trọng, không bao giờ rách.` |
| `evidence[].reference_url` | Chuỗi URI tuyệt đối | Optional | Khi có địa chỉ của nguồn tham chiếu ngoài mà AI Worker đã dùng. | Khi chỉ trích từ bài đăng hoặc khi nguồn đối chiếu không có URI đã biết. | Địa chỉ để truy vết nguồn, ví dụ `https://registry.example/shops/demo-002`. |
| `evidence[].field_name` | Chuỗi không rỗng | Optional | Khi bằng chứng đề cập đến một trường metadata cụ thể. | Khi không có trường metadata cụ thể để chỉ ra. | Tên trường theo dữ liệu mà AI Worker đối chiếu, ví dụ `publisher_name`. |
| `evidence[].regulation_reference` | Chuỗi không rỗng | Optional | Khi check xác định được căn cứ quy định từ nguồn đối chiếu. | Khi chưa xác định được căn cứ quy định. | Mã hoặc tên tham chiếu quy định. `DEMO-REG-01 (mã tham chiếu giả định)` chỉ minh họa cách điền trường. |

#### Object lỗi

| Field | Type | Required / Optional / Conditional | Khi nào có? | Khi nào không có? | Ý nghĩa |
| --- | --- | --- | --- | --- | --- |
| `error.code` | Chuỗi không rỗng, chưa có enum | Required trong `error` | Mọi object lỗi | Khi event bỏ `error`. | Mã do AI Worker dùng để phân loại lỗi, ví dụ `MODEL_LOAD_FAILED`. |
| `error.message` | Chuỗi không rỗng | Required trong `error` | Mọi object lỗi | Khi event bỏ `error`. | Mô tả lỗi do AI Worker cung cấp, ví dụ `Không tải được mô hình OCR để xử lý ảnh quảng cáo túi vải.` |

`checks[].error_code` chưa được dùng trong examples hoặc fixtures hiện có. Với `PARTIAL`, check ghi lỗi bằng `status: "ERROR"` và có thể mô tả nguyên nhân bằng `reason`. Mã `error.code` hiện phục vụ phân loại lỗi cấp event. Các nhu cầu phân loại lỗi theo nhóm cần được thống nhất trước khi mở rộng contract.

### Quy tắc trạng thái và bằng chứng

| `inference_status` | Quy tắc |
| --- | --- |
| `SUCCESS` | Cả ba nhóm đã hoàn thành và mỗi nhóm xuất hiện đúng một lần. Check có thể là `FLAGGED`, `NOT_FLAGGED` hoặc `INDETERMINATE`. |
| `PARTIAL` | Có ít nhất một check đã hoàn thành và ít nhất một nhóm chưa hoàn thành. Dùng `ERROR` để ghi lỗi kỹ thuật đã xác định ở cấp check hoặc bỏ nhóm chưa có kết quả. Nếu liệt kê đủ ba nhóm, ít nhất một check phải là `ERROR`. |
| `FAILED` | Không có kết quả check sử dụng được. Dùng `checks: []` và cung cấp `error`. |

| `checks[].status` | Ý nghĩa |
| --- | --- |
| `FLAGGED` | Đã kiểm tra và phát hiện dấu hiệu vi phạm cần xem xét. |
| `NOT_FLAGGED` | Đã kiểm tra và chưa phát hiện dấu hiệu. |
| `INDETERMINATE` | Đã kiểm tra nhưng thiếu bằng chứng hoặc thông tin để kết luận. Được tính là đã hoàn thành khi xác định trạng thái event. |
| `ERROR` | Lỗi kỹ thuật khiến nhóm kiểm tra chưa hoàn thành. |

`metadata_mismatch` đối chiếu metadata với dữ liệu tham chiếu. `prohibited_claim` kiểm tra dấu hiệu phát ngôn thuộc nhóm bị cấm. `exaggerated_claim` kiểm tra dấu hiệu phóng đại.

Dùng `evidence: []` khi chưa có bằng chứng cụ thể. Với `FLAGGED`, ưu tiên ghi bằng chứng hỗ trợ. Nếu kết quả đã xác định được dấu hiệu nhưng chưa lưu được bằng chứng phù hợp, có thể dùng `[]` và nên giải thích trong `reason`. Nếu thiếu bằng chứng đến mức chưa thể kết luận, dùng `INDETERMINATE`. Với `ERROR`, chỉ ghi bằng chứng thực sự thu thập được trước lỗi, nếu có. Dùng nguồn và đoạn trích đã ghi nhận để điền bằng chứng.

### Năm ví dụ Prediction Event

| Example | Khi nào AI Worker tạo payload này? | Post Event nguồn |
| --- | --- | --- |
| [prediction-success.json](examples/prediction/prediction-success.json) | `SUCCESS` khi hoàn thành cả ba nhóm và phát hiện dấu hiệu trên ảnh quảng cáo túi vải. Có thời gian đo, điểm mô hình và tham chiếu minh họa. | `event-0002` / `post-image-001` |
| [prediction-no-flags.json](examples/prediction/prediction-no-flags.json) | `SUCCESS` khi cả ba nhóm kiểm tra video lớp làm gốm đều trả `NOT_FLAGGED`. | `event-0003` / `post-video-001` |
| [prediction-indeterminate.json](examples/prediction/prediction-indeterminate.json) | `SUCCESS` khi cả ba nhóm đã chạy, trong đó nhóm metadata trả `INDETERMINATE` do thiếu hồ sơ cửa hàng cà phê. | `event-0001` / `post-text-001` |
| [prediction-partial.json](examples/prediction/prediction-partial.json) | `PARTIAL` khi có kết quả metadata nhưng lỗi tạo bản chép lời khiến hai nhóm phát ngôn chưa hoàn thành. Một nhóm ghi `ERROR`, nhóm còn lại được bỏ. `error` tóm tắt lỗi chung. | `event-0003` / `post-video-001` |
| [prediction-failed.json](examples/prediction/prediction-failed.json) | `FAILED` khi không tải được mô hình OCR và chưa có kết quả nhóm nào. | `event-0002` / `post-image-001` |

Các ví dụ có cùng bài đăng và phiên replay minh họa những kết quả xử lý có thể xảy ra. Đoạn OCR, bản chép lời, hồ sơ ngoài, điểm confidence và mã quy định minh họa là dữ liệu giả định. Đoạn `post_text` trong ví dụ cà phê lấy trực tiếp từ Post Event.

### Liên kết và validation

Chạy từ thư mục gốc repository với Node.js và npm có `npx`.

```sh
sh contracts/tests/validate-prediction.sh
sh contracts/tests/validate.sh
```

Script Prediction biên dịch JSON Schema Draft-07 ở strict mode bằng Ajv CLI và `ajv-formats`, kiểm tra mọi example và fixture, rồi đối chiếu vị trí lỗi, từ khóa validation và tham số liên quan của từng fixture invalid. `confidence-above-one.json` giữ `1.1` để kiểm tra giới hạn trên của `confidence`. Khi thêm fixture invalid, khai báo chẩn đoán mong đợi trong [check-prediction-contract.cjs](tests/check-prediction-contract.cjs).

Kiểm tra liên tệp đối chiếu `source_event_id` với `event_id` của Post Event và xác nhận `post_id`, `replay_run_id` trùng khớp. Các Prediction Event ví dụ có `event_id` riêng và duy nhất. Post Event hợp lệ dạng minimal và full dùng cùng các ID trong phiên `run-0001`. `replay-demo-001` chỉ xuất hiện trong các fixture Post Event invalid và nằm ngoài tập nguồn. JSON Schema kiểm tra cấu trúc từng payload. Việc đối chiếu dữ liệu nguồn chạy trong script. Script thứ hai kiểm tra toàn bộ Post Event của Task 2.05.

Prediction Event đặt `additionalProperties: false` ở cấp event, check, evidence và error để phát hiện khóa gõ sai hoặc chưa được thống nhất. Tất cả khóa của examples và fixtures hợp lệ hiện có đã được khai báo. Producer gửi khóa ngoài contract sẽ cần cập nhật payload trước khi dùng schema này. Post Event Schema và bộ test Task 2.05 giữ nguyên.

### Pending Data Team Integration

Các mục sau chờ Data Team xác nhận trong DATA-02.

- Quy tắc gán nhãn cho ba nhóm kiểm tra và tiêu chí dùng `INDETERMINATE` khi thiếu bằng chứng hoặc metadata đối chiếu.
- Cách tách `ERROR` khỏi nhãn vi phạm Ground Truth và theo dõi riêng như lỗi thực thi pipeline.
- Ánh xạ `claim_type` sang `checks.type` và `claim_source` sang `evidence.source`.
- Ánh xạ các trường bằng chứng và tham chiếu quy định.
- Cách biểu diễn nhiều claim trong cùng một bài đăng.
- Cách liên kết Ground Truth với Prediction Event khi đánh giá AI. Nhãn thật được quản lý riêng với đầu vào inference.
