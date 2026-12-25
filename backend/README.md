# VietRegGuard HITL Backend (T23)

Spring Boot 4.1.2 (Java 21) + PostgreSQL REST API nhận `prediction-event` v0.1.0 từ Stage 6 Guardrail (`contracts/prediction-event.schema.json`), lọc hàng chờ ca `FLAGGED` / `INDETERMINATE` (NEI) cho Dashboard HITL (`T25`) và lưu vết `hitl_audit_logs`.

## 1. Cấu trúc Database (`V1__init_hitl_schema.sql`)

- `prediction_events`: lưu metadata sự kiện AI (`event_id` UNIQUE idempotent), `overall_triage_status` (`FLAGGED`, `INDETERMINATE`, `NOT_FLAGGED`, `ERROR`), `review_state` (`PENDING_REVIEW`, `IN_REVIEW`, `REVIEWED`, `AUTO_CLEARED`), `raw_payload`.
- `prediction_checks`: các nhóm check (`metadata_mismatch`, `prohibited_claim`, `exaggerated_claim`) kèm `confidence`, `reason`, `evidence_json`.
- `hitl_reviews`: quyết định gán nhãn lại của chuyên viên MLR theo 6 nhãn chuẩn (`decision_label`, `regulation_reference`, `reviewer_note`, `reviewer_id`).
- `hitl_audit_logs`: nhật ký kiểm toán (`INGEST_PREDICTION`, `SUBMIT_REVIEW`, `UPDATE_REVIEW`, `DELETE_PREDICTION`) lưu `before_state` & `after_state`.

## 2. REST API Endpoints

| Method & Path | Chức năng |
|---|---|
| `GET /health` | Healthcheck đơn giản (`UP`) |
| `POST /api/v1/predictions` | Nhận & validate `prediction-event` v0.1.0 (idempotent theo `event_id`) |
| `GET /api/v1/predictions?queue_only=true&triage_status=FLAGGED&review_state=PENDING_REVIEW` | Lọc danh sách/hàng chờ HITL phân trang |
| `GET /api/v1/predictions/{eventId}` | Chi tiết event, checks và reviews kèm theo |
| `DELETE /api/v1/predictions/{eventId}` | Xóa event và ghi audit log |
| `POST /api/v1/predictions/{eventId}/reviews` | Lưu nhãn duyệt HITL của chuyên viên MLR |
| `GET /api/v1/predictions/{eventId}/reviews` | Xem lịch sử review của 1 event |
| `PUT /api/v1/reviews/{reviewId}` | Cập nhật nhãn review HITL |
| `GET /api/v1/audit-logs?entity_type=...&entity_id=...` | Truy vấn vết kiểm toán |
| `GET /api/v1/stats` | Thống kê tổng hợp phục vụ React Dashboard (`T25`) |

## 3. Chạy & kiểm thử

```bash
# Chạy bộ integration test (dùng H2 MODE=PostgreSQL, không cần bật Postgres)
cd backend
./mvnw test

# Chạy thật với PostgreSQL (cấu hình biến trong .env gốc)
SPRING_DATASOURCE_URL=jdbc:postgresql://localhost:5432/se363 \
SPRING_DATASOURCE_USERNAME=se363 \
SPRING_DATASOURCE_PASSWORD=your_password \
./mvnw spring-boot:run
```
