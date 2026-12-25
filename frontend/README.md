# VietRegGuard MLR HITL Dashboard (T25)

React 19 + Vite 8 dashboard phục vụ chuyên viên MLR thẩm định các ca `FLAGGED` / `INDETERMINATE` (NEI) từ Backend Spring Boot (`T23`).

## Chạy demo kết nối Backend `T23`

```bash
# Terminal 1: bật PostgreSQL & Spring Boot API (mặc định :8085)
cd backend
./mvnw spring-boot:run

# Terminal 2: bật React Dashboard (:5173, tự proxy /api -> localhost:8085)
cd frontend
npm install
npm run dev
```

Mở `http://localhost:5173` → bấm nút **"Nạp 4 mẫu Demo vào Backend"** ở góc trên phải để đẩy ngay 4 Prediction Event chuẩn vào DB và thao tác chấm HITL + xem Audit Log. Nếu Backend chưa bật, giao diện tự chuyển sang **Chế độ Demo Offline** để trình diễn trực tiếp.
