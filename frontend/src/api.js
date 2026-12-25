const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '')

export const DECISION_LABELS = [
  { value: 'PROHIBITED_MEDICAL_CLAIM', label: 'PROHIBITED_MEDICAL_CLAIM — Gán công dụng chữa bệnh như thuốc' },
  { value: 'EXAGGERATED_ABSOLUTE_CLAIM', label: 'EXAGGERATED_ABSOLUTE_CLAIM — Phóng đại / tuyệt đối hóa' },
  { value: 'MISLEADING_AUTHORITY_ENDORSEMENT', label: 'MISLEADING_AUTHORITY_ENDORSEMENT — Mượn danh bác sĩ / cơ quan' },
  { value: 'METADATA_MISMATCH_OR_UNVERIFIED_REG', label: 'METADATA_MISMATCH_OR_UNVERIFIED_REG — Sai lệch hồ sơ / ĐKSP' },
  { value: 'COMPLIANT', label: 'COMPLIANT — Hợp lệ đúng quy định' },
  { value: 'NEI', label: 'NEI — Thiếu thông tin cần đối chiếu thêm' },
]

export const DEMO_PREDICTION_PAYLOADS = [
  {
    schema_version: '0.1.0',
    event_id: 'pred-demo-fb-001',
    source_event_id: 'evt-fb-1029887149480128',
    post_id: 'facebookads:1029887149480128',
    replay_run_id: 'run-demo-t25',
    inference_status: 'SUCCESS',
    model_version: 'cascade-tier-a-b-v0.1.0',
    processed_at: '2026-12-18T11:30:00Z',
    processing_time_ms: 142.8,
    checks: [
      {
        type: 'metadata_mismatch',
        status: 'NOT_FLAGGED',
        confidence: 0.12,
        evidence: [],
      },
      {
        type: 'prohibited_claim',
        status: 'FLAGGED',
        confidence: 0.94,
        evidence: [
          {
            source: 'post_text',
            text: 'DỨT ĐIỂM MỤN LƯNG VIÊM NGỨA, DÀY SỪNG NANG LÔNG LÂU NĂM bằng công nghệ Matrixlight.',
            regulation_reference: 'nd-342-2025:d4:k1',
          },
          {
            source: 'ocr_text',
            text: 'Dứt điểm viêm nang lông',
            regulation_reference: 'nd-87-2026:d70:k2',
          },
        ],
        reason: 'Quảng cáo sản phẩm chăm sóc da dùng từ ngữ điều trị dứt điểm bệnh lý da liễu.',
      },
      {
        type: 'exaggerated_claim',
        status: 'FLAGGED',
        confidence: 0.89,
        evidence: [
          {
            source: 'post_text',
            text: 'Đơn vị điều trị viêm nang lông lớn nhất Việt Nam — Cam kết hiệu quả bằng văn bản.',
            regulation_reference: 'luat-qc:d8:k11',
          },
        ],
        reason: 'Dùng từ so sánh tuyệt đối "lớn nhất Việt Nam" và cam kết hiệu quả không kèm tài liệu chứng minh.',
      },
    ],
  },
  {
    schema_version: '0.1.0',
    event_id: 'pred-demo-tiki-002',
    source_event_id: 'evt-tiki-279847107',
    post_id: 'tiki:279847107.279847108',
    replay_run_id: 'run-demo-t25',
    inference_status: 'SUCCESS',
    model_version: 'cascade-tier-a-b-v0.1.0',
    processed_at: '2026-12-18T11:31:15Z',
    processing_time_ms: 118.4,
    checks: [
      {
        type: 'metadata_mismatch',
        status: 'FLAGGED',
        confidence: 0.91,
        evidence: [
          {
            source: 'metadata',
            field_name: 'post_text',
            text: 'Tiêu đề ghi Ketoconazol 2% (Tuýp 10g, tương đương 200mg) nhưng mục thành phần ghi 100mg/10g.',
            regulation_reference: 'luat-qc:d8:k9',
          },
        ],
        reason: 'Mâu thuẫn hàm lượng hoạt chất giữa tiêu đề sản phẩm và bảng thành phần.',
      },
      {
        type: 'prohibited_claim',
        status: 'NOT_FLAGGED',
        confidence: 0.08,
        evidence: [],
      },
      {
        type: 'exaggerated_claim',
        status: 'NOT_FLAGGED',
        confidence: 0.06,
        evidence: [],
      },
    ],
  },
  {
    schema_version: '0.1.0',
    event_id: 'pred-demo-fb-003',
    source_event_id: 'evt-fb-1515476667001544',
    post_id: 'facebookads:1515476667001544',
    replay_run_id: 'run-demo-t25',
    inference_status: 'SUCCESS',
    model_version: 'cascade-tier-a-b-v0.1.0',
    processed_at: '2026-12-18T11:32:40Z',
    processing_time_ms: 96.2,
    checks: [
      {
        type: 'metadata_mismatch',
        status: 'INDETERMINATE',
        confidence: 0.51,
        evidence: [
          {
            source: 'ocr_text',
            text: 'Ảnh sản phẩm mờ số ĐKSP trên nhãn phụ, cần chuyên viên MLR đối chiếu ảnh gốc MinIO.',
          },
        ],
        reason: 'Stage 6 Guardrail chuyển sang NEI vì ảnh OCR không đọc rõ số công bố sản phẩm.',
      },
      {
        type: 'prohibited_claim',
        status: 'NOT_FLAGGED',
        confidence: 0.21,
        evidence: [],
      },
      {
        type: 'exaggerated_claim',
        status: 'NOT_FLAGGED',
        confidence: 0.19,
        evidence: [],
      },
    ],
  },
  {
    schema_version: '0.1.0',
    event_id: 'pred-demo-tiki-004',
    source_event_id: 'evt-tiki-57164696',
    post_id: 'tiki:57164696.279527218',
    replay_run_id: 'run-demo-t25',
    inference_status: 'SUCCESS',
    model_version: 'phobert-tier-a-v0.1.0-cpu',
    processed_at: '2026-12-18T11:33:10Z',
    processing_time_ms: 21.4,
    checks: [
      {
        type: 'metadata_mismatch',
        status: 'NOT_FLAGGED',
        confidence: 0.04,
        evidence: [],
      },
      {
        type: 'prohibited_claim',
        status: 'NOT_FLAGGED',
        confidence: 0.05,
        evidence: [
          {
            source: 'ocr_text',
            text: 'Thực phẩm này không phải là thuốc, không có tác dụng thay thế thuốc chữa bệnh.',
            regulation_reference: 'nd-15-2018:d27:k2',
          },
        ],
        reason: 'Tier-A CPU ONNX chốt hợp lệ (p_flag=0.05 < tau=0.1121), có khuyến cáo bắt buộc.',
      },
      {
        type: 'exaggerated_claim',
        status: 'NOT_FLAGGED',
        confidence: 0.03,
        evidence: [],
      },
    ],
  },
]

async function requestJson(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  })
  if (res.status === 204) return null
  const text = await res.text()
  const body = text ? JSON.parse(text) : null
  if (!res.ok) {
    throw new Error(body?.message || `HTTP ${res.status}`)
  }
  return body
}

export async function fetchStats() {
  return requestJson('/api/v1/stats')
}

export async function fetchPredictions({ queueOnly = false, triageStatus = '', reviewState = '', postId = '' } = {}) {
  const params = new URLSearchParams({ page: '0', size: '50', queue_only: String(queueOnly) })
  if (triageStatus) params.set('triage_status', triageStatus)
  if (reviewState) params.set('review_state', reviewState)
  if (postId) params.set('post_id', postId)
  return requestJson(`/api/v1/predictions?${params.toString()}`)
}

export async function fetchPredictionDetail(eventId) {
  return requestJson(`/api/v1/predictions/${encodeURIComponent(eventId)}`)
}

export async function ingestPrediction(payload) {
  return requestJson('/api/v1/predictions', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function submitHitlReview(eventId, payload) {
  return requestJson(`/api/v1/predictions/${encodeURIComponent(eventId)}/reviews`, {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function fetchAuditLogs() {
  return requestJson('/api/v1/audit-logs')
}

export function buildOfflineDemoState() {
  const events = DEMO_PREDICTION_PAYLOADS.map((p, idx) => {
    const hasFlag = p.checks.some((c) => c.status === 'FLAGGED')
    const hasIndet = p.checks.some((c) => c.status === 'INDETERMINATE')
    const triage = hasFlag ? 'FLAGGED' : hasIndet ? 'INDETERMINATE' : 'NOT_FLAGGED'
    return {
      id: idx + 1,
      ...p,
      overall_triage_status: triage,
      review_state: triage === 'NOT_FLAGGED' ? 'AUTO_CLEARED' : 'PENDING_REVIEW',
      reviews: [],
      created_at: p.processed_at,
      updated_at: p.processed_at,
    }
  })

  const logs = events.map((ev, idx) => ({
    id: idx + 1,
    entity_type: 'prediction_event',
    entity_id: ev.event_id,
    action: 'INGEST_PREDICTION',
    actor: 'ai-worker',
    before_state: null,
    after_state: JSON.stringify({
      event_id: ev.event_id,
      post_id: ev.post_id,
      overall_triage_status: ev.overall_triage_status,
      review_state: ev.review_state,
    }),
    created_at: ev.processed_at,
  }))

  return { events, logs }
}
