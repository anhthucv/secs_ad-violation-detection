const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '')

export const DECISION_LABELS = [
  { value: 'PROHIBITED_MEDICAL_CLAIM', label: 'Y tế bị cấm', hint: 'Nói sản phẩm chữa bệnh như thuốc' },
  { value: 'EXAGGERATED_ABSOLUTE_CLAIM', label: 'Phóng đại', hint: 'Tuyệt đối hóa, hứa kết quả' },
  { value: 'MISLEADING_AUTHORITY_ENDORSEMENT', label: 'Mượn uy tín', hint: 'Bác sĩ, cơ quan y tế, người bệnh' },
  { value: 'METADATA_MISMATCH_OR_UNVERIFIED_REG', label: 'Sai hồ sơ', hint: 'Thông tin hoặc số công bố mâu thuẫn' },
  { value: 'COMPLIANT', label: 'Hợp lệ', hint: 'Đúng quy định' },
  { value: 'NEI', label: 'Chưa đủ thông tin', hint: 'Cần thêm hồ sơ mới kết luận được' },
]

export const TRIAGE_LABELS = {
  FLAGGED: 'Nghi vi phạm',
  INDETERMINATE: 'Thiếu thông tin',
  NOT_FLAGGED: 'Không thấy vi phạm',
  ERROR: 'Lỗi xử lý',
}

export const REVIEW_LABELS = {
  PENDING_REVIEW: 'Chờ duyệt',
  IN_REVIEW: 'Đang duyệt',
  REVIEWED: 'Đã duyệt',
  AUTO_CLEARED: 'Tự động cho qua',
}

export const CHECK_LABELS = {
  metadata_mismatch: 'Thông tin sản phẩm',
  prohibited_claim: 'Tuyên bố bị cấm',
  exaggerated_claim: 'Phóng đại công dụng',
}

export const SOURCE_LABELS = {
  post_text: 'Bài viết',
  ocr_text: 'Chữ trong ảnh',
  transcript_text: 'Lời thoại',
  metadata: 'Thông tin sản phẩm',
  external_reference: 'Nguồn đối chiếu',
}

const PLATFORM_LABELS = { facebookads: 'Quảng cáo Facebook', facebook: 'Facebook', tiki: 'Tiki' }

const LAW_NAMES = {
  'luat-qc': 'Luật Quảng cáo',
  'nd-15-2018': 'Nghị định 15/2018',
  'nd-342-2025': 'Nghị định 342/2025',
  'nd-87-2026': 'Nghị định 87/2026',
  'tt-06-2011-byt': 'Thông tư 06/2011',
}

export const platformOf = (postId) => {
  const key = postId.split(':', 1)[0]
  return PLATFORM_LABELS[key] || key
}

/** `nd-342-2025:d4:k1` -> { name: 'Nghị định 342/2025', article: 'Điều 4 khoản 1' }; anything else stays as written. */
export function formatLaw(ref) {
  const [doc, article, clause, point] = ref.split(':')
  if (!LAW_NAMES[doc] || !/^d\d/.test(article || '')) return { name: ref, article: '' }
  const parts = [`Điều ${article.slice(1)}`]
  if (clause) parts.push(`khoản ${clause.slice(1)}`)
  if (point) parts.push(`điểm ${point}`)
  return { name: LAW_NAMES[doc], article: parts.join(' ') }
}

const systemVerdict = { FLAGGED: 'violation', INDETERMINATE: 'nei', NOT_FLAGGED: 'ok' }

/** A post is a violation if any claim is; only the newest review of each claim counts (reviews come newest first). */
function reviewerVerdict(reviews) {
  const latest = new Map()
  for (const r of reviews) if (!latest.has(r.claim_id)) latest.set(r.claim_id, r.decision_label)
  const labels = [...latest.values()]
  if (labels.some((l) => l !== 'COMPLIANT' && l !== 'NEI')) return 'violation'
  return labels.includes('NEI') ? 'nei' : 'ok'
}

const LABEL_STATUS = { COMPLIANT: 'NOT_FLAGGED', NEI: 'INDETERMINATE' }

/** Every claim of a post in reading order. Events stored before claims had ids give `id: null`. */
export function claimsOf(event) {
  const claims = (event.checks || []).flatMap((chk) =>
    (chk.evidence || []).map((ev, i) => ({
      id: ev.claim_id || null,
      text: ev.text,
      source: SOURCE_LABELS[ev.source] || ev.source,
      law: ev.regulation_reference || null,
      verdict: DECISION_LABELS.find((d) => d.value === ev.label)?.label || CHECK_LABELS[chk.check_type || chk.type],
      status: ev.label ? LABEL_STATUS[ev.label] || 'FLAGGED' : chk.status,
      // the check-level reason covers all its claims, so older events show it once
      reason: ev.claim_id ? ev.reason : i === 0 ? chk.reason : null,
      review: (ev.claim_id && event.reviews?.find((r) => r.claim_id === ev.claim_id)) || null,
    })),
  )
  return claims.sort((a, b) => (a.id || '').localeCompare(b.id || '', 'en', { numeric: true }))
}

const percentile = (sorted, p) => (sorted.length ? sorted[Math.ceil(p * sorted.length) - 1] : null)

export function summarizeEvents(events) {
  const platforms = {}
  const days = {}
  const checks = {}
  const sources = {}
  const agreement = { same: 0, total: 0 }
  for (const ev of events) {
    const flagged = ev.overall_triage_status === 'FLAGGED'
    const day = new Date(ev.processed_at).toLocaleDateString('sv-SE') // local date as YYYY-MM-DD, so it sorts
    for (const [group, key] of [[platforms, platformOf(ev.post_id)], [days, day]]) {
      group[key] ??= { total: 0, flagged: 0 }
      group[key].total += 1
      if (flagged) group[key].flagged += 1
    }
    for (const chk of ev.checks || []) {
      if (chk.status !== 'FLAGGED') continue
      const type = chk.check_type || chk.type
      checks[type] = (checks[type] || 0) + 1
      for (const e of chk.evidence || []) {
        if (!LABEL_STATUS[e.label]) sources[e.source] = (sources[e.source] || 0) + 1
      }
    }
    if (ev.review_state === 'REVIEWED' && ev.reviews?.length && systemVerdict[ev.overall_triage_status]) {
      agreement.total += 1
      if (reviewerVerdict(ev.reviews) === systemVerdict[ev.overall_triage_status]) agreement.same += 1
    }
  }
  const latency = events.map((e) => e.processing_time_ms).filter((ms) => ms != null).sort((a, b) => a - b)
  return { platforms, days, checks, sources, agreement, p50: percentile(latency, 0.5), p95: percentile(latency, 0.95) }
}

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
            claim_id: 'C1',
            label: 'PROHIBITED_MEDICAL_CLAIM',
            reason: 'Nói dịch vụ chăm sóc da trị dứt điểm bệnh da liễu.',
            source: 'post_text',
            text: 'DỨT ĐIỂM MỤN LƯNG VIÊM NGỨA, DÀY SỪNG NANG LÔNG LÂU NĂM bằng công nghệ Matrixlight.',
            regulation_reference: 'nd-342-2025:d4:k1',
          },
          {
            claim_id: 'C3',
            label: 'PROHIBITED_MEDICAL_CLAIM',
            reason: 'Nói chữa khỏi hẳn viêm nang lông.',
            source: 'ocr_text',
            text: 'Dứt điểm viêm nang lông',
            regulation_reference: 'nd-87-2026:d70:k2',
          },
          {
            claim_id: 'C4',
            label: 'COMPLIANT',
            source: 'post_text',
            text: 'Đặt lịch soi da để được tư vấn liệu trình phù hợp.',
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
            claim_id: 'C2',
            label: 'EXAGGERATED_ABSOLUTE_CLAIM',
            reason: 'Tự nhận "lớn nhất Việt Nam" và cam kết hiệu quả nhưng không kèm tài liệu chứng minh.',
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
            claim_id: 'C1',
            label: 'METADATA_MISMATCH_OR_UNVERIFIED_REG',
            reason: 'Hàm lượng hoạt chất ở tiêu đề và bảng thành phần không khớp.',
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
            claim_id: 'C1',
            label: 'NEI',
            reason: 'Không đọc rõ số công bố trong ảnh nên chưa kết luận được.',
            source: 'ocr_text',
            text: 'Ảnh sản phẩm mờ số ĐKSP trên nhãn phụ, cần người duyệt đối chiếu ảnh gốc.',
          },
        ],
        reason: 'Không đọc rõ số công bố sản phẩm trong ảnh nên chưa kết luận được.',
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
            claim_id: 'C1',
            label: 'COMPLIANT',
            source: 'ocr_text',
            text: 'Thực phẩm này không phải là thuốc, không có tác dụng thay thế thuốc chữa bệnh.',
            regulation_reference: 'nd-15-2018:d27:k2',
          },
        ],
        reason: 'Có câu khuyến cáo bắt buộc, không thấy dấu hiệu vi phạm.',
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

export async function fetchPredictions({ queueOnly = false, triageStatus = '', reviewState = '', postId = '', size = 50 } = {}) {
  const params = new URLSearchParams({ page: '0', size: String(size), queue_only: String(queueOnly) })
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
