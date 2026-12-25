import { useCallback, useEffect, useMemo, useState } from 'react'
import './App.css'
import {
  DECISION_LABELS,
  DEMO_PREDICTION_PAYLOADS,
  buildOfflineDemoState,
  fetchAuditLogs,
  fetchPredictionDetail,
  fetchPredictions,
  fetchStats,
  ingestPrediction,
  submitHitlReview,
} from './api'

const CHECK_TYPE_TITLES = {
  metadata_mismatch: '1. Đối chiếu Metadata / Hồ sơ ĐKSP',
  prohibited_claim: '2. Tuyên bố Cấm / Chữa bệnh như thuốc',
  exaggerated_claim: '3. Phóng đại / Tuyệt đối hóa công dụng',
}

function formatTime(iso) {
  if (!iso) return '—'
  try {
    return new Date(iso).toLocaleString('vi-VN')
  } catch {
    return iso
  }
}

function computeLocalStats(events) {
  const byTriage = { FLAGGED: 0, INDETERMINATE: 0, NOT_FLAGGED: 0, ERROR: 0 }
  const byReview = { PENDING_REVIEW: 0, IN_REVIEW: 0, REVIEWED: 0, AUTO_CLEARED: 0 }
  const byDecision = {}
  let queueCount = 0
  for (const ev of events) {
    byTriage[ev.overall_triage_status] = (byTriage[ev.overall_triage_status] || 0) + 1
    byReview[ev.review_state] = (byReview[ev.review_state] || 0) + 1
    if (ev.overall_triage_status === 'FLAGGED' || ev.overall_triage_status === 'INDETERMINATE') {
      queueCount += 1
    }
    for (const r of ev.reviews || []) {
      byDecision[r.decision_label] = (byDecision[r.decision_label] || 0) + 1
    }
  }
  return {
    total_events: events.length,
    hitl_queue_count: queueCount,
    pending_review_count: byReview.PENDING_REVIEW,
    reviewed_count: byReview.REVIEWED,
    by_triage_status: byTriage,
    by_review_state: byReview,
    by_decision_label: byDecision,
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState('queue')
  const [offlineMode, setOfflineMode] = useState(false)
  const [banner, setBanner] = useState(null)

  const [events, setEvents] = useState([])
  const [stats, setStats] = useState(null)
  const [auditLogs, setAuditLogs] = useState([])
  const [selectedEventId, setSelectedEventId] = useState('')
  const [fetchedDetail, setFetchedDetail] = useState(null)

  const [queueOnly, setQueueOnly] = useState(true)
  const [triageFilter, setTriageFilter] = useState('')
  const [stateFilter, setStateFilter] = useState('')
  const [postQuery, setPostQuery] = useState('')
  const [loading, setLoading] = useState(false)

  // HITL review form state
  const [claimId, setClaimId] = useState('C1')
  const [decisionLabel, setDecisionLabel] = useState('PROHIBITED_MEDICAL_CLAIM')
  const [regulationRef, setRegulationRef] = useState('Nghị định 15/2018/NĐ-CP Điều 27')
  const [reviewerNote, setReviewerNote] = useState('')
  const [reviewerId, setReviewerId] = useState('Nghia')
  const [submitting, setSubmitting] = useState(false)

  // Offline demo storage kept in React state when backend is unavailable
  const [offlineData, setOfflineData] = useState(() => buildOfflineDemoState())

  const loadData = useCallback(async () => {
    setLoading(true)
    try {
      const [statsRes, pageRes, logsRes] = await Promise.all([
        fetchStats(),
        fetchPredictions({
          queueOnly,
          triageStatus: triageFilter,
          reviewState: stateFilter,
          postId: postQuery.trim(),
        }),
        fetchAuditLogs(),
      ])
      setOfflineMode(false)
      setStats(statsRes)
      const list = pageRes?.content || []
      setEvents(list)
      setAuditLogs(logsRes || [])
      if (list.length > 0 && !list.some((e) => e.event_id === selectedEventId)) {
        setSelectedEventId(list[0].event_id)
      } else if (list.length === 0) {
        setSelectedEventId('')
        setFetchedDetail(null)
      }
      setBanner(null)
    } catch {
      setOfflineMode(true)
      const filtered = offlineData.events.filter((e) => {
        if (queueOnly && !['FLAGGED', 'INDETERMINATE'].includes(e.overall_triage_status)) return false
        if (triageFilter && e.overall_triage_status !== triageFilter) return false
        if (stateFilter && e.review_state !== stateFilter) return false
        if (postQuery.trim() && !e.post_id.toLowerCase().includes(postQuery.trim().toLowerCase())) return false
        return true
      })
      setEvents(filtered)
      setStats(computeLocalStats(offlineData.events))
      setAuditLogs(offlineData.logs)
      if (filtered.length > 0 && !filtered.some((e) => e.event_id === selectedEventId)) {
        setSelectedEventId(filtered[0].event_id)
      }
      setBanner({
        type: 'info',
        text: 'Đang chạy ở Chế độ Demo Offline (chưa kết nối Spring Boot Backend :8085). Bạn vẫn có thể chấm duyệt và xem Audit Log trực tiếp trên trình duyệt.',
      })
    } finally {
      setLoading(false)
    }
  }, [offlineData, postQuery, queueOnly, selectedEventId, stateFilter, triageFilter])

  useEffect(() => {
    let cancelled = false
    Promise.resolve().then(() => {
      if (!cancelled) loadData()
    })
    return () => {
      cancelled = true
    }
  }, [loadData])

  useEffect(() => {
    if (!selectedEventId || offlineMode) return
    let cancelled = false
    fetchPredictionDetail(selectedEventId)
      .then((detail) => {
        if (!cancelled) setFetchedDetail(detail)
      })
      .catch(() => {})
    return () => {
      cancelled = true
    }
  }, [offlineMode, selectedEventId])

  const selectedDetail = useMemo(() => {
    if (!selectedEventId) return null
    if (offlineMode) {
      return offlineData.events.find((e) => e.event_id === selectedEventId) || null
    }
    if (fetchedDetail?.event_id === selectedEventId) return fetchedDetail
    return events.find((e) => e.event_id === selectedEventId) || null
  }, [events, fetchedDetail, offlineData.events, offlineMode, selectedEventId])

  const handleSeedBackend = async () => {
    setLoading(true)
    try {
      for (const payload of DEMO_PREDICTION_PAYLOADS) {
        await ingestPrediction(payload)
      }
      setBanner({ type: 'info', text: 'Đã nạp 4 Prediction Event mẫu vào Backend PostgreSQL / H2 thành công.' })
      await loadData()
    } catch (err) {
      setBanner({ type: 'error', text: `Không nạp được vào Backend (:8085): ${err.message}` })
    } finally {
      setLoading(false)
    }
  }

  const handleSubmitReview = async (e) => {
    e.preventDefault()
    if (!selectedDetail) return
    setSubmitting(true)
    try {
      if (offlineMode) {
        const now = new Date().toISOString()
        const newReview = {
          id: Date.now(),
          event_id: selectedDetail.event_id,
          post_id: selectedDetail.post_id,
          claim_id: claimId.trim() || null,
          decision_label: decisionLabel,
          regulation_reference: regulationRef.trim() || null,
          reviewer_note: reviewerNote.trim() || null,
          reviewer_id: reviewerId.trim() || 'Nghia',
          created_at: now,
          updated_at: now,
        }
        const nextEvents = offlineData.events.map((ev) =>
          ev.event_id === selectedDetail.event_id
            ? { ...ev, review_state: 'REVIEWED', reviews: [newReview, ...(ev.reviews || [])], updated_at: now }
            : ev
        )
        const newLog = {
          id: offlineData.logs.length + 1,
          entity_type: 'hitl_review',
          entity_id: String(newReview.id),
          action: 'SUBMIT_REVIEW',
          actor: newReview.reviewer_id,
          before_state: JSON.stringify({ event_id: selectedDetail.event_id, event_review_state: selectedDetail.review_state }),
          after_state: JSON.stringify({ decision_label: decisionLabel, event_review_state: 'REVIEWED' }),
          created_at: now,
        }
        setOfflineData({ events: nextEvents, logs: [newLog, ...offlineData.logs] })
        setReviewerNote('')
        setBanner({ type: 'info', text: `Đã lưu nhãn HITL (${decisionLabel}) cho ${selectedDetail.post_id}.` })
      } else {
        await submitHitlReview(selectedDetail.event_id, {
          claim_id: claimId.trim() || null,
          decision_label: decisionLabel,
          regulation_reference: regulationRef.trim() || null,
          reviewer_note: reviewerNote.trim() || null,
          reviewer_id: reviewerId.trim() || 'Nghia',
        })
        setReviewerNote('')
        setBanner({ type: 'info', text: `Đã ghi nhận nhãn HITL (${decisionLabel}) vào Backend & Audit Log.` })
        await loadData()
      }
    } catch (err) {
      setBanner({ type: 'error', text: `Lỗi lưu HITL review: ${err.message}` })
    } finally {
      setSubmitting(false)
    }
  }

  const displayedLogs = useMemo(() => auditLogs.slice(0, 100), [auditLogs])

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>VietRegGuard · MLR HITL Dashboard (T25)</h1>
          <p>Thẩm định quảng cáo y tế Việt Nam · Cascade S1–S6 + Prediction Event v0.1.0</p>
        </div>
        <div className="topbar-actions">
          <span className={`mode-pill ${offlineMode ? 'offline' : 'live'}`}>
            {offlineMode ? 'Chế độ Demo Offline' : 'Đã kết nối Backend API (T23)'}
          </span>
          <button type="button" className="btn btn-primary" onClick={handleSeedBackend} disabled={loading}>
            Nạp 4 mẫu Demo vào Backend
          </button>
          <button type="button" className="btn btn-secondary" onClick={loadData} disabled={loading}>
            Làm mới
          </button>
        </div>
      </header>

      <main className="main-container">
        {banner && (
          <div className={`banner ${banner.type}`}>
            <span>{banner.text}</span>
            <button type="button" className="btn btn-light" onClick={() => setBanner(null)}>Đóng</button>
          </div>
        )}

        <section className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-label">Tổng Prediction Events</div>
            <div className="kpi-value">{stats?.total_events ?? 0}</div>
            <div className="kpi-sub">Nhận qua POST /api/v1/predictions</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Hàng chờ HITL (FLAGGED / NEI)</div>
            <div className="kpi-value">{stats?.hitl_queue_count ?? 0}</div>
            <div className="kpi-sub">Cần chuyên viên MLR xác nhận</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Đang chờ duyệt</div>
            <div className="kpi-value">{stats?.pending_review_count ?? 0}</div>
            <div className="kpi-sub">Trạng thái PENDING_REVIEW</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Đã thẩm định</div>
            <div className="kpi-value">{stats?.reviewed_count ?? 0}</div>
            <div className="kpi-sub">Đã lưu vết hitl_audit_logs</div>
          </div>
        </section>

        <nav className="tabs-bar">
          <button
            type="button"
            className={`tab-btn ${activeTab === 'queue' ? 'active' : ''}`}
            onClick={() => setActiveTab('queue')}
          >
            Hàng chờ HITL ({events.length})
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === 'audit' ? 'active' : ''}`}
            onClick={() => setActiveTab('audit')}
          >
            Nhật ký Kiểm toán ({displayedLogs.length})
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === 'pipeline' ? 'active' : ''}`}
            onClick={() => setActiveTab('pipeline')}
          >
            Tổng quan T19 · T21 · T26
          </button>
        </nav>

        {activeTab === 'queue' && (
          <section className="workbench">
            <aside className="panel">
              <div className="panel-header">
                <span>Danh sách sự kiện</span>
                <span className="kpi-sub">{loading ? 'Đang tải...' : `${events.length} bài`}</span>
              </div>
              <div className="filter-box">
                <input
                  className="input"
                  placeholder="Tìm theo post_id (facebookads / tiki)..."
                  value={postQuery}
                  onChange={(e) => setPostQuery(e.target.value)}
                />
                <div className="filter-row">
                  <select className="select" value={triageFilter} onChange={(e) => setTriageFilter(e.target.value)}>
                    <option value="">Tất cả Triage</option>
                    <option value="FLAGGED">FLAGGED</option>
                    <option value="INDETERMINATE">INDETERMINATE (NEI)</option>
                    <option value="NOT_FLAGGED">NOT_FLAGGED</option>
                    <option value="ERROR">ERROR</option>
                  </select>
                  <select className="select" value={stateFilter} onChange={(e) => setStateFilter(e.target.value)}>
                    <option value="">Tất cả trạng thái</option>
                    <option value="PENDING_REVIEW">PENDING_REVIEW</option>
                    <option value="REVIEWED">REVIEWED</option>
                    <option value="AUTO_CLEARED">AUTO_CLEARED</option>
                  </select>
                </div>
                <label className="checkbox-row">
                  <input type="checkbox" checked={queueOnly} onChange={(e) => setQueueOnly(e.target.checked)} />
                  <span>Chỉ hiện hàng chờ cần duyệt (FLAGGED + INDETERMINATE)</span>
                </label>
              </div>
              <div className="queue-list">
                {events.length === 0 ? (
                  <div style={{ padding: '20px', color: '#64748b', fontSize: '0.86rem' }}>
                    Không có sự kiện khớp bộ lọc. Hãy bỏ tích "Chỉ hiện hàng chờ" hoặc bấm "Nạp 4 mẫu Demo vào Backend".
                  </div>
                ) : (
                  events.map((ev) => (
                    <div
                      key={ev.event_id}
                      className={`queue-item ${ev.event_id === selectedEventId ? 'selected' : ''}`}
                      onClick={() => setSelectedEventId(ev.event_id)}
                    >
                      <div className="queue-top">
                        <span className="post-id">{ev.post_id}</span>
                        <span className={`badge badge-${ev.overall_triage_status}`}>{ev.overall_triage_status}</span>
                      </div>
                      <div className="queue-meta">
                        <span>{ev.event_id}</span>
                        <span className={`badge badge-${ev.review_state}`}>{ev.review_state}</span>
                      </div>
                    </div>
                  ))
                )}
              </div>
            </aside>

            <section className="panel">
              <div className="panel-header">
                <span>Chi tiết Bằng chứng & Chấm duyệt MLR</span>
                {selectedDetail && (
                  <span className={`badge badge-${selectedDetail.overall_triage_status}`}>
                    {selectedDetail.overall_triage_status}
                  </span>
                )}
              </div>
              {!selectedDetail ? (
                <div style={{ padding: '24px', color: '#64748b' }}>Chọn một bài đăng bên trái để xem chi tiết.</div>
              ) : (
                <div className="detail-body">
                  <div className="meta-strip">
                    <div className="meta-item">
                      <strong>Post ID</strong>
                      <span>{selectedDetail.post_id}</span>
                    </div>
                    <div className="meta-item">
                      <strong>Model / Inference</strong>
                      <span>{selectedDetail.model_version || '—'} ({selectedDetail.inference_status})</span>
                    </div>
                    <div className="meta-item">
                      <strong>Processed At · Latency</strong>
                      <span>{formatTime(selectedDetail.processed_at)} · {selectedDetail.processing_time_ms ?? '—'} ms</span>
                    </div>
                  </div>

                  <div>
                    <h3 style={{ margin: '0 0 10px', fontSize: '0.94rem' }}>Kết quả 3 nhóm kiểm tra AI</h3>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                      {(selectedDetail.checks || []).map((chk, idx) => (
                        <div key={chk.id || `${chk.check_type}-${idx}`} className="check-card">
                          <div className="check-head">
                            <span className="check-title">
                              {CHECK_TYPE_TITLES[chk.check_type || chk.type] || chk.check_type || chk.type}
                            </span>
                            <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
                              {chk.confidence != null && (
                                <span style={{ fontSize: '0.78rem', color: '#475569' }}>
                                  conf={(chk.confidence * 100).toFixed(0)}%
                                </span>
                              )}
                              <span className={`badge badge-${chk.status}`}>{chk.status}</span>
                            </div>
                          </div>
                          {chk.reason && <div style={{ fontSize: '0.84rem', color: '#334155' }}>{chk.reason}</div>}
                          {(chk.evidence || []).map((ev, eIdx) => (
                            <div key={eIdx} className="evidence-item">
                              <div className="evidence-tags">
                                <span className="tag-chip">{ev.source}</span>
                                {ev.field_name && <span className="tag-chip">{ev.field_name}</span>}
                                {ev.regulation_reference && (
                                  <span className="tag-chip law">{ev.regulation_reference}</span>
                                )}
                              </div>
                              <div>{ev.text}</div>
                            </div>
                          ))}
                        </div>
                      ))}
                    </div>
                  </div>

                  <form className="review-form" onSubmit={handleSubmitReview}>
                    <div style={{ fontWeight: 700, fontSize: '0.92rem' }}>Quyết định của Chuyên viên MLR (HITL)</div>
                    <div className="form-grid">
                      <div className="form-group">
                        <label>Nhãn chốt chuẩn (6 lớp DATA-02)</label>
                        <select className="select" value={decisionLabel} onChange={(e) => setDecisionLabel(e.target.value)}>
                          {DECISION_LABELS.map((opt) => (
                            <option key={opt.value} value={opt.value}>{opt.label}</option>
                          ))}
                        </select>
                      </div>
                      <div className="form-group">
                        <label>Mã Claim (nếu chấm theo claim)</label>
                        <input className="input" value={claimId} onChange={(e) => setClaimId(e.target.value)} placeholder="C1" />
                      </div>
                      <div className="form-group">
                        <label>Điều luật tham chiếu</label>
                        <input
                          className="input"
                          value={regulationRef}
                          onChange={(e) => setRegulationRef(e.target.value)}
                          placeholder="Nghị định 15/2018/NĐ-CP Điều 27"
                        />
                      </div>
                      <div className="form-group">
                        <label>Chuyên viên MLR (`reviewer_id`)</label>
                        <input
                          className="input"
                          value={reviewerId}
                          onChange={(e) => setReviewerId(e.target.value)}
                          required
                        />
                      </div>
                    </div>
                    <div className="form-group">
                      <label>Ghi chú thẩm định (`reviewer_note`)</label>
                      <textarea
                        className="textarea"
                        rows={2}
                        value={reviewerNote}
                        onChange={(e) => setReviewerNote(e.target.value)}
                        placeholder="Nhập lý do xác nhận vi phạm / hợp lệ / yêu cầu bổ sung hồ sơ..."
                      />
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
                      <button type="submit" className="btn btn-primary" disabled={submitting}>
                        {submitting ? 'Đang lưu...' : 'Lưu nhãn HITL & Ghi Audit Log'}
                      </button>
                    </div>
                  </form>

                  {(selectedDetail.reviews || []).length > 0 && (
                    <div>
                      <h3 style={{ margin: '0 0 8px', fontSize: '0.9rem' }}>Lịch sử đã chấm trên sự kiện này</h3>
                      {selectedDetail.reviews.map((rev) => (
                        <div key={rev.id} className="evidence-item" style={{ borderLeftColor: '#4f46e5' }}>
                          <div className="evidence-tags">
                            <span className="tag-chip law">{rev.decision_label}</span>
                            {rev.claim_id && <span className="tag-chip">{rev.claim_id}</span>}
                            <span className="tag-chip">MLR: {rev.reviewer_id}</span>
                            <span className="tag-chip">{formatTime(rev.created_at)}</span>
                          </div>
                          <div>{rev.regulation_reference || '—'} · {rev.reviewer_note || 'Không có ghi chú'}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </section>
          </section>
        )}

        {activeTab === 'audit' && (
          <section className="panel">
            <div className="panel-header">
              <span>Nhật ký Kiểm toán (`hitl_audit_logs`)</span>
              <span className="kpi-sub">{displayedLogs.length} bản ghi gần nhất</span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Thời gian</th>
                    <th>Entity</th>
                    <th>Hành động</th>
                    <th>Tác nhân</th>
                    <th>Trước (`before_state`)</th>
                    <th>Sau (`after_state`)</th>
                  </tr>
                </thead>
                <tbody>
                  {displayedLogs.map((log) => (
                    <tr key={log.id}>
                      <td>{formatTime(log.created_at)}</td>
                      <td className="code-cell">{log.entity_type} · {log.entity_id}</td>
                      <td><span className="tag-chip law">{log.action}</span></td>
                      <td>{log.actor}</td>
                      <td className="code-cell">{log.before_state || '—'}</td>
                      <td className="code-cell">{log.after_state || '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {activeTab === 'pipeline' && (
          <section className="pipeline-grid">
            <div className="stage-card">
              <h3>Tầng A · PhoBERT Classifier (T19 ONNX CPU)</h3>
              <p style={{ fontSize: '0.86rem', color: '#334155' }}>
                Chạy thuần CPU (<strong>21.47 ms/claim</strong>) với VnCoreNLP, lọc nhanh các claim sạch trước khi đụng GPU LLM.
              </p>
              <ul style={{ fontSize: '0.84rem', color: '#334155', paddingLeft: '18px' }}>
                <li>Ngưỡng hiệu chỉnh: <code>tau = 0.112105</code></li>
                <li>Recall tập <code>dev</code> / <code>test</code>: <strong>96.15% / 96.30%</strong></li>
                <li>Tỷ lệ giải quyết ngay ở Tầng A: <strong>33.75% – 34.57%</strong> (0 token GPU)</li>
              </ul>
            </div>
            <div className="stage-card">
              <h3>Stage 4 Dual-RAG (T16 KG + T17)</h3>
              <p style={{ fontSize: '0.86rem', color: '#334155' }}>
                Kết hợp truy hồi <strong>83 điều luật QC/Y tế Việt Nam</strong> (BM25 + Qdrant BGE-M3) và <strong>8 bộ ba Knowledge Graph</strong>.
              </p>
              <ul style={{ fontSize: '0.84rem', color: '#334155', paddingLeft: '18px' }}>
                <li>Luật QC VBHN 2025, NĐ 15/2018, NĐ 342/2025, NĐ 87/2026</li>
                <li>Khớp theo <code>product_scope</code> (<code>thuc_pham</code>, <code>my_pham</code>, <code>chung</code>)</li>
              </ul>
            </div>
            <div className="stage-card">
              <h3>Tầng B P–D–U & Guardrail S6 (T20 + T21)</h3>
              <p style={{ fontSize: '0.86rem', color: '#334155' }}>
                Tranh luận Prosecutor–Defender–Umpire trên vLLM <code>Qwen2.5-7B-AWQ</code>, kiểm tra trích dẫn NFKC chống bịa đặt trước khi xuất Event v0.1.0 sang T23.
              </p>
              <ul style={{ fontSize: '0.84rem', color: '#334155', paddingLeft: '18px' }}>
                <li>Sai <code>doc_id</code> hoặc không khớp chuỗi con NFKC → tự hạ nhãn <code>NEI</code></li>
                <li>Đồng bộ đầy đủ 4 hệ thống trong <code>eval/run_benchmark.py --in-process</code></li>
              </ul>
            </div>
          </section>
        )}
      </main>
    </div>
  )
}
