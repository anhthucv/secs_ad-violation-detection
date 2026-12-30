import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import './App.css'
import Metrics from './Metrics'
import {
  CHECK_LABELS,
  DECISION_LABELS,
  DEMO_PREDICTION_PAYLOADS,
  REVIEW_LABELS,
  TRIAGE_LABELS,
  buildOfflineDemoState,
  claimsOf,
  fetchAuditLogs,
  fetchPredictionDetail,
  fetchPredictions,
  fetchStats,
  formatLaw,
  ingestPrediction,
  platformOf,
  submitHitlReview,
} from './api'

const ACTION_LABELS = {
  INGEST_PREDICTION: 'Nhận kết quả',
  SUBMIT_REVIEW: 'Duyệt bài',
  UPDATE_REVIEW: 'Sửa kết quả duyệt',
  DELETE_PREDICTION: 'Xóa kết quả',
}

const decisionName = (value) => DECISION_LABELS.find((d) => d.value === value)?.label || value

function parseState(text) {
  try {
    return JSON.parse(text) || {}
  } catch {
    return {}
  }
}

function describeChange(log) {
  const before = parseState(log.before_state)
  const after = parseState(log.after_state)
  const from = before.event_review_state || before.review_state
  const to = after.event_review_state || after.review_state
  return [
    after.claim_id,
    after.decision_label && decisionName(after.decision_label),
    TRIAGE_LABELS[after.overall_triage_status],
    to && (from && from !== to ? `${REVIEW_LABELS[from] || from} → ${REVIEW_LABELS[to] || to}` : REVIEW_LABELS[to] || to),
  ].filter(Boolean).join(', ') || '—'
}

function Status({ value }) {
  return <span className={`status ${value}`}>{TRIAGE_LABELS[value] || value}</span>
}

/** Only the open claim shows the form; the others are buttons, so a click anywhere on them opens them. */
function ClaimCard({ claim, open, onOpen, children }) {
  const law = claim.law && formatLaw(claim.law)
  const downgraded = claim.reason?.includes('[Guardrail')
  const reason = claim.reason?.replace(/\s*\[?Guardrail downgraded[\s\S]*$/, '')
  const head = (
    <>
      <span className="claim-head">
        {claim.id && <strong>{claim.id}</strong>}
        <span>{claim.source}</span>
        <span className={`status ${claim.status}`}>AI: {claim.verdict}</span>
        {claim.id && <span className="reviewed">{claim.review ? `Đã duyệt: ${decisionName(claim.review.decision_label)}` : 'Chưa duyệt'}</span>}
      </span>
      <span className="zone claim-text">
        <span className="zone-name">Nội dung claim</span>
        {claim.text}
      </span>
    </>
  )
  if (claim.id && !open) return <button type="button" className="claim" onClick={onOpen}>{head}</button>
  return (
    <div className={`claim ${open ? 'open' : ''}`} id={open ? 'open-claim' : undefined} tabIndex={open ? -1 : undefined}>
      {head}
      {(law || reason || downgraded) && (
        <div className="claim-why">
          {law && (
            <p className="zone" title={claim.law}>
              <span className="zone-name">Điều luật</span>
              {[law.name, law.article].filter(Boolean).join(', ')}
            </p>
          )}
          {(reason || downgraded) && (
            <p className="zone">
              <span className="zone-name">Lý do</span>
              {[reason, downgraded && 'Trích dẫn luật không khớp nên hệ thống hạ xuống chưa đủ thông tin.'].filter(Boolean).join(' ')}
            </p>
          )}
        </div>
      )}
      {open && children}
    </div>
  )
}

function ReviewForm({ claim, reviewerId, onReviewer, submitting, offline, onSubmit }) {
  const last = claim?.review
  return (
    <form className="decision" onSubmit={(e) => onSubmit(e, claim?.id ?? null)}>
      <fieldset>
        <legend>Nhãn đúng của {claim ? 'claim' : 'bài'}</legend>
        {DECISION_LABELS.map((opt) => (
          <label key={opt.value} className="option">
            <input type="radio" name="decision_label" value={opt.value} defaultChecked={last?.decision_label === opt.value} required />
            <span>{opt.label}<small>{opt.hint}</small></span>
          </label>
        ))}
      </fieldset>
      <div className="fields">
        <label>
          Người duyệt
          <input name="reviewer_id" className="input" value={reviewerId} onChange={(e) => onReviewer(e.target.value)} pattern=".*\S.*" required />
        </label>
        <label>
          Điều luật
          <input name="regulation_reference" className="input" placeholder="Nghị định 15/2018, Điều 27" defaultValue={last?.regulation_reference || ''} />
        </label>
        <label>
          Ghi chú
          <input name="reviewer_note" className="input" defaultValue={last?.reviewer_note || ''} />
        </label>
        <button type="submit" className="btn primary" disabled={submitting}>
          {submitting ? 'Đang lưu' : 'Lưu nhãn'}
        </button>
      </div>
      {offline && <p className="note">Đang dùng dữ liệu mẫu, nhãn sẽ mất khi tải lại trang</p>}
    </form>
  )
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
  const [reviewerId, setReviewerId] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [picked, setPicked] = useState(null)
  const moveFocus = useRef(false)

  // Offline demo storage kept in React state when backend is unavailable
  const [offlineData, setOfflineData] = useState(() => buildOfflineDemoState())

  const loadData = useCallback(async (keepSelected = false) => {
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
      if (keepSelected) return
      if (list.length > 0 && !list.some((e) => e.event_id === selectedEventId)) {
        setSelectedEventId(list[0].event_id)
      } else if (list.length === 0) {
        setSelectedEventId('')
        setFetchedDetail(null)
      }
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
      .catch(() => { })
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
      setBanner({ type: 'info', text: 'Đã nạp 4 bài mẫu' })
      await loadData()
    } catch (err) {
      setBanner({ type: 'error', text: `Không nạp được bài mẫu: ${err.message}` })
    } finally {
      setLoading(false)
    }
  }

  const claims = useMemo(() => (selectedDetail ? claimsOf(selectedDetail) : []), [selectedDetail])
  const claimIds = claims.filter((c) => c.id).map((c) => c.id)
  const unreviewed = claims.filter((c) => c.id && !c.review).map((c) => c.id)
  // a pick belongs to one post; otherwise open the first claim still to review
  const activeClaimId = (picked?.event === selectedEventId && picked.claim) || unreviewed[0] || null

  useEffect(() => {
    if (!moveFocus.current) return
    moveFocus.current = false
    document.getElementById('open-claim')?.focus()
  }, [activeClaimId])

  const handleSubmitReview = async (e, claimId) => {
    e.preventDefault()
    const form = e.currentTarget
    const field = (name) => form.elements[name].value.trim()
    const review = {
      claim_id: claimId,
      decision_label: field('decision_label'),
      regulation_reference: field('regulation_reference') || null,
      reviewer_note: field('reviewer_note') || null,
      reviewer_id: reviewerId.trim(),
    }
    const { event_id: eventId, post_id: postId } = selectedDetail
    const position = claimIds.indexOf(claimId)
    const next = [...claimIds.slice(position + 1), ...claimIds.slice(0, position)].find((id) => unreviewed.includes(id))
    const reviewState = next ? 'IN_REVIEW' : 'REVIEWED'
    setSubmitting(true)
    try {
      if (offlineMode) {
        const now = new Date().toISOString()
        const newReview = { id: Date.now(), event_id: eventId, post_id: postId, ...review, created_at: now, updated_at: now }
        const nextEvents = offlineData.events.map((ev) =>
          ev.event_id === eventId
            ? { ...ev, review_state: reviewState, reviews: [newReview, ...(ev.reviews || [])], updated_at: now }
            : ev
        )
        const newLog = {
          id: offlineData.logs.length + 1,
          entity_type: 'hitl_review',
          entity_id: String(newReview.id),
          action: 'SUBMIT_REVIEW',
          actor: newReview.reviewer_id,
          before_state: JSON.stringify({ event_id: eventId, event_review_state: selectedDetail.review_state }),
          after_state: JSON.stringify({ claim_id: claimId, decision_label: review.decision_label, event_review_state: reviewState }),
          created_at: now,
        }
        setOfflineData({ events: nextEvents, logs: [newLog, ...offlineData.logs] })
      } else {
        await submitHitlReview(eventId, review)
        setFetchedDetail(await fetchPredictionDetail(eventId))
        // an unfinished post stays open even when the status filter no longer matches it
        await loadData(Boolean(next))
      }
      moveFocus.current = Boolean(next)
      setPicked(next ? { event: eventId, claim: next } : null)
      setBanner({
        type: 'info',
        text: `Đã lưu nhãn ${decisionName(review.decision_label)} cho ${claimId ? `${claimId} của ` : ''}${postId}${next ? '' : '. Bài này đã duyệt xong'}`,
      })
    } catch (err) {
      setBanner({ type: 'error', text: `Chưa lưu được: ${err.message}` })
    } finally {
      setSubmitting(false)
    }
  }

  // ReviewForm is keyed by claim, so one claim's label cannot be saved on the next
  const formProps = { reviewerId, onReviewer: setReviewerId, submitting, offline: offlineMode, onSubmit: handleSubmitReview }

  const displayedLogs = useMemo(() => auditLogs.slice(0, 100), [auditLogs])

  const openTab = (id) => {
    setActiveTab(id)
    window.scrollTo({ top: 0, behavior: 'instant' })
  }

  const tabs = [
    ['queue', `Hàng chờ (${events.length})`],
    ['metrics', 'Chỉ số'],
    ['audit', 'Nhật ký'],
  ]

  return (
    <>
      <header className="topbar">
        <h1>VietRegGuard</h1>
        <nav aria-label="Màn hình">
          {tabs.map(([id, name]) => (
            <button type="button" key={id} aria-current={activeTab === id ? 'page' : undefined} onClick={() => openTab(id)}>
              {name}
            </button>
          ))}
        </nav>
        <div className="topbar-side">
          <span className={`connection ${offlineMode ? 'offline' : 'live'}`}>
            {offlineMode ? 'Dữ liệu mẫu, chưa kết nối máy chủ' : 'Đã kết nối máy chủ'}
          </span>
          <button type="button" className="btn" onClick={handleSeedBackend} disabled={loading}>Nạp bài mẫu</button>
          <button type="button" className="btn" onClick={() => loadData()} disabled={loading}>Làm mới</button>
        </div>
      </header>

      <main>
        {banner && (
          <div className={`notice ${banner.type}`} role={banner.type === 'error' ? 'alert' : 'status'}>
            <span>{banner.text}</span>
            <button type="button" className="btn" onClick={() => setBanner(null)}>Đóng</button>
          </div>
        )}

        {activeTab === 'queue' && (
          <div className="workbench">
            <aside className="card queue">
              <div className="filters">
                <input
                  className="input"
                  aria-label="Tìm theo mã bài"
                  placeholder="Tìm theo mã bài"
                  value={postQuery}
                  onChange={(e) => setPostQuery(e.target.value)}
                />
                <div className="filter-row">
                  <select className="select" aria-label="Lọc theo kết quả" value={triageFilter} onChange={(e) => setTriageFilter(e.target.value)}>
                    <option value="">Mọi kết quả</option>
                    {Object.entries(TRIAGE_LABELS).map(([value, name]) => <option key={value} value={value}>{name}</option>)}
                  </select>
                  <select className="select" aria-label="Lọc theo trạng thái duyệt" value={stateFilter} onChange={(e) => setStateFilter(e.target.value)}>
                    <option value="">Mọi trạng thái</option>
                    {['PENDING_REVIEW', 'IN_REVIEW', 'REVIEWED', 'AUTO_CLEARED'].map((value) => (
                      <option key={value} value={value}>{REVIEW_LABELS[value]}</option>
                    ))}
                  </select>
                </div>
                <label className="checkbox-row">
                  <input type="checkbox" checked={queueOnly} onChange={(e) => setQueueOnly(e.target.checked)} />
                  <span>Chỉ hiện bài nghi vi phạm hoặc thiếu thông tin</span>
                </label>
              </div>
              <div className="queue-list">
                {events.length === 0 && (
                  <p className="empty">{loading ? 'Đang tải' : 'Không có bài khớp bộ lọc. Bỏ bớt điều kiện lọc để xem thêm.'}</p>
                )}
                {events.map((ev) => (
                  <button
                    type="button"
                    key={ev.event_id}
                    aria-current={ev.event_id === selectedEventId}
                    className="queue-item"
                    onClick={() => setSelectedEventId(ev.event_id)}
                  >
                    <span className="line">
                      <strong>{platformOf(ev.post_id)}</strong>
                      <span>{REVIEW_LABELS[ev.review_state] || ev.review_state}</span>
                    </span>
                    <span className="line">
                      <span className="code">{ev.post_id.slice(ev.post_id.indexOf(':') + 1)}</span>
                      <Status value={ev.overall_triage_status} />
                    </span>
                  </button>
                ))}
              </div>
            </aside>

            {!selectedDetail ? (
              <section className="card"><p className="empty">Chọn một bài bên trái để xem chi tiết</p></section>
            ) : (
              <article className="card review">
                <header className="post-head">
                  <h2>{platformOf(selectedDetail.post_id)}</h2>
                  <Status value={selectedDetail.overall_triage_status} />
                  <p className="code">{selectedDetail.post_id}</p>
                  {claimIds.length > 0 && <p>Đã duyệt {claimIds.length - unreviewed.length}/{claimIds.length} claim</p>}
                </header>

                {(selectedDetail.checks || [])
                  .filter((chk) => !chk.evidence?.length && chk.status !== 'NOT_FLAGGED')
                  .map((chk) => (
                    <p key={chk.check_type || chk.type} className="unread">
                      <Status value={chk.status} /> {CHECK_LABELS[chk.check_type || chk.type]}{chk.reason && `: ${chk.reason}`}
                    </p>
                  ))}

                <ol className="claims">
                  {claims.map((claim, i) => (
                    <li key={claim.id || i}>
                      <ClaimCard
                        claim={claim}
                        open={claim.id !== null && claim.id === activeClaimId}
                        onOpen={() => setPicked({ event: selectedDetail.event_id, claim: claim.id })}
                      >
                        <ReviewForm key={`${selectedDetail.event_id}-${claim.id}-${claim.review?.id}`} claim={claim} {...formProps} />
                      </ClaimCard>
                    </li>
                  ))}
                </ol>

                {claimIds.length === 0 && (
                  <section className="whole-post">
                    <h3>Kết luận cho cả bài</h3>
                    <p className="note">Bài này chưa có mã claim nên chỉ gán được một nhãn chung</p>
                    <ReviewForm key={`${selectedDetail.event_id}-${selectedDetail.reviews?.length}`} {...formProps} />
                  </section>
                )}

                {(selectedDetail.reviews || []).length > 0 && (
                  <details className="history">
                    <summary>Các lần duyệt trước ({selectedDetail.reviews.length})</summary>
                    <ul>
                      {selectedDetail.reviews.map((rev) => (
                        <li key={rev.id}>
                          <strong>{[rev.claim_id, decisionName(rev.decision_label)].filter(Boolean).join(', ')}</strong>
                          <span>{rev.reviewer_id}, {formatTime(rev.created_at)}</span>
                          {rev.regulation_reference && <p>{rev.regulation_reference}</p>}
                          {rev.reviewer_note && <p>{rev.reviewer_note}</p>}
                        </li>
                      ))}
                    </ul>
                  </details>
                )}

                <dl className="processing">
                  <div><dt>Model</dt><dd>{selectedDetail.model_version || '—'} ({selectedDetail.inference_status})</dd></div>
                  <div><dt>Xử lý lúc</dt><dd>{formatTime(selectedDetail.processed_at)}</dd></div>
                  <div><dt>Thời gian</dt><dd>{selectedDetail.processing_time_ms ?? '—'} ms</dd></div>
                  <div><dt>Mã sự kiện</dt><dd>{selectedDetail.event_id}</dd></div>
                </dl>
              </article>
            )}
          </div>
        )}

        {activeTab === 'metrics' && <Metrics stats={stats} offlineEvents={offlineMode ? offlineData.events : null} />}

        {activeTab === 'audit' && (
          <section className="card">
            <h2>Nhật ký</h2>
            <p className="note">{displayedLogs.length} bản ghi gần nhất</p>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Thời gian</th>
                    <th scope="col">Hành động</th>
                    <th scope="col">Người thực hiện</th>
                    <th scope="col">Thay đổi</th>
                    <th scope="col">Đối tượng</th>
                  </tr>
                </thead>
                <tbody>
                  {displayedLogs.map((log) => (
                    <tr key={log.id}>
                      <td className="num">{formatTime(log.created_at)}</td>
                      <td>{ACTION_LABELS[log.action] || log.action}</td>
                      <td>{log.actor}</td>
                      <td>
                        {describeChange(log)}
                        <details>
                          <summary>Dữ liệu gốc</summary>
                          <p className="code">Trước: {log.before_state || '—'}</p>
                          <p className="code">Sau: {log.after_state || '—'}</p>
                        </details>
                      </td>
                      <td className="code">{log.entity_type} {log.entity_id}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </main>
    </>
  )
}
