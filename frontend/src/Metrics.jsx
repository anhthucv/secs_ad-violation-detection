import { useEffect, useMemo, useState } from 'react'
import { CHECK_LABELS, SOURCE_LABELS, TRIAGE_LABELS, fetchPredictions, summarizeEvents } from './api'
// Copy of ai/checkpoints/gold1000_stage5/comparison/tier_a_comparison.json; replace the file after retraining.
import comparison from './tier_a_comparison.json'

const MODEL_NAMES = {
  phobert_3seed: 'PhoBERT, trung bình 3 seed',
  alt_uitnlp_visobert: 'ViSoBERT',
  tfidf_svm: 'TF-IDF + SVM',
  tfidf_logreg: 'TF-IDF + LogReg',
}
const MODEL_COLUMNS = [
  ['test_recall', 'Recall'],
  ['test_precision', 'Precision'],
  ['test_f1', 'F1'],
  ['test_roc_auc', 'ROC-AUC'],
  ['test_tier_a_resolved_rate', 'Tự xử lý'],
]
const NOT_MEASURED = [
  'So sánh LLM có và không có RAG',
  'Tỉ lệ trích dẫn đúng nguồn',
  'Tỉ lệ kết luận bị hạ về chưa đủ thông tin',
  'Số bài mỗi giây và độ trễ hàng đợi Kafka',
]
const VIEWS = [
  ['operations', 'Vận hành'],
  ['model', 'Đánh giá model'],
]
const SAMPLE = 100

const percent = (part, total) => (total ? `${((part / total) * 100).toFixed(1)}%` : '—')
const ms = (value) => (value == null ? '—' : `${Math.round(value)} ms`)

function Stat({ label, value, note }) {
  return (
    <div className="stat">
      <dt>{label}</dt>
      <dd>{value}</dd>
      <p>{note}</p>
    </div>
  )
}

// One color family per panel. Inside a panel each item keeps its color however the bars are sorted.
const shades = (names, colors) => Object.fromEntries(names.map((name, i) => [name, colors[i]]))
const RESULT_COLORS = shades(
  [TRIAGE_LABELS.FLAGGED, TRIAGE_LABELS.INDETERMINATE, TRIAGE_LABELS.NOT_FLAGGED, TRIAGE_LABELS.ERROR],
  ['#f0524f', '#f7b731', '#2fbf71', '#a3a3a3'],
)
const PLATFORM_COLORS = shades(['Quảng cáo Facebook', 'Tiki', 'Facebook'], ['#2f80ed', '#6cb0fa', '#b3d7fd'])
const CHECK_COLORS = shades(
  [CHECK_LABELS.prohibited_claim, CHECK_LABELS.exaggerated_claim, CHECK_LABELS.metadata_mismatch],
  ['#8b5cf6', '#b08cfb', '#d8c7fd'],
)
const SOURCE_COLORS = shades(Object.values(SOURCE_LABELS), ['#0aa595', '#2cc4b3', '#6fdacd', '#a0e8df', '#c5f1eb'])

/** Bars share one scale: `value / max`. */
function BarList({ title, note, rows, max, colors }) {
  return (
    <section className="card">
      <h2>{title}</h2>
      <p className="note">{note}</p>
      {rows.length === 0 && <p className="empty">Chưa có dữ liệu</p>}
      <ul className="bars">
        {rows.map((row) => (
          <li key={row.name}>
            <span>{row.name}</span>
            <span className="num">{row.text}</span>
            <span className="track">
              <span style={{ width: `${max ? (row.value / max) * 100 : 0}%`, background: colors[row.name] }} />
            </span>
          </li>
        ))}
      </ul>
    </section>
  )
}

export default function Metrics({ stats, offlineEvents }) {
  const [fetched, setFetched] = useState([])
  const [error, setError] = useState('')
  const [view, setView] = useState('operations')

  // `stats` changes on every reload, so the refresh button also refreshes this sample.
  useEffect(() => {
    if (offlineEvents) return
    let cancelled = false
    fetchPredictions({ size: SAMPLE })
      .then((page) => {
        if (cancelled) return
        setFetched(page?.content || [])
        setError('')
      })
      .catch((err) => {
        if (!cancelled) setError(err.message)
      })
    return () => {
      cancelled = true
    }
  }, [offlineEvents, stats])

  const events = offlineEvents || fetched
  const summary = useMemo(() => summarizeEvents(events), [events])
  const total = stats?.total_events ?? 0
  const triage = stats?.by_triage_status || {}
  const days = Object.entries(summary.days).sort(([a], [b]) => a.localeCompare(b)).slice(-14)
  const busiest = Math.max(1, ...days.map(([, d]) => d.total))
  const counts = (group, names) =>
    Object.entries(group)
      .sort((a, b) => b[1] - a[1])
      .map(([key, n]) => ({ name: names[key] || key, value: n, text: n }))
  const checks = counts(summary.checks, CHECK_LABELS)
  const sources = counts(summary.sources, SOURCE_LABELS)
  const sample = `Tính trên ${events.length} bài mới nhất`

  return (
    <div className="metrics">
      <div className="switch" role="group" aria-label="Loại chỉ số">
        {VIEWS.map(([id, name]) => (
          <button type="button" key={id} aria-pressed={view === id} onClick={() => setView(id)}>{name}</button>
        ))}
      </div>

      {view === 'operations' && (
        <>
          {error && <p className="notice error" role="alert">Không tải được dữ liệu chi tiết: {error}</p>}
          <dl className="stats card">
            <Stat label="Bài đã kiểm" value={total} note={`${triage.ERROR || 0} bài lỗi xử lý`} />
            <Stat label="Nghi vi phạm" value={percent(triage.FLAGGED || 0, total)} note={`${triage.FLAGGED || 0} trên ${total} bài`} />
            <Stat label="Chờ duyệt" value={stats?.pending_review_count ?? 0} note={`${stats?.by_review_state?.IN_REVIEW ?? 0} đang duyệt, ${stats?.reviewed_count ?? 0} đã duyệt`} />
            <Stat
              label="Người duyệt đồng ý với hệ thống"
              value={percent(summary.agreement.same, summary.agreement.total)}
              note={`${summary.agreement.same} trên ${summary.agreement.total} bài đã duyệt, so ở mức bài`}
            />
            <Stat label="Thời gian xử lý, p95" value={ms(summary.p95)} note={`Trung vị ${ms(summary.p50)}`} />
          </dl>

          <div className="wide-narrow">
            <section className="card">
              <h2>Bài nghi vi phạm theo ngày</h2>
              <p className="note">{sample}, tối đa 14 ngày gần nhất</p>
              <p className="legend">
                <span><i className="bad" />Nghi vi phạm</span>
                <span><i />Các bài còn lại</span>
              </p>
              {days.length === 0 && <p className="empty">Chưa có dữ liệu</p>}
              <ol className="columns">
                {days.map(([day, d]) => (
                  <li key={day} title={`${day}: ${d.flagged} nghi vi phạm trên ${d.total} bài`}>
                    <span className="num">{d.flagged}/{d.total}</span>
                    <span className="column" style={{ height: `${(d.total / busiest) * 100}%` }}>
                      {d.total > d.flagged && <span style={{ flexGrow: d.total - d.flagged }} />}
                      {d.flagged > 0 && <span className="bad" style={{ flexGrow: d.flagged }} />}
                    </span>
                    <span className="num">{day.slice(8)}/{day.slice(5, 7)}</span>
                  </li>
                ))}
              </ol>
            </section>
            <BarList
              title="Kết quả kiểm định"
              colors={RESULT_COLORS}
              note={`Toàn bộ ${total} bài`}
              max={total}
              rows={Object.entries(TRIAGE_LABELS).map(([key, name]) => ({
                name,
                value: triage[key] || 0,
                text: `${triage[key] || 0} (${percent(triage[key] || 0, total)})`,
              }))}
            />
          </div>

          <div className="thirds">
            <BarList
              title="Tỉ lệ nghi vi phạm theo nền tảng"
              colors={PLATFORM_COLORS}
              note={sample}
              max={1}
              rows={Object.entries(summary.platforms).map(([name, p]) => ({
                name,
                value: p.flagged / p.total,
                text: `${percent(p.flagged, p.total)}, ${p.flagged}/${p.total} bài`,
              }))}
            />
            <BarList title="Bị gắn cờ theo nhóm" colors={CHECK_COLORS} note={`${sample}, đếm số bài`} rows={checks} max={checks[0]?.value} />
            <BarList title="Câu vi phạm nằm ở đâu" colors={SOURCE_COLORS} note={`${sample}, đếm số câu`} rows={sources} max={sources[0]?.value} />
          </div>
        </>
      )}

      {view === 'model' && (
        <>
          <section className="card">
            <h2>Model sàng lọc trên tập test</h2>
            <p className="notice stale">Kết quả cũ: đo trên bộ nhãn trước ngày 30/12/2026. Nhãn đã được sửa, cần train và đo lại.</p>
            <p className="note">862 claim đã gán nhãn, không phải dữ liệu đang vận hành. Mục tiêu Recall là 95%</p>
            <div className="table-wrap">
              <table className="numbers">
                <thead>
                  <tr>
                    <th scope="col">Model</th>
                    {MODEL_COLUMNS.map(([key, name]) => <th scope="col" key={key}>{name}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {comparison.groups.filter((g) => MODEL_NAMES[g.group]).map((g) => (
                    <tr key={g.group} className={g.group === comparison.select_best_group ? 'chosen' : ''}>
                      <th scope="row">{MODEL_NAMES[g.group]}</th>
                      {MODEL_COLUMNS.map(([key]) => <td key={key}>{percent(g.stats[key].mean, 1)}</td>)}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="note">Tự xử lý là phần claim được chốt hợp lệ mà không cần gọi mô hình ngôn ngữ</p>
          </section>

          <section className="card">
            <h2>Chưa đo</h2>
            <ul className="pending">
              {NOT_MEASURED.map((name) => <li key={name}>{name}</li>)}
            </ul>
          </section>
        </>
      )}
    </div>
  )
}
