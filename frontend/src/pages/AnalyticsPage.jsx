import { useEffect, useState, useCallback, useRef } from 'react'
import { BarChart3, Search, ThumbsDown, ThumbsUp } from 'lucide-react'
import { get } from '../services/api'
import { fmtNum } from '../lib/format'
import EmptyState from '../components/ui/EmptyState'
import { gapRows, gapDesc } from '../lib/gaps'
import { ratingsByQuery, reasonLabel, reasonRows, reasonSummary } from '../lib/feedback'

// "▲ 3  ▼ 1" for a query's rated answers; a dash when it has none.
function Votes({ v, always }) {
  if (!v || (!always && !v.up && !v.down)) return <span className="fb-dash">—</span>
  return (
    <span className="fb-votes">
      <span className="fb-up" title="Helpful"><ThumbsUp size={11} /> {fmtNum(v.up)}</span>
      <span className="fb-down" title="Not helpful"><ThumbsDown size={11} /> {fmtNum(v.down)}</span>
    </span>
  )
}

export default function AnalyticsPage() {
  const [folders, setFolders] = useState([])
  const [fid, setFid] = useState('')
  const [days, setDays] = useState('30')
  const [d, setD] = useState(null)
  const [err, setErr] = useState(null)
  const reqRef = useRef(0) // guards against out-of-order responses when filters change fast

  useEffect(() => {
    get('/api/admin/folders').then((r) => setFolders(r.data.folders)).catch(() => {})
  }, [])

  const load = useCallback(async () => {
    setErr(null)
    const my = ++reqRef.current
    try {
      const qs = `?days=${days}${fid ? `&folder_id=${fid}` : ''}`
      const r = await get('/api/admin/analytics' + qs)
      if (my === reqRef.current) setD(r.data)
    } catch (e) { if (my === reqRef.current) setErr(e.message) }
  }, [days, fid])
  useEffect(() => { load() }, [load])

  const fb = d?.feedback
  const rated = ratingsByQuery(fb)
  const by = d?.by_day || []
  const max = Math.max(1, ...by.map((x) => x.count))

  return (
    <div id="view-analytics">
      <div className="card">
        <div className="card-head">
          <div className="icon"><BarChart3 size={16} /></div>
          <div><h2>Query Analytics</h2><div className="desc">What users actually search — volume, latency and gaps in your knowledge base</div></div>
          <div className="grow" />
          <select value={fid} onChange={(e) => setFid(e.target.value)} style={{ padding: '7px 10px', borderRadius: 9, background: 'var(--input-bg)', border: '1px solid var(--hairline)', color: 'var(--ink)', fontSize: 12 }}>
            <option value="">All folders</option>
            {folders.map((f) => <option key={f.id} value={f.id}>{f.name}</option>)}
          </select>
          <select value={days} onChange={(e) => setDays(e.target.value)} style={{ padding: '7px 10px', borderRadius: 9, background: 'var(--input-bg)', border: '1px solid var(--hairline)', color: 'var(--ink)', fontSize: 12 }}>
            <option value="7">Last 7 days</option><option value="30">Last 30 days</option><option value="90">Last 90 days</option>
          </select>
        </div>

        <div className="kpi-grid" id="an-kpis">
          {err ? <div style={{ gridColumn: '1/-1' }}><EmptyState t="Failed to load" d={err} /></div>
            : d == null ? <div className="sec">loading…</div>
              : [
                { label: 'Total Queries', value: fmtNum(d.total), foot: `over ${d.days} days` },
                { label: 'Avg Latency', value: d.avg_latency_ms != null ? d.avg_latency_ms + ' ms' : '—', foot: 'retrieval time' },
                { label: 'Zero-Result Rate', value: (d.zero_rate * 100).toFixed(1) + '%', foot: `${fmtNum(d.zero_result)} empty searches` },
                { label: 'Knowledge Gaps', value: fmtNum(d.gap_count || 0), foot: 'questions without a good match' },
              ].map((k) => (
                <div className="kpi" key={k.label}>
                  <div className="k-label">{k.label}</div><div className="k-value">{k.value}</div><div className="k-foot">{k.foot}</div>
                </div>
              ))}
        </div>

        <div style={{ padding: '4px 0 18px' }}>
          <div className="sec" style={{ marginBottom: 10 }}>Query volume by day</div>
          {by.length ? (
            <>
              <div className="spark">
                {by.map((x, i) => <div key={i} className={'bar' + (x.count === max ? ' hot' : '')} style={{ height: Math.max(Math.round(x.count / max * 100), 4) + '%' }} title={`${x.date}: ${x.count}`} />)}
              </div>
              <div className="spark-labels"><span>{by[0].date.slice(5)}</span><span>{by[by.length - 1].date.slice(5)}</span></div>
            </>
          ) : <div style={{ color: 'var(--ink-subtle)', fontSize: 12, padding: '8px 0', fontFamily: 'JetBrains Mono' }}>No queries in this window</div>}
        </div>
      </div>

      <div className="an-tables">
        <div className="card">
          <div className="card-head"><div className="icon good"><BarChart3 size={16} /></div>
            <div><h2>Top Queries</h2><div className="desc">Most frequent searches · avg results returned</div></div></div>
          <div className="tablewrap">
            {d?.top_queries?.length ? (
              <table><thead><tr><th>Query</th><th>Count</th><th>Avg Hits</th><th>Answers</th></tr></thead>
                <tbody>{d.top_queries.map((q, i) => <tr key={i}><td className="cell-main">{q.query}</td><td className="num">{fmtNum(q.count)}</td><td className="num">{q.avg_hits}</td><td className="num"><Votes v={rated.get(q.query)} /></td></tr>)}</tbody></table>
            ) : <EmptyState t="No queries yet" d="Run some searches to see analytics" />}
          </div>
        </div>
        <div className="card">
          <div className="card-head"><div className="icon warn"><Search size={16} /></div>
            <div><h2>Knowledge Gaps</h2><div className="desc">{gapDesc(d)}</div></div></div>
          <div className="tablewrap">
            {gapRows(d).length ? (
              <table><thead><tr><th>Question</th><th>Asked</th><th>Best score</th></tr></thead>
                <tbody>{gapRows(d).map((q, i) => <tr key={i}><td className="cell-main">{q.query}</td><td className="num">{fmtNum(q.count)}</td><td className="num">{q.score}</td></tr>)}</tbody></table>
            ) : <EmptyState t="No knowledge gaps" d="Every recent search found a relevant match — nice" />}
          </div>
        </div>
      </div>

      <div className="card an-fb">
        <div className="card-head"><div className="icon"><ThumbsUp size={16} /></div>
          <div><h2>Answer Ratings</h2><div className="desc">Thumbs up / down given to answers on the Search page, and why answers fell short</div></div>
          <div className="grow" />
          {fb ? <span className="afb-total"><Votes v={fb} always /></span> : null}
        </div>
        {!fb || (fb.up + fb.down) === 0 ? <EmptyState t="No rated answers yet" d="Rate answers on the Search page to see them here" /> : (
          <div className="an-fb-grid">
            <div>
              <div className="sec">Thumbs-down reasons</div>
              {reasonRows(fb).length ? reasonRows(fb).map((r) => (
                <div className="fb-bar" key={r.code}>
                  <span className="fb-bar-label">{r.label}</span>
                  <span className="fb-bar-track"><span style={{ width: r.pct + '%' }} /></span>
                  <span className="fb-bar-n">{fmtNum(r.n)}</span>
                </div>
              )) : <div className="fb-none">No thumbs-down in this window</div>}
              <div className="sec" style={{ marginTop: 18 }}>Rated questions</div>
              <div className="tablewrap">
                <table><thead><tr><th>Question</th><th>Ratings</th><th>Reasons</th></tr></thead>
                  <tbody>{fb.queries.map((q, i) => <tr key={i}><td className="cell-main">{q.query}</td><td className="num"><Votes v={q} /></td><td className="fb-why">{reasonSummary(q.reasons) || '—'}</td></tr>)}</tbody></table>
              </div>
            </div>
            <div>
              <div className="sec">Latest thumbs-down</div>
              {fb.recent_down.length ? (
                <ul className="fb-list">{fb.recent_down.map((x, i) => (
                  <li key={i}>
                    <div className="fb-list-q">{x.query}</div>
                    <div className="fb-list-meta"><span className="fb-tag">{reasonLabel(x.reason || 'none')}</span>
                      <span>{x.at ? new Date(x.at).toLocaleString() : ''}</span></div>
                    {x.comment ? <div className="fb-list-c">“{x.comment}”</div> : null}
                  </li>
                ))}</ul>
              ) : <div className="fb-none">No thumbs-down in this window</div>}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
