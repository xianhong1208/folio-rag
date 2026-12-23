import { useEffect, useState, useRef } from 'react'
import { get, post, stream } from '../services/api'
import EmptyState from '../components/ui/EmptyState'
import ChunkText, { ContentBadge } from '../components/ui/ChunkText'
import { citationParts, pdfTarget } from '../lib/citations'
import { ALL_FOLDERS, plural, searchBody, searchFilter, skippedNote, snippetPlace, usesPlayground, rewriteLine } from '../lib/searchView'
import { activeFilterCount, chipsFor, clearFilters, emptyState, removeChip, toFilter } from '../lib/libraryFilters'
import FilterRail from '../components/FilterRail'
import AnswerFeedback from '../components/AnswerFeedback'
import { PdfChip, PdfModal } from '../components/PdfOpen'
import { SlidersHorizontal, X } from 'lucide-react'

// What the PDF viewer opens for a passage hit, or null (not a PDF) (#19).
const hitPdf = (h, folderId) => pdfTarget({
  fileName: h.metadata?.file_name, fileId: h.metadata?.mcp_file_id, folderId, page: h.metadata?.page, text: h.text,
})

// Answer text with [n] citations linked to result card #n (numbers match the cards).
// A citation of a PDF opens the PDF at the passage instead (`open(n)` says whether it did).
function AnswerText({ text, citations, count, open }) {
  const go = (e, n) => {
    e.preventDefault()
    if (open?.(n)) return
    document.getElementById('hit-' + n)?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }
  return citationParts(text, citations, count).map((p, i) => (p.t === 'cite'
    ? <a key={i} href={'#hit-' + p.n} className="cite-link" onClick={(e) => go(e, p.n)}>[{p.n}]</a>
    : <span key={i}>{p.v}</span>))
}

const COLORS = { vector: 'var(--cyber)', bm25: 'var(--signal)', hybrid: 'var(--matrix)', rerank: 'var(--cyber-deep)' }

function Meta({ md, folder, pdf, onPdf }) {
  return (
    <>
      {folder ? <span className="c-meta sp-folder-chip">{folder}</span> : null}
      <span className="chunk-head-crumb">{md.file_name || ''}</span>
      {md.headings?.length ? <span className="c-meta">{md.headings.join(' › ')}</span> : null}
      {pdf ? <PdfChip target={pdf} onOpen={onPdf} />
        : md.page != null ? <span className="c-meta">p.{md.page}</span> : null}
      <ContentBadge type={md.content_type} />
    </>
  )
}

function Bar({ score, max, rank, color }) {
  const pct = score != null ? Math.round(Math.abs(score) / max * 100) : 0
  return (
    <>
      <div className="tb-track"><div style={{ width: pct + '%', background: color }} /></div>
      <div className="tb-num">{score != null ? score.toFixed(3) : '—'}
        <span className={'rank-chip' + (rank == null ? ' miss' : '')}>{rank != null ? '#' + rank : '—'}</span>
      </div>
    </>
  )
}

function TraceResults({ trace, folderId, onPdf }) {
  const rs = trace.results || []
  const maxOf = (k) => Math.max(1e-9, ...rs.map((r) => Math.abs(r[k] || 0)))
  const vmax = maxOf('vector_score'), bmax = maxOf('bm25_score'), hmax = maxOf('hybrid_score'), rmax = maxOf('rerank_score')
  const fusionLabel = trace.fusion === 'rrf' ? 'RRF' : 'Hybrid'
  const rw = rewriteLine(trace.rewrite)
  return (
    <>
      <div style={{ fontSize: 12, color: 'var(--ink-subtle)', marginBottom: 10, fontFamily: 'JetBrains Mono' }}>
        {rs.length} result(s) from {trace.candidates} {fusionLabel} candidate(s){trace.reranked ? ' · reranked' : ' · rerank off'}.
      </div>
      {rw && (
        <div className={'trace-rewrite ' + rw.cls}>
          <div>{rw.text}</div>
          {rw.queries.map((q) => <div key={q} className="tr-q">→ <q>{q}</q></div>)}
        </div>
      )}
      {rs.map((r, i) => (
        <div className="chunk-row" key={i}>
          <div className="c-head">
            <span className="c-idx">#{i + 1}</span><Meta md={r.metadata || {}} pdf={hitPdf(r, folderId)} onPdf={onPdf} />
            <span className="c-meta" style={{ marginLeft: 'auto' }}>final {r.final_score != null ? r.final_score.toFixed(3) : '—'}</span>
          </div>
          <div className="trace-bars">
            <span className="tb-label">Vector</span><Bar score={r.vector_score} max={vmax} rank={r.vector_rank} color={COLORS.vector} />
            <span className="tb-label">BM25</span><Bar score={r.bm25_score} max={bmax} rank={r.bm25_rank} color={COLORS.bm25} />
            <span className="tb-label">{fusionLabel}</span><Bar score={r.hybrid_score} max={hmax} rank={r.hybrid_rank} color={COLORS.hybrid} />
            {r.reranked && <><span className="tb-label">Rerank</span><Bar score={r.rerank_score} max={rmax} rank={i + 1} color={COLORS.rerank} /></>}
          </div>
          <ChunkText text={r.text} contentType={(r.metadata || {}).content_type} className="c-text" />
        </div>
      ))}
    </>
  )
}

// Documents view: one card per document, ranked by its best passage.
function DocResults({ docs, showFolder, onPdf }) {
  return docs.map((d, i) => (
    <div className="chunk-row doc-row" key={d.file_id}>
      <div className="c-head">
        <span className="c-idx">#{i + 1}</span>
        {showFolder ? <span className="c-meta sp-folder-chip">{d.folder?.name}</span> : null}
        <span className="chunk-head-crumb">{d.name}</span>
        <span className="c-meta">{plural(d.hits, 'matching passage')}</span>
        <span className="c-meta" style={{ marginLeft: 'auto' }}>score {d.score != null ? d.score.toFixed(3) : '—'}</span>
      </div>
      {d.tags?.length ? <div className="tag-row">{d.tags.map((t) => <span className="tag-chip" key={t}>{t}</span>)}</div> : null}
      {(d.snippets || []).map((sn, j) => {
        const pdf = pdfTarget({ fileName: d.name, fileId: d.file_id, folderId: d.folder?.id, page: sn.page, text: sn.text })
        return (
        <div className="doc-snippet" key={sn.node_id || j}>
          {snippetPlace(sn) || pdf ? (
            <div className="c-meta">{pdf ? <><PdfChip target={pdf} onOpen={onPdf} /> {snippetPlace({ ...sn, page: null })}</> : snippetPlace(sn)}</div>
          ) : null}
          <ChunkText text={sn.text} contentType={sn.content_type} className="c-text" />
        </div>
        )
      })}
    </div>
  ))
}

export default function SearchPage() {
  const [folders, setFolders] = useState([])
  const [fid, setFid] = useState('')
  const [view, setView] = useState('passages') // passages | documents
  const [query, setQuery] = useState('')
  const [answer, setAnswer] = useState(false)
  const [trace, setTrace] = useState(false)
  const [running, setRunning] = useState(false)
  const [res, setRes] = useState(null) // {hits, trace, answer, err}
  const abortRef = useRef(null)
  // Document filters (tags, metadata, folders), the Library rail's compact form.
  const [flt, setFlt] = useState(emptyState)
  const [showFlt, setShowFlt] = useState(false)
  const [tags, setTags] = useState(null)
  const [keys, setKeys] = useState(null)
  const [pdf, setPdf] = useState(null) // the PDF viewer's target (#19)

  useEffect(() => {
    get('/api/admin/folders').then((r) => {
      const fs = r.data.folders.filter((f) => f.indexed_files > 0)
      setFolders(fs)
      if (fs.length) setFid(String(fs[0].id))
    }).catch(() => {})
    get('/api/tags').then((r) => setTags(r.data.tags)).catch(() => setTags([]))
    get('/api/metadata/keys').then((r) => setKeys(r.data.keys)).catch(() => setKeys([]))
    // Abort any in-flight stream when the page unmounts, so the SSE read loop
    // stops and the backend stops generating for a client that has navigated away.
    return () => abortRef.current?.abort()
  }, [])

  const playground = usesPlayground(fid, view)
  const filters = searchFilter(flt, fid, toFilter)
  const fltView = fid && fid !== ALL_FOLDERS ? { ...flt, folders: [] } : flt
  const nFlt = activeFilterCount(fltView)
  const folderName = (id) => folders.find((f) => f.id === id)?.name || `#${id}`
  // The folder a passage hit came from: its own across folders, else the one searched.
  const hitFolder = (h) => (res?.across ? h.folder?.id : res?.asked?.fid)
  const openCite = (n) => {
    const h = res?.hits?.[n - 1]
    const t = h && hitPdf(h, hitFolder(h))
    if (t) setPdf(t)
    return !!t
  }

  const run = async () => {
    if (!fid) { setRes({ err: 'No indexed folder — index some files first' }); return }
    if (query.trim().length < 2) return
    abortRef.current?.abort() // cancel a previous run still streaming
    const ac = new AbortController()
    abortRef.current = ac
    setRunning(true); setRes(null)

    // All folders, or documents: one search through /api/search (no answer, no trace).
    if (!playground) {
      try {
        const r = await post('/api/search', searchBody({ fid, view, query, filters }))
        if (!ac.signal.aborted) {
          const d = r.data
          setRes({ hits: d.results || [], docs: d.documents, total: d.total_results, skipped: d.skipped_folders, across: fid === ALL_FOLDERS })
        }
      } catch (e) { if (!ac.signal.aborted) setRes({ err: e.message }) }
      if (!ac.signal.aborted) setRunning(false)
      return
    }

    // Streaming path: only when generating an answer without the trace view
    // (the trace needs the full non-streaming trace object).
    // The question and folder the answer belongs to, for rating it (#20).
    const asked = { question: query.trim(), fid }
    if (answer && !trace) {
      setRes({ hits: [], answer: '', streaming: true, asked })
      try {
        await stream(`/api/admin/manage/folders/${fid}/query/stream`, { query, ...(filters ? { filters } : {}) }, (ev) => {
          if (ev.type === 'sources') setRes((r) => ({ ...r, hits: ev.results || [], total: ev.total }))
          else if (ev.type === 'meta') setRes((r) => ({ ...r, meta: ev }))
          else if (ev.type === 'token') setRes((r) => ({ ...r, answer: (r.answer || '') + ev.text }))
          else if (ev.type === 'done') setRes((r) => ({
            ...r, answer: ev.answer ?? r.answer, citations: ev.citations, answerId: ev.answer_id, streaming: false,
            meta: r.meta ? { ...r.meta, ...(ev.confidence ? { confidence: ev.confidence } : {}) } : r.meta,
          }))
          else if (ev.type === 'error') setRes((r) => ({ ...r, err: ev.error, streaming: false }))
        }, ac.signal)
      } catch (e) { if (!ac.signal.aborted) setRes({ err: e.message }) }
      if (!ac.signal.aborted) setRunning(false)
      return
    }

    try {
      const r = await post(`/api/admin/manage/folders/${fid}/query`, { query, answer, trace, ...(filters ? { filters } : {}) })
      if (!ac.signal.aborted) {
        const gate = r.data.rag_gate
        setRes({ hits: r.data.results || [], trace: r.data.trace, answer: r.data.answer, total: r.data.total_results, meta: gate, citations: gate?.citations, answerId: r.data.answer_id, asked })
      }
    } catch (e) { if (!ac.signal.aborted) setRes({ err: e.message }) }
    if (!ac.signal.aborted) setRunning(false)
  }

  return (
    <div id="view-search">
      <div className="sp-head">
        <h2>Search Playground</h2>
        <div className="desc">Live retrieval against a folder or all of them — which chunks or documents match, and how each signal ranks them.</div>
      </div>
      <div className="sp-bar">
        <span className="sp-prompt">&#10095;</span>
        <select className="sp-folder" value={fid} onChange={(e) => setFid(e.target.value)} aria-label="Folder">
          {folders.length ? [
            <option key={ALL_FOLDERS} value={ALL_FOLDERS}>All folders ({folders.length})</option>,
            ...folders.map((f) => <option key={f.id} value={f.id}>{f.name} ({f.indexed_files} files)</option>),
          ] : <option value="">No indexed folders</option>}
        </select>
        <input className="sp-query" placeholder="query the corpus…" value={query}
          onChange={(e) => setQuery(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && run()} />
        <button className="btn-cyber" onClick={run} disabled={running}>{running ? 'Running…' : 'Run'}</button>
      </div>
      <div className="sp-opts">
        <div className="sp-view" role="group" aria-label="Results as">
          {['passages', 'documents'].map((v) => (
            <button key={v} type="button" className={view === v ? 'on' : ''} aria-pressed={view === v}
              onClick={() => setView(v)}>{v === 'passages' ? 'Passages' : 'Documents'}</button>
          ))}
        </div>
        <label className="sp-check" title={playground ? undefined : 'One folder, passages only'}>
          <input type="checkbox" checked={answer && playground} disabled={!playground} onChange={(e) => setAnswer(e.target.checked)} /> generate answer (RAG)</label>
        <label className="sp-check" title={playground ? undefined : 'One folder, passages only'}>
          <input type="checkbox" checked={trace && playground} disabled={!playground} onChange={(e) => setTrace(e.target.checked)} /> retrieval trace</label>
        <button type="button" className={'sp-fbtn' + (showFlt ? ' on' : '')} aria-expanded={showFlt} onClick={() => setShowFlt((v) => !v)}>
          <SlidersHorizontal size={12} /> Filters{nFlt ? <span className="lib-badge">{nFlt}</span> : null}
        </button>
        <span className="sp-sig">vector · BM25 · rerank · auto-merge</span>
      </div>
      {nFlt > 0 && (
        <div className="lib-chips sp-chips" aria-label="Active filters">
          {chipsFor(fltView, folderName).map((c) => (
            <button key={c.key} type="button" className="lib-chip" title="Remove this filter" onClick={() => setFlt(removeChip(flt, c.key))}>
              <span>{c.label}</span><X size={11} />
            </button>
          ))}
          <button type="button" className="lib-clear" onClick={() => setFlt(clearFilters(flt))}>Clear all</button>
        </div>
      )}
      {showFlt && (
        <div className="sp-filters">
          <FilterRail value={flt} onChange={setFlt} tags={tags} keys={keys} folders={folders}
            compact showFolders={fid === ALL_FOLDERS} />
        </div>
      )}

      {(res?.answer || res?.streaming) && (
        <div className="answer-card">
          <div className="a-label">
            ANSWER
            {res.streaming && <span style={{ marginLeft: 8, color: 'var(--cyber)' }}>streaming…</span>}
            {res.meta && !res.streaming && (res.meta.kept != null) && (
              <span style={{ marginLeft: 8, color: res.meta.confidence === 'unverified' ? 'var(--signal)' : 'var(--ink-subtle)', fontWeight: 400 }}
                title={res.meta.confidence === 'unverified' ? 'Relevance grading failed — the answer used every retrieved chunk unchecked' : undefined}>
                {res.meta.kept} kept · {res.meta.dropped} dropped · {res.meta.confidence}
              </span>
            )}
          </div>
          <div className="a-text">
            {res.streaming ? res.answer : <AnswerText text={res.answer} citations={res.citations} count={res.hits?.length} open={openCite} />}
            {res.streaming && <span style={{ animation: 'blink 1s step-end infinite', color: 'var(--cyber)' }}>▋</span>}
          </div>
          {!res.streaming && res.answerId && res.asked && (
            <AnswerFeedback key={res.answerId} fid={res.asked.fid} answerId={res.answerId}
              shown={{ question: res.asked.question, answer: res.answer, citations: res.citations, hits: res.hits }} />
          )}
        </div>
      )}
      {res?.skipped?.length ? <div className="sp-skipped">{skippedNote(res.skipped)}</div> : null}
      <div id="sp-results">
        {res == null ? null
          : res.err ? <EmptyState t="Search failed" d={res.err} />
            : res.docs ? (res.docs.length === 0 ? <EmptyState t="No matches" d="Try rephrasing" />
              : <DocResults docs={res.docs} showFolder={res.across} onPdf={setPdf} />)
            : (res.hits?.length === 0 && !res.streaming) ? <EmptyState t="No matches" d="Try lowering similarity or rephrasing" />
              : res.trace ? <TraceResults trace={res.trace} folderId={res.asked?.fid} onPdf={setPdf} />
                : res.hits.map((h, i) => (
                  <div className="chunk-row" key={i} id={'hit-' + (i + 1)}>
                    <div className="c-head">
                      <span className="c-idx">#{i + 1}</span><Meta md={h.metadata || {}} folder={res.across ? h.folder?.name : null}
                        pdf={hitPdf(h, hitFolder(h))} onPdf={setPdf} />
                      <span className="c-meta" style={{ marginLeft: 'auto' }}>score {h.score != null ? h.score.toFixed(3) : '—'}</span>
                    </div>
                    <ChunkText text={h.text} contentType={(h.metadata || {}).content_type} className="c-text" />
                  </div>
                ))}
      </div>
      <PdfModal target={pdf} onClose={() => setPdf(null)} />
    </div>
  )
}
