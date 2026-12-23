import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Pencil, RotateCcw, X } from 'lucide-react'
import { api, get } from '../services/api'
import ChunkText, { ContentBadge } from './ui/ChunkText'
import EmptyState from './ui/EmptyState'
import { COLUMN_HEADER, ROW_HEADER, chunksAt, highlightPieces, inWindow, pageGroups, partLabel, rowsInSpan, tableGrid } from '../lib/chunkView'
import { applySaved, editPayload, editedLabel, isDirty } from '../lib/chunkEdit'

// A file's chunks next to the document they came from (#84). Left: the parsed document
// as Folio read it, tables drawn from their stored structure. Right: the chunks.
// Selecting a chunk scrolls the left side to its passage and highlights it; selecting
// or clicking text on the left lists the chunk(s) that hold it. Files indexed before
// Folio kept the parsed document come back in page-only mode.
// A chunk's text and context can be edited in place (#86): saving re-embeds that chunk.

function StructTable({ table, rows, marked, className }) {
  const header = table.header_rows || 0
  const grid = tableGrid(table.cells, rows)
  const head = grid.filter((r) => r.row < header)
  const body = grid.filter((r) => r.row >= header)
  const cell = (c, key, forceTh) => {
    const Tag = forceTh || c.header & (COLUMN_HEADER | ROW_HEADER) ? 'th' : 'td'
    return <Tag key={key} rowSpan={c.rowSpan > 1 ? c.rowSpan : undefined} colSpan={c.colSpan > 1 ? c.colSpan : undefined}>{c.text}</Tag>
  }
  const span = (r) => table.row_spans?.[r.row]
  return (
    <div className={'chunk-table-wrap ' + (className || '')}>
      <table className="chunk-table">
        {head.length > 0 && <thead>{head.map((r) => <tr key={r.row}>{r.cells.map((c, i) => cell(c, i, true))}</tr>)}</thead>}
        <tbody>{body.map((r) => (
          <tr key={r.row} className={marked?.has(r.row) ? 'cv-sel' : undefined}
            data-start={span(r)?.[0]} data-end={span(r)?.[1]}>
            {r.cells.map((c, i) => cell(c, i, false))}
          </tr>
        ))}</tbody>
      </table>
    </div>
  )
}

function Segments({ segments }) {
  return segments.map((s, i) => {
    if (s.kind === 'table') {
      return (
        <div key={i}>
          <div className="cv-part">{partLabel(s)}</div>
          <StructTable table={{ cells: s.cells, header_rows: s.header_rows }}
            rows={[...Array(s.header_rows).keys(), ...s.rows]} />
        </div>
      )
    }
    if (s.kind === 'heading') return <div key={i} className="cv-seg-h">{s.text}</div>
    return <div key={i} className="c-text">{s.text}</div>
  })
}

function DocBlock({ block, table, span }) {
  if (block.kind === 'table' && table) {
    const all = [...Array(table.rows).keys()]
    const marked = new Set(rowsInSpan(table, span))
    const body = table.body
    const caption = body && body[0] > block.start ? block.text.slice(0, body[0] - block.start).trim() : ''
    const after = body && body[1] < block.end ? block.text.slice(body[1] - block.start).trim() : ''
    return (
      <div className="cv-block cv-table" data-start={block.start} data-end={block.end}>
        {caption && <div className="cv-caption">{caption}</div>}
        <StructTable table={table} rows={all} marked={marked} />
        {after && <div className="cv-caption">{after}</div>}
      </div>
    )
  }
  const pieces = highlightPieces(block, span)
  const cls = block.kind === 'heading' ? `cv-block cv-h cv-h${Math.min(block.level || 1, 4)}` : 'cv-block cv-p'
  return (
    <div className={cls} data-start={block.start} data-end={block.end}>
      {pieces.map((p, i) => (p.mark ? <mark key={i} className="cv-sel">{p.text}</mark> : <span key={i}>{p.text}</span>))}
    </div>
  )
}

// Character offset of a DOM point inside the document pane, or null.
function offsetOf(node, off) {
  const el = (node.nodeType === 1 ? node : node.parentElement)?.closest('[data-start]')
  if (!el || el.dataset.start === undefined || el.dataset.start === '') return null
  const start = Number(el.dataset.start)
  if (el.tagName === 'TR' || el.classList.contains('cv-table')) return start
  const r = document.createRange()
  r.setStart(el, 0)
  try { r.setEnd(node, off) } catch { return start }
  return start + r.toString().length
}

function pointEnd(node) {
  const el = (node.nodeType === 1 ? node : node.parentElement)?.closest('tr[data-start]')
  return el ? Number(el.dataset.end) : null
}

// In-place editor for one chunk: its context sentence and its text.
function ChunkEditor({ draft, chunk, onChange, onCancel, onSave }) {
  const payload = editPayload(draft)
  const dirty = isDirty(draft, chunk)
  // Keys stay in the editor (Enter must not re-pick the row); Escape cancels the edit.
  const onKey = (e) => {
    e.stopPropagation()
    if (e.key === 'Escape' && !draft.saving) onCancel()
  }
  return (
    <div className="cv-edit" onClick={(e) => e.stopPropagation()} onKeyDown={onKey}>
      <label htmlFor="cv-edit-context">Context</label>
      <div className="cv-sub">Read by search together with the text; not part of the document. Leave empty for none.</div>
      <textarea id="cv-edit-context" rows={3} value={draft.context} disabled={draft.saving}
        onChange={(e) => onChange({ context: e.target.value })} />
      <label htmlFor="cv-edit-text">Text</label>
      <textarea id="cv-edit-text" rows={9} value={draft.text} disabled={draft.saving} autoFocus
        onChange={(e) => onChange({ text: e.target.value })} />
      {draft.err ? <div className="cv-edit-msg bad" role="alert">{draft.err}</div>
        : !payload ? <div className="cv-edit-msg bad">The text cannot be empty.</div>
          : <div className="cv-edit-msg">Saving re-embeds this chunk; search uses the new text at once. Re-indexing the file replaces it with the document's text again.</div>}
      <div className="cv-edit-foot">
        <button className="btn-ghost sm" onClick={onCancel} disabled={draft.saving}>Cancel</button>
        <button className="btn-cyber sm" onClick={onSave} disabled={!payload || !dirty || draft.saving}>{draft.saving ? 'Saving…' : 'Save'}</button>
      </div>
    </div>
  )
}

export default function ChunkViewer({ folderId, fileId, fileName, onClose, onReindex }) {
  const [data, setData] = useState(null) // the /view payload
  const [err, setErr] = useState(null)
  const [sel, setSel] = useState(null) // selected chunk index
  const [found, setFound] = useState(null) // { indexes } chunks holding the text picked on the left
  const [tab, setTab] = useState('chunks') // narrow screens: which side is shown (pick a chunk first)
  const [loadingWin, setLoadingWin] = useState(false)
  const [editing, setEditing] = useState(null) // { i, text, context, saving, err } while a chunk is edited
  const editingRef = useRef(null)
  editingRef.current = editing
  const docRef = useRef(null)
  const listRef = useRef(null)
  const scrollDoc = useRef(false)

  const load = useCallback(async (start) => {
    const r = await get(`/api/admin/folders/${folderId}/files/${encodeURIComponent(fileId)}/view?start=${start || 0}`)
    return r.data
  }, [folderId, fileId])

  useEffect(() => {
    let alive = true
    setData(null); setErr(null); setSel(null); setFound(null); setEditing(null)
    load(0).then((d) => { if (alive) setData(d) }).catch((e) => { if (alive) setErr(e.message) })
    return () => { alive = false }
  }, [load])

  useEffect(() => {
    // Escape leaves the editor first (unless it is saving), then closes the view.
    const onKey = (e) => {
      if (e.key !== 'Escape') return
      if (editingRef.current) { if (!editingRef.current.saving) setEditing(null); return }
      onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const chunks = data?.chunks || []
  const chosen = sel != null ? chunks[sel] : null
  const span = chosen?.span || null
  const win = data?.window
  const narrow = () => window.matchMedia('(max-width: 900px)').matches

  const moveWindow = async (start) => {
    setLoadingWin(true)
    try { const d = await load(start); setData((cur) => ({ ...cur, window: d.window })) }
    catch (e) { setErr(e.message) }
    setLoadingWin(false)
  }

  const pick = async (i, { stay = false } = {}) => {
    setSel(i)
    setFound(null)
    const c = chunks[i]
    if (narrow()) {
      if (stay) return
      setTab('doc')
    }
    scrollDoc.current = true
    if (c?.span && win && !inWindow(win, c.span)) await moveWindow(c.span[0])
  }

  const startEdit = (i) => {
    const c = chunks[i]
    setEditing({ i, text: c.text || '', context: c.context || '', saving: false, err: null })
    pick(i, { stay: true })
  }
  const saveEdit = async () => {
    const d = editing
    const body = editPayload(d)
    if (!body) return
    setEditing({ ...d, saving: true, err: null })
    try {
      const r = await api('PATCH', `/api/admin/manage/folders/${folderId}/files/${encodeURIComponent(fileId)}/chunks/${encodeURIComponent(chunks[d.i].node_id)}`, body)
      setData((cur) => ({ ...cur, chunks: cur.chunks.map((c, j) => (j === d.i ? applySaved(c, r.data) : c)) }))
      setEditing(null)
    } catch (e) {
      setEditing({ ...d, saving: false, err: e.message })
    }
  }

  // After a chunk is picked, bring its passage (or page) into view on the left.
  useLayoutEffect(() => {
    if (!scrollDoc.current || !docRef.current) return
    scrollDoc.current = false
    const target = docRef.current.querySelector('.cv-sel')
    target?.scrollIntoView({ block: 'center', behavior: 'smooth' })
  })

  useEffect(() => {
    if (sel == null || !listRef.current) return
    listRef.current.querySelector(`[data-chunk="${sel}"]`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [sel])

  // Text picked on the left: which chunks hold it?
  const onDocPick = () => {
    const s = window.getSelection()
    if (!s || !s.anchorNode || !docRef.current?.contains(s.anchorNode)) return
    let a = offsetOf(s.anchorNode, s.anchorOffset)
    let b = offsetOf(s.focusNode, s.focusOffset)
    if (a == null || b == null) return
    if (b < a) [a, b] = [b, a]
    const rowEnd = pointEnd(s.focusNode) ?? pointEnd(s.anchorNode)
    if (rowEnd != null && rowEnd > b) b = rowEnd
    const hits = chunksAt(chunks, a, b).map((c) => chunks.indexOf(c))
    setFound({ indexes: hits })
    if (hits.length) setSel(hits[0])
  }

  const tables = win?.tables || {}
  const pages = useMemo(() => (data?.mode === 'pages' ? pageGroups(chunks) : []), [data, chunks])
  const placed = chunks.filter((c) => c.span).length
  const hasPages = chunks.some((c) => c.page != null)

  let lastPage = null
  return (
    <div className="modal-scrim cv-scrim" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className="cv" role="dialog" aria-label={'Chunks of ' + fileName}>
        <div className="cv-head">
          <div className="cv-title">
            <div className="dr-kicker">chunks</div>
            <h3 title={fileName}>{fileName}</h3>
          </div>
          {data && <div className="cv-count">{data.total} chunk{data.total === 1 ? '' : 's'}
            {data.mode === 'passages' && placed < data.total ? ` · ${data.total - placed} by page only` : ''}</div>}
          <button className="act-btn" aria-label="Close" title="Close (Esc)" onClick={onClose}><X size={14} /></button>
        </div>
        <div className="cv-tabs" role="tablist">
          <button role="tab" aria-selected={tab === 'doc'} className={tab === 'doc' ? 'on' : ''} onClick={() => setTab('doc')}>Document</button>
          <button role="tab" aria-selected={tab === 'chunks'} className={tab === 'chunks' ? 'on' : ''} onClick={() => setTab('chunks')}>Chunks</button>
        </div>
        {err ? <div className="cv-empty"><EmptyState t="Failed to load" d={err} /></div>
          : !data ? <div className="cv-empty">loading…</div>
            : chunks.length === 0 ? <div className="cv-empty"><EmptyState t="No chunks" d="This file has no indexed chunks" /></div>
              : (
                <div className={'cv-panes show-' + tab}>
                  <section className="cv-doc" aria-label="Document" ref={docRef} onMouseUp={onDocPick}>
                    {chosen && !found && (
                      <div className="cv-found cv-current">
                        Chunk <button className="cv-chip" onClick={() => setTab('chunks')}>#{sel + 1}</button>
                        {(chosen.segments || []).filter((g) => g.kind === 'table' && g.parts > 1).map((g, i) => <span key={i} className="cv-sub">{partLabel(g)}</span>)}
                        {data.mode === 'passages' && !chosen.span && <span className="cv-sub">no exact passage: page {chosen.page ?? '—'}</span>}
                      </div>
                    )}
                    {found && (
                      <div className="cv-found">
                        {found.indexes.length === 0 ? 'No chunk holds this passage.'
                          : <>In chunk {found.indexes.map((i) => (
                            <button key={i} className="cv-chip" onClick={() => { setSel(i); if (narrow()) setTab('chunks') }}>#{i + 1}</button>))}</>}
                      </div>
                    )}
                    {data.mode === 'pages' ? (
                      <div className="cv-pages">
                        <div className="cv-note">
                          {hasPages
                            ? 'This file was indexed before Folio kept the parsed document, so its chunks map to pages only. '
                            : 'This file was indexed before Folio kept the parsed document, and its format has no pages, so its chunks cannot be placed in the document. '}
                          Re-index the file to see the exact passage of each chunk.
                          {onReindex && <div><button className="btn-ghost sm" onClick={onReindex}><RotateCcw size={12} /> Re-index this file</button></div>}
                        </div>
                        {hasPages && pages.map((g) => {
                          const on = chosen && g.chunks.includes(sel)
                          return (
                            <button key={g.page ?? 'none'} className={'cv-page' + (on ? ' cv-sel' : '')} onClick={() => pick(g.chunks[0])}>
                              <span>{g.page != null ? `Page ${g.page}` : 'No page'}</span>
                              <span className="cv-sub">{g.chunks.length} chunk{g.chunks.length === 1 ? '' : 's'}</span>
                            </button>
                          )
                        })}
                      </div>
                    ) : (
                      <>
                        {win.prev != null && <button className="btn-ghost sm cv-more" disabled={loadingWin} onClick={() => moveWindow(win.prev)}>Earlier part of the document</button>}
                        {win.blocks.map((b) => {
                          const marker = b.page != null && b.page !== lastPage ? b.page : null
                          if (b.page != null) lastPage = b.page
                          return (
                            <div key={b.start}>
                              {marker != null && <div className="cv-pagebreak">Page {marker}</div>}
                              <DocBlock block={b} table={b.table != null ? tables[String(b.table)] : null} span={span} />
                            </div>
                          )
                        })}
                        {win.next != null && <button className="btn-ghost sm cv-more" disabled={loadingWin} onClick={() => moveWindow(win.next)}>Later part of the document</button>}
                        {(win.prev != null || win.next != null) &&
                          <div className="cv-sub cv-range">Showing characters {win.start.toLocaleString()}–{win.end.toLocaleString()} of {data.text_length.toLocaleString()}</div>}
                      </>
                    )}
                  </section>
                  <section className="cv-list" aria-label="Chunks" ref={listRef}>
                    {chunks.map((c, i) => (
                      <div key={i} data-chunk={i} className={'chunk-row cv-chunk' + (i === sel ? ' on' : '') + (editing?.i === i ? ' editing' : '')}
                        role="button" tabIndex={0} aria-pressed={i === sel}
                        onClick={() => { if (editing?.i !== i) pick(i) }} onKeyDown={(e) => { if (e.key === 'Enter' && editing?.i !== i) pick(i) }}>
                        <div className="c-head">
                          <span className="c-idx">#{i + 1}</span>
                          {c.page != null && <span className="c-meta">p. {c.page}</span>}
                          {c.headings?.length ? <span className="c-meta cv-crumb">{c.headings.join(' › ')}</span> : null}
                          <ContentBadge type={c.content_type} />
                          {data.mode === 'passages' && !c.span && <span className="c-meta cv-nospan" title="Its passage could not be placed exactly; it is shown by page">page only</span>}
                          {c.edited_at && <span className="cv-edited" title={editedLabel(c) + ' — differs from the document until the file is re-indexed'}>edited</span>}
                          {editing?.i !== i && c.node_id && (
                            <button className="act-btn cv-edit-btn" title="Edit this chunk" aria-label={`Edit chunk ${i + 1}`} disabled={!!editing}
                              onClick={(e) => { e.stopPropagation(); startEdit(i) }} onKeyDown={(e) => e.stopPropagation()}><Pencil size={13} /></button>
                          )}
                        </div>
                        {editing?.i === i ? (
                          <ChunkEditor draft={editing} chunk={c} onChange={(p) => setEditing((d) => ({ ...d, ...p, err: null }))}
                            onCancel={() => setEditing(null)} onSave={saveEdit} />
                        ) : (
                          <>
                            {c.edited_at && i === sel && <div className="cv-sub cv-edited-note">{editedLabel(c)}. The document passage on the left is what it was made from.</div>}
                            {c.context && <div className="c-context" title={c.edited_at ? 'Context for retrieval — not part of the document' : 'Generated by the LLM at index time to help retrieval — not part of the document'}>{c.edited_at ? 'Context' : 'AI context'} · {c.context}</div>}
                            {c.context_shortened && <div className="cv-sub cv-edited-note">The context was shortened to fit the embedding model's input.</div>}
                            {c.segments && !c.edited_at ? <Segments segments={c.segments} /> : <ChunkText text={c.text} contentType={c.content_type} className="c-text" />}
                          </>
                        )}
                      </div>
                    ))}
                  </section>
                </div>
              )}
      </div>
    </div>
  )
}
