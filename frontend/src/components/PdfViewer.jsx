import { useEffect, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, Minus, Plus, X } from 'lucide-react'
import { GlobalWorkerOptions, TextLayer, getDocument } from 'pdfjs-dist'
import workerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url'
import { getBytes } from '../services/api'
import { hasTextLayer, itemPieces, matchPassage, pageWindow } from '../lib/pdfMatch'
import './PdfViewer.css'

// A cited PDF at the cited page, the passage marked on the text layer (#19). This
// module (and pdf.js with it) is loaded only when a viewer opens: callers use
// React.lazy. The worker, the CMaps (CJK text in PDFs whose fonts are not embedded)
// and the image decoders (JBIG2 and JPEG 2000, common in scans) ship with the console
// build; nothing comes from a CDN.
GlobalWorkerOptions.workerSrc = workerUrl
const ASSETS = import.meta.env.BASE_URL + 'pdfjs/'
const ZOOMS = [0.5, 0.75, 1, 1.25, 1.5, 2, 3] // of the panel width
const FIT = 2

function note(match, hasText, pageNo) {
  if (!match) return null
  if (hasText === false) return { kind: 'none', text: 'This page has no text layer (a scanned page), so the passage cannot be marked on it.' }
  if (match.status === 'full') {
    const pages = [...new Set(match.ranges.map((r) => r.page))]
    const where = pages.length > 1 ? `p.${pages[0]}–${pages[pages.length - 1]}` : `p.${pages[0]}`
    return { kind: 'ok', text: `Passage marked on ${where}.` }
  }
  if (match.status === 'partial') {
    return { kind: 'part', text: `Part of the passage is marked: ${Math.round(match.share * 100)} % of it was found on the text layer.` }
  }
  return { kind: 'none', text: `The passage was not found on the text layer; showing p.${pageNo}, the cited page.` }
}

// Replace the text of the marked items with plain and marked pieces.
function mark(layer, ranges) {
  const byItem = new Map()
  for (const r of ranges) byItem.set(r.item, [...(byItem.get(r.item) || []), r])
  for (const [item, rs] of byItem) {
    const div = layer.textDivs[item]
    const str = layer.textContentItemsStr[item]
    if (!div || str == null) continue
    div.textContent = ''
    for (const p of itemPieces(str, rs)) {
      if (!p.mark) { div.append(document.createTextNode(p.text)); continue }
      const s = document.createElement('span')
      s.className = 'highlight'
      s.textContent = p.text
      div.append(s)
    }
  }
}

export default function PdfViewer({ target, onClose }) {
  const [doc, setDoc] = useState(null)
  const [err, setErr] = useState(null)
  const [match, setMatch] = useState(null)
  const [pageNo, setPageNo] = useState(null)
  const [zoom, setZoom] = useState(FIT)
  const [width, setWidth] = useState(0)
  const [hasText, setHasText] = useState(null)
  const bodyRef = useRef(null)
  const pageRef = useRef(null)
  const canvasRef = useRef(null)
  const layerRef = useRef(null)
  const closeRef = useRef(null)
  const texts = useRef(new Map()) // page number → pdf.js text content

  // Load the file, read the text of the pages around the cited one, find the passage.
  useEffect(() => {
    const ac = new AbortController()
    let alive = true
    let task = null
    texts.current = new Map()
    ;(async () => {
      try {
        const data = await getBytes(target.url, ac.signal)
        task = getDocument({ data, cMapUrl: ASSETS + 'cmaps/', cMapPacked: true, wasmUrl: ASSETS + 'wasm/', isEvalSupported: false })
        const pdf = await task.promise
        const pages = []
        for (const n of pageWindow(target.page, pdf.numPages)) {
          const tc = await (await pdf.getPage(n)).getTextContent()
          texts.current.set(n, tc)
          pages.push({ page: n, items: tc.items.map((it) => it.str ?? '') })
        }
        if (!alive) return
        const m = matchPassage(target.text, pages)
        setMatch(m)
        setPageNo(m.firstPage ?? (target.page && target.page <= pdf.numPages ? target.page : 1))
        setDoc(pdf)
      } catch (e) {
        if (!alive) return
        setErr(e.status === 404 ? 'This file is no longer in the folder.' : (e.message || 'The PDF could not be opened.'))
      }
    })()
    return () => { alive = false; ac.abort(); task?.destroy() }
  }, [target])

  useEffect(() => {
    const el = bodyRef.current
    if (!el) return
    const ro = new ResizeObserver(() => setWidth(el.clientWidth))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  // Draw the page and its text layer; mark the passage's pieces on this page.
  useEffect(() => {
    if (!doc || !pageNo || !width) return
    let cancelled = false
    let render = null
    let layer = null
    ;(async () => {
      const page = await doc.getPage(pageNo)
      if (cancelled) return
      const scale = Math.max(0.1, (width - 24) / page.getViewport({ scale: 1 }).width) * ZOOMS[zoom]
      const viewport = page.getViewport({ scale })
      const ratio = window.devicePixelRatio || 1
      const canvas = canvasRef.current
      const box = pageRef.current
      canvas.width = Math.floor(viewport.width * ratio)
      canvas.height = Math.floor(viewport.height * ratio)
      box.style.width = Math.floor(viewport.width) + 'px'
      box.style.height = Math.floor(viewport.height) + 'px'
      box.style.setProperty('--scale-factor', String(scale))
      box.style.setProperty('--total-scale-factor', String(scale))
      render = page.render({ canvasContext: canvas.getContext('2d'), canvas, viewport,
        transform: ratio !== 1 ? [ratio, 0, 0, ratio, 0, 0] : null })
      let tc = texts.current.get(pageNo)
      if (!tc) { tc = await page.getTextContent(); texts.current.set(pageNo, tc) }
      if (cancelled) return
      setHasText(hasTextLayer(tc.items.map((it) => it.str)))
      const holder = layerRef.current
      holder.replaceChildren()
      layer = new TextLayer({ textContentSource: tc, container: holder, viewport })
      await layer.render()
      if (cancelled) return
      mark(layer, (match?.ranges || []).filter((r) => r.page === pageNo))
      const first = holder.querySelector('.highlight')
      if (first) first.scrollIntoView({ block: 'center' })
      else bodyRef.current.scrollTop = 0
      await render.promise
    })().catch((e) => { if (!cancelled && e?.name !== 'RenderingCancelledException') setErr(e.message) })
    return () => { cancelled = true; render?.cancel(); layer?.cancel() }
  }, [doc, pageNo, zoom, width, match])

  const n = doc?.numPages || 0
  const go = (p) => { if (doc && p >= 1 && p <= n) setPageNo(p) }

  useEffect(() => {
    closeRef.current?.focus()
    const onKey = (e) => {
      if (e.key === 'Escape') { e.stopPropagation(); onClose() }
      else if (e.key === 'ArrowLeft' || e.key === 'PageUp') setPageNo((p) => (p > 1 ? p - 1 : p))
      else if (e.key === 'ArrowRight' || e.key === 'PageDown') setPageNo((p) => (p && p < (doc?.numPages || 0) ? p + 1 : p))
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [onClose, doc])

  const nt = note(match, hasText, pageNo)
  return (
    <div className="modal-scrim pdfv-scrim" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className="pdfv" role="dialog" aria-modal="true" aria-label={'PDF: ' + target.name}>
        <div className="pdfv-head">
          <div className="pdfv-title">
            <div className="dr-kicker">source</div>
            <h3 title={target.name}>{target.name}</h3>
          </div>
          <div className="pdfv-tools">
            <button className="act-btn" aria-label="Previous page" title="Previous page (←)" disabled={!doc || pageNo <= 1} onClick={() => go(pageNo - 1)}><ChevronLeft size={14} /></button>
            <span className="pdfv-num" aria-live="polite">{doc ? `${pageNo} / ${n}` : '–'}</span>
            <button className="act-btn" aria-label="Next page" title="Next page (→)" disabled={!doc || pageNo >= n} onClick={() => go(pageNo + 1)}><ChevronRight size={14} /></button>
            <span className="pdfv-sep" />
            <button className="act-btn" aria-label="Zoom out" title="Zoom out" disabled={zoom <= 0} onClick={() => setZoom((z) => Math.max(0, z - 1))}><Minus size={14} /></button>
            <button className="pdfv-zoom" title="Fit to width" onClick={() => setZoom(FIT)}>{Math.round(ZOOMS[zoom] * 100)}%</button>
            <button className="act-btn" aria-label="Zoom in" title="Zoom in" disabled={zoom >= ZOOMS.length - 1} onClick={() => setZoom((z) => Math.min(ZOOMS.length - 1, z + 1))}><Plus size={14} /></button>
            <span className="pdfv-sep" />
            <button ref={closeRef} className="act-btn" aria-label="Close" title="Close (Esc)" onClick={onClose}><X size={14} /></button>
          </div>
        </div>
        {err ? <div className="pdfv-note none" role="status">{err}</div>
          : !doc ? <div className="pdfv-note" role="status">Opening the PDF…</div>
            : nt && <div className={'pdfv-note ' + nt.kind} role="status">{nt.text}</div>}
        <div className="pdfv-body" ref={bodyRef}>
          <div className="pdfv-page" ref={pageRef} hidden={!doc || !!err}>
            <canvas ref={canvasRef} />
            <div className="textLayer" ref={layerRef} />
          </div>
        </div>
      </div>
    </div>
  )
}
