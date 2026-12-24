// Finding a cited passage on a PDF's text layer (#19).
//
// A chunk's text and the text pdf.js reads from the page differ in ways that do not
// change the words: whitespace and line breaks, end-of-line hyphens, ligatures (ﬁ),
// full-width forms, spaces between CJK characters, Markdown marks the parser added
// (**bold**, # headings, table cells). Both sides are therefore reduced to letters and
// digits (NFKC, lower case) before comparing; every kept character remembers where it
// came from, so a match maps back to text-layer items and offsets.
//
// Matching: every place where an 8-character piece of the passage occurs on the pages
// is extended as far as both sides agree; of these runs, the chain that keeps the order
// of both the passage and the pages and covers the most characters is marked (so one
// stray early match cannot push the rest out of reach). The share of the passage's
// characters inside matches decides the result: 'full' (>= 90 %), 'partial'
// (>= 20 %) or 'none' (the viewer then opens at the page without a mark).

import { splitChunkSegments } from '../components/ui/ChunkText'

export const SEED = 8
export const FULL_SHARE = 0.9
export const PARTIAL_SHARE = 0.2
const MAX_RUNS = 2000
const KEEP = /[\p{L}\p{N}]/u

// Letters and digits of `str`, NFKC-folded and lower case, with the [start, end)
// UTF-16 offsets in `str` each one came from.
export function normalize(str) {
  const chars = []
  const from = []
  let at = 0
  for (const ch of String(str || '')) {
    for (const c of ch.normalize('NFKC').toLowerCase()) {
      if (KEEP.test(c)) { chars.push(c); from.push([at, at + ch.length]) }
    }
    at += ch.length
  }
  return { chars, from }
}

// The chunk text in the order a PDF's text layer reads it. A table chunk is written as
// "<row>, <column> = <value>" triplets; on the page the table reads row by row, so a
// table becomes its column labels, then each row's label and values. Folio's marker for
// a page it could not read ("[Page 2: no text layer …]") is not on any page, nor is the
// target of a Markdown link ("[text](url)" shows only its text): both are dropped.
export function readingText(text) {
  const src = String(text || '').replace(/\[Page \d+: [^\]\n]*\]/g, ' ').replace(/\]\([^)\s]*\)/g, ']')
  return splitChunkSegments(src).map((s) => (s.type === 'table'
    ? [s.table.header.join(' '), ...s.table.body.map((r) => r.join(' '))].join('\n')
    : s.text)).join('\n')
}

// The pages to search for a chunk that pdf.js numbers `page` (1-based): the page
// before it (a merged section may start there), the page itself and the two after
// it (a chunk may run over a page break). No page known: every page.
export function pageWindow(page, numPages) {
  if (!numPages) return []
  const p = Number.isInteger(page) && page >= 1 && page <= numPages ? page : null
  const lo = p ? Math.max(1, p - 1) : 1
  const hi = p ? Math.min(numPages, p + 2) : numPages
  const out = []
  for (let i = lo; i <= hi; i++) out.push(i)
  return out
}

// Find `passage` on `pages` ([{ page, items: [str, ...] }], the strings of pdf.js
// text-content items in order). Returns { status, share, ranges, firstPage }, where
// ranges are [{ page, item, start, end }] (UTF-16 offsets inside that item's string)
// and firstPage is the first page with a range (null when nothing matched).
export function matchPassage(passage, pages) {
  const a = normalize(readingText(passage)).chars
  const b = []
  const where = []
  for (const pg of pages || []) {
    (pg.items || []).forEach((str, item) => {
      const { chars, from } = normalize(str)
      chars.forEach((c, k) => { b.push(c); where.push({ page: pg.page, item, start: from[k][0], end: from[k][1] }) })
    })
  }
  const none = { status: 'none', share: 0, ranges: [], firstPage: null }
  if (a.length === 0 || b.length === 0) return none

  const k = Math.min(SEED, a.length)
  const seeds = new Map()
  for (let j = 0; j + k <= b.length; j++) {
    const g = b.slice(j, j + k).join('')
    const list = seeds.get(g)
    if (list) list.push(j)
    else seeds.set(g, [j])
  }

  // Every maximal common run that starts with a seed: [passage start, page start, length].
  let cands = []
  for (let i = 0; i + k <= a.length; i++) {
    for (const j of seeds.get(a.slice(i, i + k).join('')) || []) {
      if (i > 0 && j > 0 && a[i - 1] === b[j - 1]) continue // inside a longer run
      let len = k
      while (i + len < a.length && j + len < b.length && a[i + len] === b[j + len]) len++
      cands.push({ i, j, len })
    }
  }
  // Repeated text (table values) can make many; the longest are kept.
  if (cands.length > MAX_RUNS) cands = cands.sort((x, y) => y.len - x.len).slice(0, MAX_RUNS)
  cands.sort((x, y) => x.i - y.i || x.j - y.j)

  // The chain of runs in order on both sides (no overlap) that covers the most characters.
  const best = cands.map((c) => c.len)
  const prev = cands.map(() => -1)
  for (let x = 0; x < cands.length; x++) {
    for (let y = 0; y < x; y++) {
      const cy = cands[y]
      if (cy.i + cy.len <= cands[x].i && cy.j + cy.len <= cands[x].j && best[y] + cands[x].len > best[x]) {
        best[x] = best[y] + cands[x].len
        prev[x] = y
      }
    }
  }
  const runs = []
  let at = best.reduce((m, v, x) => (m < 0 || v > best[m] ? x : m), -1)
  while (at >= 0) { runs.unshift(cands[at]); at = prev[at] }

  const matched = runs.reduce((s, r) => s + r.len, 0)
  const share = matched / a.length
  if (share < PARTIAL_SHARE) return { ...none, share }

  // Matched characters → one range per text item and run (inside a run, only spaces
  // and punctuation lie between two characters, so they are marked too).
  const ranges = []
  for (const r of runs) {
    let open = null
    for (let j = r.j; j < r.j + r.len; j++) {
      const w = where[j]
      if (open && open.page === w.page && open.item === w.item) {
        open.end = w.end
      } else {
        open = { page: w.page, item: w.item, start: w.start, end: w.end }
        ranges.push(open)
      }
    }
  }
  return { status: share >= FULL_SHARE ? 'full' : 'partial', share, ranges, firstPage: ranges[0].page }
}

// The ranges of one item split its string into plain and marked pieces, for drawing
// the mark on the text layer: [{ text, mark }].
export function itemPieces(str, ranges) {
  const out = []
  let at = 0
  for (const r of [...ranges].sort((x, y) => x.start - y.start)) {
    const s = Math.max(r.start, at)
    if (s >= r.end) continue
    if (s > at) out.push({ text: str.slice(at, s), mark: false })
    out.push({ text: str.slice(s, r.end), mark: true })
    at = r.end
  }
  if (at < str.length) out.push({ text: str.slice(at), mark: false })
  return out
}

// Whether a page's text content has any text (a scanned page has none).
export const hasTextLayer = (items) => (items || []).some((s) => String(s).trim() !== '')
