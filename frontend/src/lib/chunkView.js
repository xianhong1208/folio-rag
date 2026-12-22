// Helpers of the side-by-side chunk view (components/ChunkViewer.jsx). The server sends
// the parsed document in blocks (character offsets into the stored text), each chunk's
// span in that text, and tables as their structure: cells
// [row, col, row span, col span, text, flags], flags 1 = column header, 2 = row header.

export const COLUMN_HEADER = 1
export const ROW_HEADER = 2

const overlaps = (span, a, b) => !!span && span[0] < b && a < span[1]

// Rows of a table drawn for the given grid rows (sorted), merged cells kept: a cell is
// drawn on the first shown row it covers, spanning the shown rows it covers; empty
// grid positions get an empty cell so the columns stay aligned.
export function tableGrid(cells, rows) {
  const shown = [...new Set(rows)].sort((a, b) => a - b)
  const at = new Map(shown.map((r, i) => [r, i]))
  const width = cells.reduce((w, c) => Math.max(w, c[1] + c[3]), 0)
  const taken = shown.map(() => new Array(width).fill(false))
  const out = shown.map((row) => ({ row, cells: [] }))
  for (const [r, c, rs, cs, text, flags] of [...cells].sort((x, y) => x[0] - y[0] || x[1] - y[1])) {
    const covered = []
    for (let k = r; k < r + rs; k++) if (at.has(k)) covered.push(at.get(k))
    if (!covered.length || taken[covered[0]][c]) continue
    out[covered[0]].cells.push({ col: c, text, rowSpan: covered.length, colSpan: cs, header: flags || 0 })
    for (const i of covered) for (let k = c; k < Math.min(width, c + cs); k++) taken[i][k] = true
  }
  out.forEach((line, i) => {
    for (let k = 0; k < width; k++) {
      if (!taken[i][k]) line.cells.push({ col: k, text: '', rowSpan: 1, colSpan: 1, header: 0 })
    }
    line.cells.sort((a, b) => a.col - b.col)
  })
  return out
}

// Chunks whose span overlaps [a, b) (a click is the one-character range [a, a + 1)).
export function chunksAt(chunks, a, b) {
  const end = b > a ? b : a + 1
  return chunks.filter((c) => overlaps(c.span, a, end))
}

// A block's text cut into plain and highlighted pieces for the selected span.
export function highlightPieces(block, span) {
  const { start, end, text } = block
  if (!span) return [{ text, mark: false }]
  // A span outside the block leaves an empty highlighted piece, dropped below.
  const a = Math.min(Math.max(start, span[0]), end) - start
  const b = Math.max(Math.min(end, span[1]), start) - start
  return [
    { text: text.slice(0, a), mark: false },
    { text: text.slice(a, b), mark: true },
    { text: text.slice(b), mark: false },
  ].filter((p) => p.text)
}

// Grid rows of a table whose text overlaps the span (the rows a chunk holds).
export function rowsInSpan(table, span) {
  if (!span || !table?.row_spans) return []
  const out = []
  table.row_spans.forEach((rs, i) => { if (rs && overlaps(span, rs[0], rs[1])) out.push(i) })
  return out
}

// Page-only mode (files indexed before the parsed document was kept): pages in order,
// each with the chunks that start on it; chunks without a page last.
export function pageGroups(chunks) {
  const by = new Map()
  chunks.forEach((c, i) => {
    const key = c.page ?? null
    if (!by.has(key)) by.set(key, [])
    by.get(key).push(i)
  })
  return [...by.entries()]
    .sort((x, y) => (x[0] == null) - (y[0] == null) || (x[0] ?? 0) - (y[0] ?? 0))
    .map(([page, idx]) => ({ page, chunks: idx }))
}

// "Table · part 2 of 3" for a table segment split over chunks, "Table" for a whole one.
export function partLabel(seg) {
  return seg.parts > 1 ? `Table · part ${seg.part} of ${seg.parts}` : 'Table'
}

// Is the span inside the loaded window of the document?
export function inWindow(win, span) {
  return !!win && !!span && span[0] >= win.start && span[0] < win.end
}
