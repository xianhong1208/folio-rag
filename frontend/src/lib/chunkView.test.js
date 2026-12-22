import { describe, expect, it } from 'vitest'
import { chunksAt, highlightPieces, inWindow, pageGroups, partLabel, rowsInSpan, tableGrid } from './chunkView'

// A 4x3 table: header row; (1,1) spans two columns; (2,0) spans two rows.
const CELLS = [
  [0, 0, 1, 1, 'Region', 1], [0, 1, 1, 1, 'Q1', 1], [0, 2, 1, 1, 'Q2', 1],
  [1, 0, 1, 1, 'East', 0], [1, 1, 1, 2, 'shared', 0],
  [2, 0, 2, 1, 'North+South', 0], [2, 1, 1, 1, '7', 0], [2, 2, 1, 1, '8', 0],
  [3, 1, 1, 1, '5', 0], [3, 2, 1, 1, '6', 0],
]
const texts = (grid) => grid.map((r) => r.cells.map((c) => c.text))

describe('tableGrid', () => {
  it('draws merged cells once with their spans', () => {
    const g = tableGrid(CELLS, [0, 1, 2, 3])
    expect(texts(g)).toEqual([['Region', 'Q1', 'Q2'], ['East', 'shared'], ['North+South', '7', '8'], ['5', '6']])
    expect(g[1].cells[1].colSpan).toBe(2)
    expect(g[2].cells[0].rowSpan).toBe(2)
    expect(g[0].cells[0].header).toBe(1)
  })

  it('a part shows the header and its own rows, a row-spanning cell clipped to them', () => {
    const g = tableGrid(CELLS, [0, 3])
    expect(g.map((r) => r.row)).toEqual([0, 3])
    expect(texts(g)).toEqual([['Region', 'Q1', 'Q2'], ['North+South', '5', '6']])
    expect(g[1].cells[0].rowSpan).toBe(1)
  })

  it('fills holes so columns stay aligned', () => {
    const g = tableGrid([[0, 0, 1, 1, 'a', 0], [0, 2, 1, 1, 'c', 0]], [0])
    expect(texts(g)).toEqual([['a', '', 'c']])
  })
})

describe('spans', () => {
  const chunks = [{ span: [0, 10] }, { span: [10, 20] }, { span: null }, { span: [15, 30] }]

  it('finds the chunks holding a click or a selection', () => {
    expect(chunksAt(chunks, 12, 12)).toEqual([chunks[1]])
    expect(chunksAt(chunks, 10, 10)).toEqual([chunks[1]]) // a click on a chunk's first character
    expect(chunksAt(chunks, 9, 16)).toEqual([chunks[0], chunks[1], chunks[3]])
    expect(chunksAt(chunks, 40, 41)).toEqual([])
  })

  it('cuts a block into plain and highlighted text', () => {
    const block = { start: 100, end: 110, text: 'abcdefghij' }
    expect(highlightPieces(block, [103, 106])).toEqual([
      { text: 'abc', mark: false }, { text: 'def', mark: true }, { text: 'ghij', mark: false }])
    expect(highlightPieces(block, [0, 200])).toEqual([{ text: 'abcdefghij', mark: true }])
    expect(highlightPieces(block, [0, 50])).toEqual([{ text: 'abcdefghij', mark: false }])
    expect(highlightPieces(block, [200, 300])).toEqual([{ text: 'abcdefghij', mark: false }])
    expect(highlightPieces(block, null)).toEqual([{ text: 'abcdefghij', mark: false }])
  })

  it('names the table rows a chunk holds', () => {
    const table = { row_spans: [null, [10, 20], [22, 30], [32, 40]] }
    expect(rowsInSpan(table, [21, 40])).toEqual([2, 3])
    expect(rowsInSpan(table, null)).toEqual([])
  })

  it('knows whether a span is in the loaded window', () => {
    expect(inWindow({ start: 0, end: 50 }, [10, 80])).toBe(true)
    expect(inWindow({ start: 0, end: 50 }, [60, 80])).toBe(false)
    expect(inWindow(null, [1, 2])).toBe(false)
  })
})

describe('page-only mode', () => {
  it('groups chunks by page, unknown pages last', () => {
    const g = pageGroups([{ page: 2 }, { page: 1 }, { page: null }, { page: 2 }])
    expect(g).toEqual([{ page: 1, chunks: [1] }, { page: 2, chunks: [0, 3] }, { page: null, chunks: [2] }])
  })
})

describe('partLabel', () => {
  it('marks parts of a split table', () => {
    expect(partLabel({ part: 2, parts: 3 })).toBe('Table · part 2 of 3')
    expect(partLabel({ part: 1, parts: 1 })).toBe('Table')
  })
})
