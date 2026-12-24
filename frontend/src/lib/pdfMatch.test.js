import { describe, expect, it } from 'vitest'
import { hasTextLayer, itemPieces, matchPassage, normalize, pageWindow, readingText } from './pdfMatch'

// Text of a range, read back from the pages it points into.
const marked = (pages, ranges) => ranges.map((r) => pages.find((p) => p.page === r.page).items[r.item].slice(r.start, r.end))

describe('normalize', () => {
  it('PDF-001 keeps letters and digits only, folded and lower case', () => {
    expect(normalize('A ﬁne\u00ADday, ２０２６!').chars.join('')).toBe('afineday2026')
  })
  it('PDF-002 maps each kept character back to its place in the string', () => {
    const { from } = normalize('a ﬁ')
    // "ﬁ" (one UTF-16 unit) becomes "f" and "i", both from offset 2.
    expect(from).toEqual([[0, 1], [2, 3], [2, 3]])
  })
})

describe('pageWindow', () => {
  it('PDF-003 searches the page before, the page and two after', () => {
    expect(pageWindow(5, 10)).toEqual([4, 5, 6, 7])
    expect(pageWindow(1, 2)).toEqual([1, 2])
  })
  it('PDF-004 searches every page when the page is unknown or out of range', () => {
    expect(pageWindow(null, 3)).toEqual([1, 2, 3])
    expect(pageWindow(9, 3)).toEqual([1, 2, 3])
    expect(pageWindow(2, 0)).toEqual([])
  })
})

describe('matchPassage', () => {
  it('PDF-010 marks an English passage split over lines with a hyphenated word', () => {
    const pages = [{ page: 3, items: ['Intro text here.', '', 'The harbour fee is paid at the ex-', '', 'ample office before noon.', 'Unrelated footer'] }]
    const m = matchPassage('The harbour fee is paid at the example office before noon.', pages)
    expect(m.status).toBe('full')
    expect(m.firstPage).toBe(3)
    expect(marked(pages, m.ranges)).toEqual(['The harbour fee is paid at the ex', 'ample office before noon'])
  })

  it('PDF-011 marks a Chinese passage despite spaces between characters and Markdown in the chunk', () => {
    const pages = [{ page: 1, items: ['第 66 條 （工資全額直接給付）', '雇 主 應 於 給 付 工 資 時 ，', '全 額 直 接 給 付 該 外 國 人 。'] }]
    const m = matchPassage('**第 66 條（工資全額直接給付）**\n雇主應於給付工資時，全額直接給付該外國人。', pages)
    expect(m.status).toBe('full')
    expect(m.share).toBe(1)
    expect(m.ranges.map((r) => r.item)).toEqual([0, 1, 2])
  })

  it('PDF-012 follows a passage over a page break and skips the running footer between', () => {
    const pages = [
      { page: 4, items: ['Payment is due within thirty days of the invoice date', 'Page 4 of 9 — Harborlight'] },
      { page: 5, items: ['and late payments carry a fee of two percent per month.'] },
    ]
    const m = matchPassage('Payment is due within thirty days of the invoice date and late payments carry a fee of two percent per month.', pages)
    expect(m.status).toBe('full')
    expect(m.firstPage).toBe(4)
    expect([...new Set(m.ranges.map((r) => r.page))]).toEqual([4, 5])
    expect(marked(pages, m.ranges).join(' ')).not.toContain('Harborlight')
  })

  it('PDF-013 marks the part that is on the page when the rest is not', () => {
    const pages = [{ page: 2, items: ['The ferry leaves the north pier every hour from six in the morning.'] }]
    const m = matchPassage('The ferry leaves the north pier every hour from six in the morning. Tickets are sold on board and cost twelve dollars for adults.', pages)
    expect(m.status).toBe('partial')
    expect(m.share).toBeGreaterThan(0.2)
    expect(m.share).toBeLessThan(0.9)
    expect(marked(pages, m.ranges)).toEqual(['The ferry leaves the north pier every hour from six in the morning'])
  })

  it('PDF-014 reports no match for a passage that is not on the pages', () => {
    const pages = [{ page: 1, items: ['Completely different words on this page about weather.'] }]
    expect(matchPassage('Quarterly budget for travel and lodging in Taipei.', pages)).toEqual({ status: 'none', share: expect.any(Number), ranges: [], firstPage: null })
  })

  it('PDF-015 reports no match on a page without a text layer', () => {
    expect(matchPassage('Some passage text', [{ page: 1, items: [] }]).status).toBe('none')
    expect(matchPassage('', [{ page: 1, items: ['text'] }]).status).toBe('none')
  })

  it('PDF-023 keeps the passage in page order when a sentence also appears earlier', () => {
    const pages = [{ page: 1, items: ['beta gamma delta epsilon', 'alpha one two three', 'Page 4', 'beta gamma delta epsilon'] }]
    const m = matchPassage('alpha one two three beta gamma delta epsilon', pages)
    expect(m.status).toBe('full')
    expect(m.ranges.map((r) => r.item)).toEqual([1, 3])
  })

  it('PDF-016 opens on the page where the passage starts, not the page before', () => {
    const pages = [
      { page: 6, items: ['Earlier page with other content entirely.'] },
      { page: 7, items: ['Room rates rise by ten percent during the festival week.'] },
    ]
    const m = matchPassage('Room rates rise by ten percent during the festival week.', pages)
    expect(m.firstPage).toBe(7)
  })
})

describe('table and marker chunks', () => {
  it('PDF-017 reads a triplet table row by row, as the page does', () => {
    expect(readingText('研發部, 2025 實際 = 48,200. 研發部, 2026 預算 = 56,500. 業務部, 2025 實際 = 21,700. 業務部, 2026 預算 = 23,900'))
      .toBe(' 2025 實際 2026 預算\n研發部 48,200 56,500\n業務部 21,700 23,900')
  })
  it('PDF-018 marks a table chunk on a page that lists the table row by row', () => {
    const pages = [{ page: 1, items: ['部門 2025 實際 2026 預算', '研發部 48,200 56,500', '業務部 21,700 23,900'] }]
    const m = matchPassage('研發部, 2025 實際 = 48,200. 研發部, 2026 預算 = 56,500. 業務部, 2025 實際 = 21,700. 業務部, 2026 預算 = 23,900', pages)
    expect(m.status).toBe('full')
    expect(m.ranges.map((r) => r.item)).toEqual([0, 1, 2])
  })
  it('PDF-019 ignores Folio\'s marker for an unreadable page', () => {
    const pages = [{ page: 1, items: ['Managers travel in business class on the high-speed rail.'] }]
    const m = matchPassage('Managers travel in business class on the high-speed rail.\n[Page 2: no text layer (a scanned or image-only page); set rag.parsing.vision to read it.]', pages)
    expect(m.status).toBe('full')
    expect(readingText('[Page 2: no text layer (a scanned page); set it.]').trim()).toBe('')
  })
})

describe('links', () => {
  it('PDF-022 drops a Markdown link target, which the page does not show twice', () => {
    expect(readingText('See [the report](https://example.org/r.pdf) now')).toBe('See [the report] now')
    const pages = [{ page: 10, items: ['5. Annual report,', 'https://example.org/bitstream/1/ys0394-11.pdf'] }]
    const m = matchPassage('5. [Annual report, https://example.org/bitstream/1/ys0394-11.pdf](https://example.org/bitstream/1/ys0394-11.pdf)', pages)
    expect(m.status).toBe('full')
  })
})

describe('itemPieces', () => {
  it('PDF-020 splits an item into plain and marked pieces', () => {
    expect(itemPieces('abcdef', [{ start: 1, end: 3 }, { start: 4, end: 5 }])).toEqual([
      { text: 'a', mark: false }, { text: 'bc', mark: true }, { text: 'd', mark: false },
      { text: 'e', mark: true }, { text: 'f', mark: false },
    ])
    expect(itemPieces('abc', [])).toEqual([{ text: 'abc', mark: false }])
  })
})

describe('hasTextLayer', () => {
  it('PDF-021 is false for a page with no or only blank items', () => {
    expect(hasTextLayer([])).toBe(false)
    expect(hasTextLayer(['', ' '])).toBe(false)
    expect(hasTextLayer(['', 'x'])).toBe(true)
  })
})
