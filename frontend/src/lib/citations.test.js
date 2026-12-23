import { describe, it, expect } from 'vitest'
import { citationParts, pdfTarget } from './citations'

describe('citationParts', () => {
  it('links only valid citations', () => {
    expect(citationParts('A [2] B [9].', [2])).toEqual([
      { t: 'text', v: 'A ' }, { t: 'cite', n: 2 }, { t: 'text', v: ' B [9].' },
    ])
  })
  it('falls back to the result count while streaming', () => {
    expect(citationParts('[1][3]', undefined, 2)).toEqual([{ t: 'cite', n: 1 }, { t: 'text', v: '[3]' }])
  })
  it('handles empty text', () => {
    expect(citationParts('', [1])).toEqual([])
    expect(citationParts(null)).toEqual([])
  })
})

describe('pdfTarget', () => {
  const hit = { fileName: 'Report.PDF', fileId: 'f-1', folderId: 4, page: 3, text: 'passage' }
  it('PDF-030 points a PDF citation at the console download route with its page and text', () => {
    expect(pdfTarget(hit)).toEqual({
      url: '/api/admin/manage/folders/4/files/f-1/download', name: 'Report.PDF', page: 3, text: 'passage',
    })
  })
  it('PDF-031 is null for other files and for a missing file or folder', () => {
    expect(pdfTarget({ ...hit, fileName: 'notes.docx' })).toBeNull()
    expect(pdfTarget({ ...hit, fileId: null })).toBeNull()
    expect(pdfTarget({ ...hit, folderId: undefined })).toBeNull()
    expect(pdfTarget({ ...hit, folderId: '' })).toBeNull()
  })
  it('PDF-032 keeps an unknown page as null', () => {
    expect(pdfTarget({ ...hit, page: undefined }).page).toBeNull()
  })
})
