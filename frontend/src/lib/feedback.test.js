import { describe, expect, it } from 'vitest'
import { feedbackPath, ratingBody, ratingsByQuery, reasonLabel, reasonRows, reasonSummary } from './feedback'

const shown = {
  question: 'Who runs the backups?',
  answer: 'Lin does [2].',
  citations: [2, 5],
  hits: [
    { metadata: { node_id: 'n-1', file_name: 'a.pdf' } },
    { metadata: { node_id: 'n-2', file_name: 'ops.pdf' } },
  ],
}

describe('feedback', () => {
  it('sends the question, answer and the chunk behind each citation shown', () => {
    expect(ratingBody(shown, 1)).toEqual({
      question: 'Who runs the backups?', answer: 'Lin does [2].', rating: 1,
      citations: [{ n: 2, node_id: 'n-2', file_name: 'ops.pdf' }],
    })
  })

  it('adds a reason and comment to a thumbs down only', () => {
    expect(ratingBody(shown, -1, 'wrong_citation', '  page 3 is wrong ')).toMatchObject(
      { rating: -1, reason: 'wrong_citation', comment: 'page 3 is wrong' })
    const closed = ratingBody(shown, -1, null, '   ')
    expect(closed.reason).toBeUndefined()
    expect(closed.comment).toBeUndefined()
    const up = ratingBody(shown, 1, 'other', 'x')
    expect(up.reason).toBeUndefined()
    expect(up.comment).toBeUndefined()
  })

  it('builds the route path', () => {
    expect(feedbackPath('7', 'abc')).toBe('/api/admin/manage/folders/7/answers/abc/feedback')
  })

  it('labels and orders reasons', () => {
    expect(reasonLabel('missing_info')).toBe('Missing information')
    expect(reasonLabel('none')).toBe('No reason given')
    expect(reasonSummary({ none: 1, wrong_answer: 2 })).toBe('2 wrong answer · 1 no reason given')
    expect(reasonRows({ reasons: { other: 1, missing_info: 4 } })).toEqual([
      { code: 'missing_info', label: 'Missing information', n: 4, pct: 100 },
      { code: 'other', label: 'Other', n: 1, pct: 25 },
    ])
    expect(reasonRows(null)).toEqual([])
  })

  it('maps ratings to queries', () => {
    const m = ratingsByQuery({ queries: [{ query: 'q', up: 1, down: 2, reasons: {} }] })
    expect(m.get('q')).toEqual({ up: 1, down: 2 })
    expect(ratingsByQuery(undefined).size).toBe(0)
  })
})
