import { describe, expect, it } from 'vitest'
import { ALL_FOLDERS, plural, searchBody, searchFilter, skippedNote, snippetPlace, usesPlayground, rewriteLine } from './searchView'
import { emptyState, toFilter } from './libraryFilters'

describe('searchView', () => {
  it('uses the folder playground only for one folder and passages', () => {
    expect(usesPlayground('3', 'passages')).toBe(true)
    expect(usesPlayground('3', 'documents')).toBe(false)
    expect(usesPlayground(ALL_FOLDERS, 'passages')).toBe(false)
  })

  it('builds the /api/search body', () => {
    expect(searchBody({ fid: ALL_FOLDERS, view: 'documents', query: 'tea' }))
      .toEqual({ query: 'tea', group_by: 'document' })
    expect(searchBody({ fid: '7', view: 'documents', query: 'tea' }))
      .toEqual({ query: 'tea', group_by: 'document', folders: [7] })
    expect(searchBody({ fid: ALL_FOLDERS, view: 'passages', query: 'tea' }))
      .toEqual({ query: 'tea', group_by: 'passage' })
    expect(searchBody({ fid: ALL_FOLDERS, view: 'documents', query: 'tea', filters: { tags_any: ['x'] } }))
      .toEqual({ query: 'tea', group_by: 'document', filters: { tags_any: ['x'] } })
    expect(searchBody({ fid: ALL_FOLDERS, view: 'documents', query: 'tea', filters: null }))
      .toEqual({ query: 'tea', group_by: 'document' })
  })

  it('builds the filter from the rail; one chosen folder drops the folder list', () => {
    const st = { ...emptyState(), tags: ['a'], folders: [4], meta: [{ key: 'year', op: 'eq', value: '2024' }] }
    expect(searchFilter(st, ALL_FOLDERS, toFilter)).toEqual({ tags_any: ['a'], folders: [4], metadata: { year: 2024 } })
    expect(searchFilter(st, '7', toFilter)).toEqual({ tags_any: ['a'], metadata: { year: 2024 } })
    expect(searchFilter(emptyState(), ALL_FOLDERS, toFilter)).toBeNull()
  })

  it('explains skipped folders', () => {
    expect(skippedNote([])).toBe('')
    expect(skippedNote(undefined)).toBe('')
    expect(skippedNote([{ name: 'a', reason: 'nothing_indexed' }]))
      .toBe('1 folder not searched: a (nothing indexed)')
    expect(skippedNote([{ name: 'a', reason: 'embedding_model' }, { name: 'b', reason: 'new_reason' }]))
      .toBe('2 folders not searched: a (other embedding model, re-index), b (new_reason)')
  })

  it('formats counts and snippet places', () => {
    expect(plural(1, 'passage')).toBe('1 passage')
    expect(plural(3, 'passage')).toBe('3 passages')
    expect(snippetPlace({ page: 3, headings: ['Intro', 'Scope'] })).toBe('p.3 · Intro › Scope')
    expect(snippetPlace({ page: null, headings: [] })).toBe('')
    expect(snippetPlace(null)).toBe('')
  })
  it('describes the query-rewriting branch of the trace', () => {
    expect(rewriteLine(null)).toBeNull()
    const base = { technique: 'translate', threshold: 0.95, first_top_score: 0.939 }
    expect(rewriteLine({ ...base, first_top_score: 0.999, fired: false }).text).toBe('Query rewriting not needed: best score 1.00 ≥ 0.95.')
    const ok = rewriteLine({ ...base, fired: true, kept: 'merged', top_score: 0.998, queries: ['How soon must a lost laptop be reported?'] })
    expect(ok.text).toBe('Weak first search (best 0.94 < 0.95): translate — both result lists merged, best 1.00.')
    expect(ok.queries).toEqual(['How soon must a lost laptop be reported?'])
    const bad = rewriteLine({ ...base, fired: true, error: 'APIConnectionError: Connection error.' })
    expect(bad.cls).toBe('bad')
    expect(bad.text).toMatch(/failed \(APIConnectionError: Connection error.\); these are the first search's results/)
  })
})
