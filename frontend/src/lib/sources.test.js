import { describe, expect, it } from 'vitest'
import { addSourceBody, lastRunLine, parsePatterns, runProblems, sourcePill } from './sources'

describe('sources', () => {
  it('sends a directory source with the patterns it was given', () => {
    expect(addSourceBody({ path: ' /srv/docs ', include: '*.md, *.pdf', exclude: '' }))
      .toEqual({ kind: 'directory', path: '/srv/docs', include: ['*.md', '*.pdf'] })
    expect(parsePatterns(' , ')).toBeNull()
  })

  it('says what the last run did', () => {
    expect(lastRunLine({ last_status: null })).toBe('Never synced')
    expect(lastRunLine({ last_status: 'partial', last_result: { counts: { added: 2, updated: 1, unchanged: 5, removed: 0, conflicts: 1, failed: 0 } } }))
      .toBe('2 added · 1 updated · 5 unchanged · 0 removed · 1 conflict')
    expect(lastRunLine({ last_status: 'needs_confirmation', last_result: { pending_removal: 6, tracked_files: 10 } }))
      .toBe('Stopped: would remove 6 of 10 files')
    expect(lastRunLine({ last_status: 'failed', last_result: { error: 'path is not a directory' } }))
      .toBe('Failed: path is not a directory')
  })

  it('lists conflicts, item errors and an incomplete listing', () => {
    const src = { last_result: { conflicts: [{ key: 'a.md', error: 'name taken' }], errors: [{ key: 'big.pdf', error: 'too large' }], complete: false, problems: ['x: cannot read'] } }
    expect(runProblems(src)).toEqual(['a.md: name taken', 'big.pdf: too large',
      'The listing was incomplete, so nothing was removed: x: cannot read'])
    expect(sourcePill('needs_confirmation')).toBe('warn')
    expect(sourcePill(undefined)).toBe('mute')
  })
})
