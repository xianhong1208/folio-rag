import { describe, expect, it } from 'vitest'
import { applySaved, editPayload, editedLabel, editedTotal, isDirty, reindexEditsConfirm, askToDropEdits } from './chunkEdit'

describe('editPayload', () => {
  it('refuses a blank text', () => {
    expect(editPayload({ text: '  \n', context: 'x' })).toBeNull()
    expect(editPayload({ text: '', context: '' })).toBeNull()
    expect(editPayload(null)).toBeNull()
  })
  it('keeps the text as typed and trims the context', () => {
    expect(editPayload({ text: ' a\n', context: '  ctx  ' })).toEqual({ text: ' a\n', context: 'ctx' })
    expect(editPayload({ text: 'a' })).toEqual({ text: 'a', context: '' })
  })
})

describe('isDirty', () => {
  const chunk = { text: 'a', context: 'c' }
  it('is false for an unchanged draft', () => {
    expect(isDirty({ text: 'a', context: 'c ' }, chunk)).toBe(false)
    expect(isDirty({ text: 'a', context: '' }, { text: 'a', context: null })).toBe(false)
  })
  it('is true when text or context changed', () => {
    expect(isDirty({ text: 'b', context: 'c' }, chunk)).toBe(true)
    expect(isDirty({ text: 'a', context: '' }, chunk)).toBe(true)
  })
})

describe('applySaved', () => {
  it('takes the saved text and marks the chunk edited, keeping its passage', () => {
    const c = applySaved({ text: 'old', context: 'o', span: [3, 9], index: 4 },
      { text: 'new text', context: null, edited_at: '2026-12-22T06:30:00+00:00', edited_by: 'owner-a' })
    expect(c).toMatchObject({ text: 'new text', context: null, chars: 8, span: [3, 9], index: 4, edited_by: 'owner-a',
      context_shortened: false })
    expect(applySaved({ text: 'a' }, { text: 'b', context: 'c', context_shortened: true }).context_shortened).toBe(true)
  })
})

describe('editedLabel', () => {
  it('names who and when', () => {
    expect(editedLabel({ edited_at: '2026-12-22T06:30:00+00:00', edited_by: 'owner-a' })).toMatch(/^Edited by owner-a · Dec 22/)
    expect(editedLabel({ edited_at: '2026-12-22T06:30:00+00:00' })).toMatch(/^Edited · Dec 22/)
    expect(editedLabel({ text: 'x' })).toBe('')
  })
})

describe('editedTotal', () => {
  const counts = { files: { a: 2, b: 1 }, total: 3 }
  it('sums the given files once each', () => {
    expect(editedTotal(counts, ['a'])).toBe(2)
    expect(editedTotal(counts, ['a', 'b', 'a'])).toBe(3)
    expect(editedTotal(counts, ['c'])).toBe(0)
  })
  it('sums the whole folder without ids', () => {
    expect(editedTotal(counts, null)).toBe(3)
    expect(editedTotal(null, null)).toBe(0)
  })
})

describe('reindexEditsConfirm', () => {
  it('asks only when edits would be lost', () => {
    expect(reindexEditsConfirm(0)).toBeNull()
    const one = reindexEditsConfirm(1)
    expect(one.title).toBe('Re-index and lose 1 edited chunk?')
    expect(one.danger).toBe(true)
    expect(reindexEditsConfirm(3).title).toBe('Re-index and lose 3 edited chunks?')
  })
})

describe('askToDropEdits', () => {
  it('confirms only when edits exist and the person agrees', async () => {
    let asked = 0
    const yes = async () => { asked += 1; return true }
    expect(await askToDropEdits(0, yes)).toBe(false)
    expect(asked).toBe(0)
    expect(await askToDropEdits(2, yes)).toBe(true)
    expect(asked).toBe(1)
    expect(await askToDropEdits(2, async () => false)).toBeNull()
  })
})
