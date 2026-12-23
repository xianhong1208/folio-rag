// Editing a chunk in the side-by-side view (#86) and the re-index confirm that protects edits.
import { fmtTime } from './format'

// "Edited by owner-a · Dec 22, 14:30" (who is left out when the server has no name: auth off).
export function editedLabel(chunk) {
  if (!chunk || !chunk.edited_at) return ''
  return `Edited${chunk.edited_by ? ` by ${chunk.edited_by}` : ''} · ${fmtTime(chunk.edited_at)}`
}

// The PATCH body for a draft, or null when it cannot be saved (the text is blank).
export function editPayload(draft) {
  if (!draft || !String(draft.text || '').trim()) return null
  return { text: draft.text, context: String(draft.context || '').trim() }
}

// True when the draft differs from the stored chunk.
export function isDirty(draft, chunk) {
  if (!draft || !chunk) return false
  return draft.text !== (chunk.text || '') || String(draft.context || '').trim() !== (chunk.context || '')
}

// The chunk after a save: the server's text and context; its document passage stays the
// same (span), but the document no longer says what the chunk says, so it is shown as text.
export function applySaved(chunk, saved) {
  return { ...chunk, text: saved.text, context: saved.context, chars: saved.text.length,
    context_shortened: !!saved.context_shortened, edited_at: saved.edited_at, edited_by: saved.edited_by }
}

// How many edited chunks a re-index of these files would replace (all files: ids == null).
// `counts` is the /edited-chunks payload: { files: { id: n }, total }.
export function editedTotal(counts, ids) {
  const files = (counts && counts.files) || {}
  if (ids == null) return Object.values(files).reduce((a, n) => a + n, 0)
  return [...new Set(ids.map(String))].reduce((a, id) => a + (files[id] || 0), 0)
}

// The confirm dialog shown before a re-index that would drop edits, or null when there are none.
export function reindexEditsConfirm(n) {
  if (!n) return null
  return {
    title: `Re-index and lose ${n} edited chunk${n === 1 ? '' : 's'}?`,
    action: 'Re-index', danger: true,
    note: `${n} chunk${n === 1 ? ' was' : 's were'} edited by hand. Re-indexing rebuilds the chunks from the document, so ${n === 1 ? 'that edit is' : 'those edits are'} replaced by the document's text and the generated context.`,
  }
}

// Ask before a re-index that replaces `n` edited chunks. null: the person cancelled;
// true: they confirmed losing the edits (sent as edits_confirmed, so the files get no
// note); false: nothing to confirm.
export async function askToDropEdits(n, confirm) {
  const ask = reindexEditsConfirm(n)
  if (!ask) return false
  return (await confirm(ask)) ? true : null
}
