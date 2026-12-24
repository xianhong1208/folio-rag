// Folder sources (#21): helpers for the Sources panel on a folder's page.

// "*.md, drafts/*" → ['*.md', 'drafts/*'] (empty → null: the field is left out)
export function parsePatterns(text) {
  const list = String(text || '').split(',').map((s) => s.trim()).filter(Boolean)
  return list.length ? list : null
}

// The add-source request body from the form's values.
export function addSourceBody(vals) {
  const body = { kind: 'directory', path: String(vals.path || '').trim() }
  const include = parsePatterns(vals.include)
  const exclude = parsePatterns(vals.exclude)
  if (include) body.include = include
  if (exclude) body.exclude = exclude
  return body
}

// What the last run did, in one line ("never run" before the first).
export function lastRunLine(src) {
  if (!src.last_status) return 'Never synced'
  const r = src.last_result || {}
  if (src.last_status === 'failed') return 'Failed: ' + (r.error || 'unknown error')
  if (src.last_status === 'needs_confirmation') {
    return `Stopped: would remove ${r.pending_removal} of ${r.tracked_files} files`
  }
  const c = r.counts || {}
  const parts = [`${c.added || 0} added`, `${c.updated || 0} updated`, `${c.unchanged || 0} unchanged`,
    `${c.removed || 0} removed`]
  if (c.conflicts) parts.push(`${c.conflicts} conflict${c.conflicts === 1 ? '' : 's'}`)
  if (c.failed) parts.push(`${c.failed} failed`)
  return parts.join(' · ')
}

// The problems worth showing under a source: conflicts, item errors, an incomplete listing.
export function runProblems(src) {
  const r = src.last_result || {}
  const out = []
  for (const c of r.conflicts || []) out.push(`${c.key}: ${c.error}`)
  for (const e of r.errors || []) out.push(`${e.key}: ${e.error}`)
  if (r.complete === false) out.push('The listing was incomplete, so nothing was removed: ' + (r.problems || []).join('; '))
  if (r.index_failed) out.push(`${r.index_failed} file(s) failed to index — see the file list`)
  return out
}

const STATUS_PILL = { succeeded: 'ok', partial: 'warn', failed: 'bad', needs_confirmation: 'warn' }
export function sourcePill(status) {
  return STATUS_PILL[status] || 'mute'
}
