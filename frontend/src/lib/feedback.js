// Thumbs up / down on a Search-page answer (#20): the request body, the reason
// labels, and the ratings shown on the Analytics page.

export const REASONS = [
  ['wrong_answer', 'Wrong answer'],
  ['missing_info', 'Missing information'],
  ['wrong_citation', 'Wrong citation'],
  ['other', 'Other'],
]
const LABELS = Object.fromEntries([...REASONS, ['none', 'No reason given']])

export function reasonLabel(code) {
  return LABELS[code] || code
}

export function feedbackPath(fid, answerId) {
  return `/api/admin/manage/folders/${fid}/answers/${answerId}/feedback`
}

// What the person saw: the question asked, the answer, and the chunk behind each
// [n] the answer cites (result card n). A reason and comment only go with a thumbs down.
export function ratingBody({ question, answer, citations, hits }, rating, reason = null, comment = '') {
  const cited = (citations || [])
    .map((n) => ({ n, md: hits?.[n - 1]?.metadata }))
    .filter((c) => c.md?.node_id)
    .map((c) => ({ n: c.n, node_id: String(c.md.node_id), ...(c.md.file_name ? { file_name: c.md.file_name } : {}) }))
  const body = { question, answer, citations: cited, rating }
  if (rating === -1) {
    if (reason) body.reason = reason
    if (comment.trim()) body.comment = comment.trim()
  }
  return body
}

// "2 wrong answer · 1 no reason given" for a question's thumbs-down reasons.
export function reasonSummary(reasons) {
  return Object.entries(reasons || {})
    .sort((a, b) => b[1] - a[1])
    .map(([k, n]) => `${n} ${reasonLabel(k).toLowerCase()}`)
    .join(' · ')
}

// Thumbs-down reasons as rows for a bar list, largest first.
export function reasonRows(feedback) {
  const r = feedback?.reasons || {}
  const max = Math.max(1, ...Object.values(r))
  return Object.entries(r)
    .sort((a, b) => b[1] - a[1])
    .map(([code, n]) => ({ code, label: reasonLabel(code), n, pct: Math.round(n / max * 100) }))
}

// Up / down counts for each top query that has rated answers.
export function ratingsByQuery(feedback) {
  const out = new Map()
  for (const q of feedback?.queries || []) out.set(q.query, { up: q.up, down: q.down })
  return out
}
