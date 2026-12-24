// Split an answer into text and citation parts so [n] can link to result card #n.
// `valid` (from the server's `citations`) limits which numbers become links; when
// it is absent, any number that matches a result card (1..maxN) does.
export function citationParts(text, valid, maxN) {
  const out = []
  if (!text) return out
  const ok = (n) => (Array.isArray(valid) ? valid.includes(n) : n >= 1 && n <= (maxN || 0))
  const re = /\[(\d+)\]/g
  let last = 0
  let m
  while ((m = re.exec(text)) !== null) {
    const n = Number(m[1])
    if (!ok(n)) continue
    if (m.index > last) out.push({ t: 'text', v: text.slice(last, m.index) })
    out.push({ t: 'cite', n })
    last = m.index + m[0].length
  }
  if (last < text.length) out.push({ t: 'text', v: text.slice(last) })
  return out
}

// What the PDF viewer opens for a cited passage (#19), or null when the source is not
// a PDF or the file or folder is not known (the citation then behaves as before).
// The file comes from the console's download route, scoped to the signed-in person
// like every other file route.
export function pdfTarget({ fileName, fileId, folderId, page, text }) {
  if (!/\.pdf$/i.test(fileName || '') || !fileId || folderId == null || folderId === '') return null
  return {
    url: `/api/admin/manage/folders/${encodeURIComponent(folderId)}/files/${encodeURIComponent(fileId)}/download`,
    name: fileName,
    page: Number.isInteger(page) ? page : null,
    text: text || '',
  }
}
