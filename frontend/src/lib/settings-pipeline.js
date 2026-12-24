// The Settings pipeline strip and the small effect diagrams (#93). Everything here is computed
// from the values the page shows — saved values with pending (unapplied) edits on top — so the
// strip and the diagrams show the effect of an edit before it is applied.
//
// `get(path)` returns the value in effect on the page for a settings path.

const blank = (v) => v === null || v === undefined || String(v).trim() === ''

// DOM ids the strip scrolls to: a whole section, or one field.
export const sectionAnchor = (sec) => 'sec-' + sec.replaceAll('.', '-')
export const fieldAnchor = (path) => 'fld-' + path.replaceAll('.', '-')

// A switch that is on while the model it needs is not set. Mirrors the server: the vision model
// counts only with a model and an endpoint (src/config/roles.py vision_model), speech-to-text needs
// an endpoint, the reranker a model name.
export function visionReady(get) {
  return !blank(get('rag.parsing.vision.model')) && !blank(get('rag.parsing.vision.base_url'))
}

// How PDFs are read with these values: 'vision', 'text', or 'need' (pdf: vision without a model).
export function pdfPath(get) {
  const mode = get('rag.parsing.pdf') || 'auto'
  if (mode === 'text') return 'text'
  if (visionReady(get)) return 'vision'
  return mode === 'vision' ? 'need' : 'text'
}

// Audio uploads: 'on' (transcribed), 'off' (refused), or 'need' (switched on, no endpoint).
export function audioPath(get) {
  if (!get('rag.asr.enabled')) return 'off'
  return blank(get('rag.asr.base_url')) ? 'need' : 'on'
}

export function rerankPath(get) {
  if (!get('rag.rerank.enabled')) return 'off'
  return blank(get('rag.rerank.model')) ? 'need' : 'on'
}

// The model card a switch needs, on the Models tab, or null when nothing is missing.
export function missingModel(path, get) {
  const to = (sec, label) => ({ href: '/settings/models#' + sectionAnchor(sec), label })
  if ((path === 'rag.rerank.enabled') && rerankPath(get) === 'need') return to('rag.rerank', 'Reranker model')
  if ((path === 'rag.parsing.pdf') && pdfPath(get) === 'need') return to('rag.parsing', 'Vision model')
  if ((path === 'rag.asr.enabled') && audioPath(get) === 'need') return to('rag.asr', 'Speech-to-text model')
  if (path === 'rag.retrieval.query_rewrite.enabled' && get(path)) {
    if (rerankPath(get) !== 'on') return to('rag.rerank', 'Reranker model')
    if (blank(get('rag.llm.model'))) return to('rag.llm', 'LLM')
  }
  return null
}

// The eight stages. `fields` are the settings that change the stage's state (for the pending mark).
const STAGE_DEFS = [
  { key: 'upload', label: 'Upload', tab: 'indexing', anchor: fieldAnchor('rag.parsing.max_pages_per_file'),
    fields: [] },
  { key: 'parse', label: 'Parse', tab: 'indexing', anchor: sectionAnchor('rag.parsing'),
    fields: ['rag.parsing.pdf', 'rag.parsing.vision.model', 'rag.parsing.vision.base_url', 'rag.asr.enabled', 'rag.asr.base_url'] },
  { key: 'chunk', label: 'Chunk', tab: 'retrieval', anchor: fieldAnchor('rag.retrieval.auto_merging.enabled'),
    fields: [] },
  { key: 'context', label: 'Context', tab: 'indexing', anchor: sectionAnchor('rag.contextual_retrieval'),
    fields: ['rag.contextual_retrieval.enabled'] },
  { key: 'embed', label: 'Embed', tab: 'models', anchor: sectionAnchor('rag.embedding'),
    fields: [] },
  { key: 'search', label: 'Search', tab: 'retrieval', anchor: sectionAnchor('rag.retrieval'),
    fields: ['rag.retrieval.hybrid_fusion', 'rag.retrieval.query_rewrite.enabled'] },
  { key: 'rerank', label: 'Rerank', tab: 'retrieval', anchor: sectionAnchor('rag.rerank'),
    fields: ['rag.rerank.enabled', 'rag.rerank.model'] },
  { key: 'answer', label: 'Answer', tab: 'models', anchor: sectionAnchor('rag.llm'),
    fields: [] },
]

export const STAGE_KEYS = STAGE_DEFS.map((s) => s.key)

// Where a click on a stage goes: its tab, scrolled to its section or field.
export function stageHref(key) {
  const s = STAGE_DEFS.find((d) => d.key === key)
  return s ? `/settings/${s.tab}#${s.anchor}` : '/settings/models'
}

// The stages with their state for these values:
//   state 'on' | 'alt' (runs, on the other path) | 'off' (bypassed) | 'need' (switched on, no model)
//   note  a few words for under the stage name
//   pending  true when an unapplied edit changes this stage
// `parse` also carries `audio` ('on' | 'off' | 'need') for the audio branch.
export function pipelineStages(get, pendingPaths = new Set()) {
  return STAGE_DEFS.map((d) => {
    const s = { key: d.key, label: d.label, href: stageHref(d.key), pending: d.fields.some((p) => pendingPaths.has(p)) }
    if (d.key === 'upload') return { ...s, state: 'on', note: 'files in' }
    if (d.key === 'parse') {
      const pdf = pdfPath(get)
      const audio = audioPath(get)
      const note = pdf === 'vision' ? 'vision model' : pdf === 'text' ? 'text layer' : 'needs a model'
      return { ...s, state: pdf === 'vision' ? 'on' : pdf === 'text' ? 'alt' : 'need', note, audio }
    }
    if (d.key === 'chunk') return { ...s, state: 'on', note: 'parent / child' }
    if (d.key === 'context') {
      return get('rag.contextual_retrieval.enabled') ? { ...s, state: 'on', note: 'LLM prefix' } : { ...s, state: 'off', note: 'skipped' }
    }
    if (d.key === 'embed') return { ...s, state: 'on', note: 'vectors' }
    if (d.key === 'search') {
      const note = 'hybrid · ' + (get('rag.retrieval.hybrid_fusion') || 'rrf') + (get('rag.retrieval.query_rewrite.enabled') ? ' · rewrite' : '')
      return { ...s, state: 'on', note }
    }
    if (d.key === 'rerank') {
      const r = rerankPath(get)
      return { ...s, state: r, note: r === 'on' ? 'cross-encoder' : r === 'off' ? 'skipped' : 'needs a model' }
    }
    return { ...s, state: 'on', note: 'LLM' }
  })
}

// ── Effect diagrams: fixed sample data, the current value applied to it ──

const num = (v, d) => (v === null || v === undefined || v === '' || Number.isNaN(Number(v)) ? d : Number(v))

export const TOPK_CARDS = 12

// Top K: the first K of 12 sample results are returned (`more` = how many past the 12 drawn).
export function topKEffect(k) {
  const n = Math.max(0, Math.floor(num(k, 0)))
  return { lit: Math.min(n, TOPK_CARDS), total: TOPK_CARDS, more: Math.max(0, n - TOPK_CARDS) }
}

export const CUTOFF_SAMPLE = [0.82, 0.71, 0.64, 0.52, 0.47, 0.38, 0.29, 0.21]

// Similarity cutoff: drops vector hits scoring below it — only under concat fusion
// (src/domain/rag/hybrid_search.py concat_fuse); rrf combines by rank and ignores it.
export function cutoffEffect(cutoff, fusion) {
  const c = num(cutoff, 0)
  const active = fusion === 'concat'
  return { cutoff: c, active, hits: CUTOFF_SAMPLE.map((score) => ({ score, kept: !active || score >= c })) }
}

// Sample: six candidates in retrieval order with the scores a reranker gives them.
export const RERANK_SAMPLE = [
  { id: 'A', score: 0.31 }, { id: 'B', score: 0.88 }, { id: 'C', score: 0.12 },
  { id: 'D', score: 0.67 }, { id: 'E', score: 0.05 }, { id: 'F', score: 0.49 },
]

// Reranker: on = sorted by score, those below the threshold dropped; off = retrieval order, all kept.
// Each item has `from` (retrieval position) and `to` (final position).
export function rerankEffect(enabled, threshold) {
  const t = num(threshold, 0)
  const order = enabled ? [...RERANK_SAMPLE].sort((a, b) => b.score - a.score) : RERANK_SAMPLE
  return {
    enabled: !!enabled,
    threshold: t,
    items: RERANK_SAMPLE.map((it, from) => ({ ...it, from, to: order.indexOf(it), dropped: !!enabled && it.score < t })),
  }
}

// Sample: two parents of four chunks each; three chunks of the first and one of the second match.
export const MERGE_SAMPLE = [{ id: 'P1', leaves: 4, hits: 3 }, { id: 'P2', leaves: 4, hits: 1 }]

// Auto-merging: a parent replaces its chunks when at least two of them match and hits / leaves
// reaches the threshold (src/domain/rag/merge_plan.py select_parents, MIN_MERGE_HITS).
export function mergeEffect(enabled, threshold) {
  const t = num(threshold, 0.5)
  return {
    enabled: !!enabled,
    threshold: t,
    parents: MERGE_SAMPLE.map((p) => ({ ...p, ratio: p.hits / p.leaves, merged: !!enabled && p.hits >= 2 && p.hits / p.leaves >= t })),
  }
}

export const NEIGHBOR_DOC = 9 // chunks in the sample section; the hit is the middle one

// Expand neighbours: the hit plus N chunks on each side, clipped to the section.
export function neighborEffect(on, n) {
  const hit = Math.floor(NEIGHBOR_DOC / 2)
  const k = on ? Math.max(0, Math.floor(num(n, 0))) : 0
  return {
    hit,
    chunks: Array.from({ length: NEIGHBOR_DOC }, (_, i) => ({ i, hit: i === hit, added: i !== hit && Math.abs(i - hit) <= k })),
  }
}

// Sample lists: vector (dense) and keyword (BM25) hits, best first.
export const FUSION_DENSE = ['A', 'B', 'C', 'D']
export const FUSION_SPARSE = ['C', 'E', 'F', 'A']
const RRF_K = 60

// Hybrid fusion: rrf = sum of 1 / (60 + rank) over both lists; concat = vector hits, then
// keyword-only hits. Each result says which lists found it.
export function fusionEffect(mode) {
  const src = (id) => (FUSION_DENSE.includes(id) && FUSION_SPARSE.includes(id) ? 'both' : FUSION_DENSE.includes(id) ? 'dense' : 'sparse')
  let order
  if (mode === 'concat') {
    order = [...FUSION_DENSE, ...FUSION_SPARSE.filter((id) => !FUSION_DENSE.includes(id))]
  } else {
    const score = {}
    for (const list of [FUSION_DENSE, FUSION_SPARSE]) list.forEach((id, i) => { score[id] = (score[id] || 0) + 1 / (RRF_K + i + 1) })
    order = Object.keys(score).sort((a, b) => score[b] - score[a])
  }
  return { mode: mode === 'concat' ? 'concat' : 'rrf', order: order.map((id) => ({ id, src: src(id) })) }
}

// Sample: a clear question and a vague one, with the best rerank score of their first search.
export const REWRITE_SAMPLE = [
  { id: 'clear', q: 'SEV-3 response target?', score: 0.99 },
  { id: 'vague', q: 'how fast is a sev3 looked at', score: 0.62 },
]

// Query rewriting (#17): a search is rewritten only when its best rerank score is below the
// threshold (src/domain/rag/query_rewrite.py is_weak); off = every question is searched once.
export function rewriteEffect(enabled, technique, threshold) {
  const t = num(threshold, 0.95)
  return {
    enabled: !!enabled,
    technique: technique || 'translate',
    threshold: t,
    samples: REWRITE_SAMPLE.map((s) => ({ ...s, fires: !!enabled && s.score < t })),
  }
}
