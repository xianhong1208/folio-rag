// Settings page model: which tab shows which section, and the pending-change set behind the
// single "Apply" bar. Edits from every tab accumulate in one `dirty` map (path -> new value);
// nothing reaches the server until Apply, which sends them in one PUT.
import { FIELDS, META, sectionOf } from './settings-config'

// Tony, 2026-12-23 (#93): the Models tab holds every model connection and nothing else; the
// other tabs hold only feature switches and tuning. A section can therefore appear on two tabs
// (e.g. the reranker's model on Models, its on/off switch and threshold on Retrieval); each
// field is on exactly one tab (tabOfField).
export const TABS = [
  { key: 'models', label: 'Models', query: 'who embeds, who answers',
    sections: ['rag.embedding', 'rag.llm', 'rag.contextual_llm', 'rag.rerank', 'rag.parsing', 'rag.asr'] },
  { key: 'indexing', label: 'Indexing', query: 'how documents become chunks',
    sections: ['rag.parsing', 'rag.contextual_retrieval'] },
  { key: 'retrieval', label: 'Retrieval', query: 'how a query finds them again',
    sections: ['rag.retrieval', 'rag.rerank'] },
  { key: 'speech', label: 'Speech', query: 'audio in, text out',
    sections: ['rag.asr'] },
]

// Sections that are a model connection through and through.
const MODEL_SECTIONS = ['rag.embedding', 'rag.llm', 'rag.contextual_llm']
// Model-connection fields of sections whose switches live on another tab.
const MODEL_PATHS = new Set([
  'rag.rerank.api', 'rag.rerank.model', 'rag.rerank.base_url', 'rag.rerank.endpoint_path', 'rag.rerank.api_key',
  'rag.rerank.timeout', 'rag.rerank.max_retries', 'rag.rerank.query_template', 'rag.rerank.document_template',
  'rag.parsing.vision.provider', 'rag.parsing.vision.model', 'rag.parsing.vision.base_url', 'rag.parsing.vision.api_key',
  'rag.asr.base_url', 'rag.asr.api_key', 'rag.asr.model', 'rag.asr.timeout', 'rag.asr.max_retries',
])

export function isModelField(path) {
  return MODEL_PATHS.has(path) || MODEL_SECTIONS.includes(sectionOf(path))
}

// The tab a field is shown on: model connections on Models, everything else on its section's
// feature tab.
export function tabOfField(path) {
  if (isModelField(path)) return 'models'
  const sec = sectionOf(path)
  return (TABS.find((t) => t.key !== 'models' && t.sections.includes(sec)) || TABS[0]).key
}

// The fields of one section shown on one tab, in field order.
export function fieldsOn(tabKey, sec) {
  return Object.keys(FIELDS).filter((p) => sectionOf(p) === sec && tabOfField(p) === tabKey)
}

// The contextual-prefix override is optional; the Models tab folds it away under the main LLM.
export const OVERRIDE_SECTIONS = ['rag.contextual_llm']

// The old console linked /settings/<section> (e.g. /settings/embedding); keep those links working.
// Each lands on the tab that holds the section's switches (the reranker's on/off is on Retrieval);
// a section without switches lands on Models. answer-llm / eval-llm were removed in 1.5 (answers
// and evaluation use the LLM); their links still open the Models tab.
const LEGACY = { embedding: 'models', llm: 'models', 'contextual-llm': 'models', 'answer-llm': 'models', 'eval-llm': 'models',
  contextual: 'indexing', parsing: 'indexing', reranker: 'retrieval', retrieval: 'retrieval', asr: 'speech' }

export function tabFromParam(param) {
  if (TABS.some((t) => t.key === param)) return param
  return LEGACY[param] || 'models'
}

// The feature tab of a section (Models for a section that is only a model connection).
export function tabOfSection(sec) {
  return (TABS.find((t) => t.key !== 'models' && t.sections.includes(sec)) || TABS[0]).key
}

const same = (a, b) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null)

// Pending changes, in field order: [{path, label, section, tab, from, to}]. An edit that was
// typed back to the saved value is not a change.
export function diffChanges(dirty, state) {
  const out = []
  for (const path of Object.keys(FIELDS)) {
    if (!(path in dirty) || !state || !(path in state)) continue
    const from = state[path].value
    const to = dirty[path]
    if (same(from, to)) continue
    const section = sectionOf(path)
    out.push({ path, label: `${META[section]?.title || section} · ${FIELDS[path].label}`, section, tab: tabOfField(path), from, to, secret: FIELDS[path].type === 'secret' })
  }
  return out
}

// Number of pending changes per tab, for the dots on the tab strip.
export function changesPerTab(changes) {
  const n = {}
  for (const c of changes) n[c.tab] = (n[c.tab] || 0) + 1
  return n
}

// A preset only fills the form: its values join the pending set (overwriting edits to the same
// fields) and are reviewed and applied like any other change.
export function stagePreset(dirty, patch) {
  return { ...dirty, ...patch }
}

// Changes that invalidate existing vectors (embedding section) need a re-index warning on Apply.
export function needsReindex(changes) {
  return changes.some((c) => META[c.section]?.warn)
}

// How a value is shown in the review list. Secrets are never echoed back.
export function showValue(v, secret) {
  if (secret) return v ? 'new key' : 'unset'
  if (v === null || v === undefined || v === '') return '—'
  if (typeof v === 'boolean') return v ? 'on' : 'off'
  const s = String(v)
  return s.length > 48 ? s.slice(0, 47) + '…' : s
}
