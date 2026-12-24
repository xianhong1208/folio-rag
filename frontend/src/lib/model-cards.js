// The Models tab as one card per model (Tony, 2026-12-23): what each collapsed card says, from
// the values on the page (saved values with pending edits on top). `get(path)` returns that value.

const blank = (v) => v === null || v === undefined || String(v).trim() === ''

// Card order, the section behind each card and the paths it summarises.
export const MODEL_CARDS = [
  { sec: 'rag.embedding', title: 'Embedding', model: 'rag.embedding.model', provider: 'rag.embedding.provider', url: 'rag.embedding.base_url', key: 'rag.embedding.api_key' },
  { sec: 'rag.llm', title: 'LLM (answers)', model: 'rag.llm.model', provider: 'rag.llm.provider', url: 'rag.llm.base_url', key: 'rag.llm.api_key' },
  { sec: 'rag.contextual_llm', title: 'Contextual-prefix LLM', model: 'rag.contextual_llm.model', provider: 'rag.contextual_llm.provider', url: 'rag.contextual_llm.base_url', key: 'rag.contextual_llm.api_key' },
  { sec: 'rag.rerank', title: 'Reranker', model: 'rag.rerank.model', provider: 'rag.rerank.api', url: 'rag.rerank.base_url', key: 'rag.rerank.api_key' },
  { sec: 'rag.parsing', title: 'Vision model', model: 'rag.parsing.vision.model', provider: 'rag.parsing.vision.provider', url: 'rag.parsing.vision.base_url', key: 'rag.parsing.vision.api_key' },
  { sec: 'rag.asr', title: 'Speech-to-text', model: 'rag.asr.model', provider: null, url: 'rag.asr.base_url', key: 'rag.asr.api_key' },
]

// One status word per card: set / not set / inherits LLM / off. "set" only says the values are
// filled in; nothing has called the endpoint (testedStatus says what Test found).
//   reranker, speech-to-text: off when their switch is off
//   contextual-prefix LLM: off when contextual retrieval is off; inherits the LLM without a model of its own
//   vision: needs a model and an endpoint (src/config/roles.py vision_model)
//   speech-to-text: needs an endpoint
export function cardStatus(sec, get) {
  if (sec === 'rag.rerank') {
    if (!get('rag.rerank.enabled')) return 'off'
    return blank(get('rag.rerank.model')) ? 'not set' : 'set'
  }
  if (sec === 'rag.asr') {
    if (!get('rag.asr.enabled')) return 'off'
    return blank(get('rag.asr.base_url')) ? 'not set' : 'set'
  }
  if (sec === 'rag.contextual_llm') {
    if (!get('rag.contextual_retrieval.enabled')) return 'off'
    return blank(get('rag.contextual_llm.model')) ? 'inherits LLM' : 'set'
  }
  if (sec === 'rag.parsing') {
    return blank(get('rag.parsing.vision.model')) || blank(get('rag.parsing.vision.base_url')) ? 'not set' : 'set'
  }
  const card = MODEL_CARDS.find((c) => c.sec === sec)
  return card && !blank(get(card.model)) ? 'set' : 'not set'
}

// The model line of a collapsed card. The contextual-prefix LLM without its own model names the
// LLM it inherits.
// The status word after Test (#103): a card that has a model to call says what the call found —
// reachable or unreachable — instead of "set". A probe that is still running, or that reports the
// role disabled or unset, leaves the word alone. A card with unapplied edits keeps its word: Test
// calls the applied settings, not the edits.
export function testedStatus(status, probe, pending) {
  if (pending || !probe || (status !== 'set' && status !== 'inherits LLM')) return status
  if (probe.cls === 'ok') return 'reachable'
  if (probe.cls === 'bad') return 'unreachable'
  return status
}

export function cardModel(sec, get) {
  const card = MODEL_CARDS.find((c) => c.sec === sec)
  const own = card ? get(card.model) : null
  if (!blank(own)) return { text: String(own), inherited: false }
  if (sec === 'rag.contextual_llm' && !blank(get('rag.llm.model'))) return { text: String(get('rag.llm.model')), inherited: true }
  return { text: '—', inherited: false }
}

// The small line under the model: provider · endpoint. Without a vision model PDFs still work
// (text layer), so that card says so.
export function cardWhere(sec, get) {
  const card = MODEL_CARDS.find((c) => c.sec === sec)
  if (!card) return ''
  if (sec === 'rag.parsing' && cardStatus(sec, get) === 'not set') return 'PDFs: text layer · images refused'
  if (sec === 'rag.contextual_llm' && blank(get('rag.contextual_llm.model'))) return 'the LLM endpoint'
  const parts = [card.provider && get(card.provider), get(card.url)].filter((v) => !blank(v))
  return parts.length ? parts.join(' · ') : 'provider default endpoint'
}

// Key status, short: never the key, only whether one is set and where it comes from.
export function keyShort(entry) {
  if (!entry || !entry.is_set) return { cls: 'mute', text: 'no key' }
  if (entry.env) return { cls: 'ok', text: '$' + entry.env }
  return { cls: 'warn', text: 'literal key' }
}

// The section a /settings/models#<anchor> link points at, so its card can open.
export function cardOfAnchor(anchor) {
  const card = MODEL_CARDS.find((c) => 'sec-' + c.sec.replaceAll('.', '-') === anchor)
  return card ? card.sec : null
}
