// Settings model (ported from the standalone console). Section metadata + per-path
// field definitions drive the Settings page; values come from GET /api/admin/settings.
// `probe` names the model role POST /api/admin/probe/{role} tests for that section.

const INHERIT = 'Empty = use the LLM section.'
const LLM_PROVIDERS = ['', 'openai', 'openai-compatible', 'vllm', 'ollama', 'azure']

// `desc` and `hint` are one plain sentence each; `more` holds the details, shown in an (i) tooltip.
// `modelTitle` names the section's model card on the Models tab when the section's switches live
// on another tab (Tony, 2026-12-23: the Models tab holds every model connection and nothing else).
export const META = {
  'rag.embedding': { title: 'Embedding', icon: 'layers', probe: 'embedding', desc: 'Turns documents and questions into vectors.', warn: 'Changing any field makes existing folder vectors incompatible with the new model — those folders must be re-indexed. New uploads use the new settings immediately.' },
  'rag.llm': { title: 'LLM', icon: 'spark', probe: 'llm', desc: 'Writes answers and evaluations, and contextual prefixes unless overridden.' },
  'rag.contextual_llm': { title: 'Contextual-Prefix LLM', icon: 'spark', probe: 'contextual_llm', desc: 'Optional model for contextual prefixes; a small, fast model is enough.', more: 'It writes one short sentence of context per chunk and runs once per chunk, so a small model saves a lot of indexing time and cost.' },
  'rag.contextual_retrieval': { title: 'Contextual Retrieval', icon: 'list', desc: 'Adds a one-line context prefix to each chunk at index time.' },
  'rag.rerank': { title: 'Reranker', modelTitle: 'Reranker model', icon: 'sort', probe: 'rerank', desc: 'Re-scores the search results with a cross-encoder.' },
  'rag.parsing': { title: 'Document Parsing', modelTitle: 'Vision model', icon: 'scan', probe: 'vision', desc: 'How PDFs and images are read.', more: 'With a vision model (an OpenAI-compatible chat model that accepts images, e.g. Qwen3-VL on Forgeyard) every PDF page and image is transcribed by it. Without one, PDFs are read from their text layer and image uploads are refused.' },
  'rag.asr': { title: 'Speech-to-Text', modelTitle: 'Speech-to-text model', icon: 'mic', probe: 'asr', desc: 'Transcribes uploaded audio.', more: 'An OpenAI-compatible /audio/transcriptions endpoint (e.g. Forgeyard, speaches, OpenAI). Without an endpoint, audio uploads are refused.' },
  'rag.retrieval': { title: 'Retrieval', icon: 'sliders', desc: 'How a question finds chunks: hybrid search, merging, neighbours.' },
}

const roleLlm = (role) => ({
  [`rag.${role}.provider`]: { label: 'Provider', type: 'select', options: LLM_PROVIDERS, nullable: true, hint: INHERIT },
  [`rag.${role}.model`]: { label: 'Model', type: 'text', nullable: true, hint: INHERIT },
  [`rag.${role}.base_url`]: { label: 'Endpoint', type: 'text', nullable: true, hint: INHERIT },
  [`rag.${role}.api_key`]: { label: 'API Key', type: 'secret', hint: INHERIT },
})

export const FIELDS = {
  'rag.embedding.provider': { label: 'Provider', type: 'select', options: ['vllm', 'openai', 'openai-compatible', 'azure', 'ollama', 'huggingface'] },
  'rag.embedding.model': { label: 'Model', type: 'text', hint: 'e.g. intfloat/multilingual-e5-large or BAAI/bge-m3.' },
  'rag.embedding.dimension': { label: 'Dimension', type: 'number', hint: "The model's output size (e5-large and bge-m3: 1024)." },
  'rag.embedding.base_url': { label: 'Endpoint', type: 'text', hint: 'OpenAI-compatible base URL, usually ending in /v1.', more: 'Empty = api.openai.com for provider openai.' },
  'rag.embedding.api_key': { label: 'API Key', type: 'secret' },
  'rag.embedding.query_prefix': { label: 'Query Prefix', type: 'text', hint: 'Put before each question.', more: 'The e5 family needs "query: "; leave it empty for bge.' },
  'rag.embedding.passage_prefix': { label: 'Passage Prefix', type: 'text', hint: 'Put before each chunk.', more: 'The e5 family needs "passage: "; leave it empty for bge.' },
  'rag.embedding.request_dimensions': { label: 'Send Dimensions', type: 'bool', hint: 'Ask the API for vectors of exactly this size.', more: 'For Matryoshka models such as text-embedding-3-*.' },
  'rag.embedding.timeout': { label: 'Timeout (s)', type: 'number' },
  'rag.embedding.max_retries': { label: 'Retries', type: 'number', hint: 'On 429, 5xx and timeouts, with backoff.' },
  'rag.llm.provider': { label: 'Provider', type: 'select', options: ['vllm', 'openai', 'openai-compatible', 'azure', 'ollama'] },
  'rag.llm.model': { label: 'Model', type: 'text' },
  'rag.llm.base_url': { label: 'Endpoint', type: 'text', hint: 'OpenAI-compatible base URL.', more: 'Empty = api.openai.com for provider openai.' },
  'rag.llm.api_key': { label: 'API Key', type: 'secret' },
  'rag.llm.timeout': { label: 'Timeout (s)', type: 'number' },
  'rag.llm.max_retries': { label: 'Retries', type: 'number', hint: 'On 429, 5xx and timeouts, honouring Retry-After.' },
  ...roleLlm('contextual_llm'),
  'rag.contextual_retrieval.enabled': { label: 'Enabled', type: 'bool', hint: 'Off indexes much faster but finds less.' },
  'rag.contextual_retrieval.max_context_length': { label: 'Max Prefix Length (chars)', type: 'number' },
  'rag.contextual_retrieval.max_concurrent': { label: 'Concurrent LLM Requests', type: 'number' },
  'rag.contextual_retrieval.max_doc_chars': { label: 'Max Document Chars', type: 'number' },
  'rag.contextual_retrieval.max_tokens': { label: 'Max Generation Tokens', type: 'number' },
  'rag.contextual_retrieval.reasoning_effort': { label: 'Reasoning Effort', type: 'select', options: ['low', 'medium', 'high'] },
  'rag.contextual_retrieval.max_calls_per_file': { label: 'Max LLM Calls per File', type: 'number', hint: '0 = unlimited.', more: 'Chunks past the cap get no prefix this time; a later re-index fills them in.' },
  'rag.contextual_retrieval.max_tokens_per_day': { label: 'Max Tokens per Day', type: 'number', hint: '0 = unlimited.', more: 'Estimated, for the whole server; resets at UTC midnight.' },
  'rag.rerank.enabled': { label: 'Enabled', type: 'bool', hint: 'Re-score the results before they are returned.' },
  'rag.rerank.api': { label: 'API Style', type: 'select', options: ['score', 'cohere', 'jina', 'generic'], hint: 'How the rerank server is called.', more: 'score = vLLM /v1/score; cohere / jina = /v1/rerank; generic = OpenAI-compatible /rerank servers.' },
  'rag.rerank.model': { label: 'Model', type: 'text', hint: 'The name the rerank server serves.', more: 'A wrong name makes results silently fall back to retrieval order.' },
  'rag.rerank.base_url': { label: 'Endpoint', type: 'text' },
  'rag.rerank.endpoint_path': { label: 'Endpoint Path', type: 'text', nullable: true, hint: "Empty = the API style's default.", more: 'For example /v2/rerank for Cohere v2.' },
  'rag.rerank.api_key': { label: 'API Key', type: 'secret' },
  'rag.rerank.top_n': { label: 'Top N', type: 'number', nullable: true, hint: 'How many results the reranker keeps; empty = Top K.' },
  'rag.rerank.score_threshold': { label: 'Score Threshold', type: 'number', step: 0.05, range: [0, 1], hint: 'Results scoring below this are dropped.', more: "0.5 suits mxbai-rerank-v2 with its chat template (its relevant / not-relevant boundary); other models need their own calibration." },
  'rag.rerank.timeout': { label: 'Timeout (s)', type: 'number' },
  'rag.rerank.max_retries': { label: 'Retries', type: 'number', hint: 'Then results keep retrieval order.' },
  'rag.rerank.query_template': { label: 'Query Template', type: 'textarea' },
  'rag.rerank.document_template': { label: 'Document Template', type: 'textarea' },
  'rag.rerank.gap_threshold': { label: 'Knowledge Gap Threshold', type: 'number', step: 0.05, range: [0, 1], hint: 'Below this best score, a question counts as a knowledge gap.', more: 'Query Analytics lists a question as a knowledge gap when its latest search returned nothing or its best rerank score is below this.' },
  'rag.rerank.auto_template': { label: 'Auto Chat Template', type: 'bool', hint: 'Use the mxbai-rerank-v2 chat prompt when the templates are default.', more: 'Applies the official Qwen chat prompt for mxbai-rerank-v2 while the query and document templates are the defaults. Turn it off if the rerank server already applies a chat template.' },
  'rag.parsing.pdf': { label: 'PDF Parsing', type: 'select', options: ['auto', 'vision', 'text'], hint: 'auto = the vision model when one is set, else the text layer.', more: 'vision = always the vision model · text = never send PDFs to the model (images still go to the vision model when one is set).' },
  'rag.parsing.vision.provider': { label: 'Vision Provider', type: 'select', options: ['openai-compatible', 'openai', 'vllm', 'ollama', 'azure'] },
  'rag.parsing.vision.model': { label: 'Vision Model', type: 'text', hint: 'A chat model that accepts images; empty = text layer only.', more: 'For example qwen3-vl-8b (Forgeyard) or gpt-4o-mini.' },
  'rag.parsing.vision.base_url': { label: 'Vision Endpoint', type: 'text', hint: 'OpenAI-compatible base URL, usually ending in /v1.', more: 'A private CA goes in rag.parsing.vision.ca_file (VISION_CA_FILE).' },
  'rag.parsing.vision.api_key': { label: 'API Key', type: 'secret' },
  'rag.parsing.max_concurrency': { label: 'Pages in Flight', type: 'number', hint: 'Pages sent to the vision model at once, server-wide.', more: 'The pages of one file run in this many ordered blocks.' },
  'rag.parsing.max_pages_per_file': { label: 'Max Pages per File', type: 'number', hint: '0 = unlimited; larger files are refused before any call.' },
  'rag.parsing.max_pages_per_day': { label: 'Max Pages per Day', type: 'number', hint: '0 = unlimited.', more: 'For the whole server; resets at UTC midnight.' },
  'rag.parsing.max_figures_per_file': { label: 'Max Figures per File', type: 'number', hint: 'Images described per file; each counts as a page. 0 = unlimited.', more: 'Embedded images in text-layer PDFs and Office files get one vision call each; icons and logos are skipped. Over the cap the file still indexes, without those descriptions.' },
  'rag.parsing.on_page_failure': { label: 'On Page Failure', type: 'select', options: ['mark', 'fail'], hint: 'mark = keep the file and mark the page; fail = fail the file.' },
  'rag.asr.enabled': { label: 'Enable Audio Transcription', type: 'bool', hint: 'Off = audio uploads are refused.' },
  'rag.asr.base_url': { label: 'Endpoint', type: 'text', hint: 'OpenAI-compatible base URL, usually ending in /v1.', more: 'For example https://forgeyard.example:7860/v1.' },
  'rag.asr.api_key': { label: 'API Key', type: 'secret' },
  'rag.asr.model': { label: 'Model', type: 'text', hint: 'e.g. whisper-large-v3-turbo.' },
  'rag.asr.language': { label: 'Language Hint', type: 'text', nullable: true, hint: 'ISO-639-1 code such as zh; empty = auto-detect.' },
  'rag.asr.chinese_conversion': { label: 'Chinese Script', type: 'select', options: ['s2twp', 'none'], hint: 's2twp = Traditional Chinese with Taiwan phrasing.', more: 'Whisper writes Simplified Chinese; none keeps what the endpoint returns. English is never changed.' },
  'rag.asr.segment_seconds': { label: 'Segment Length (s)', type: 'number', hint: 'Long audio is sent in pieces cut at silences.', more: 'At most 780 s, about 25 MB per piece.' },
  'rag.asr.timeout': { label: 'Timeout per Segment (s)', type: 'number' },
  'rag.asr.max_retries': { label: 'Retries', type: 'number', hint: 'Also re-asks on empty or runaway transcripts.' },
  'rag.retrieval.default_top_k': { label: 'Top K', type: 'number', hint: 'How many results a search returns.' },
  'rag.retrieval.default_similarity_cutoff': { label: 'Similarity Cutoff', type: 'number', step: 0.05, range: [0, 1], hint: 'Drops vector hits below this score; concat fusion only.', more: 'With rrf fusion the cutoff has no effect: results are combined by rank, not by score.' },
  'rag.retrieval.default_sparse_top_k': { label: 'BM25 Candidates', type: 'number', hint: 'Keyword hits fetched per search.' },
  'rag.retrieval.rerank_pool': { label: 'Rerank Pool', type: 'select', options: ['per_list', 'fused'], hint: 'Which candidates the reranker scores.', more: 'per_list = the dense top N plus the BM25 top M (below): the same recall as fused 60 on the golden set with about 35 pairs, about 130 ms faster. fused = the top Rerank Candidates of the fused list.' },
  'rag.retrieval.rerank_dense_candidates': { label: 'Rerank Dense Candidates', type: 'number', hint: 'per_list: vector hits the reranker sees.', more: 'max(3 × Top K, this). Cross-lingual and paraphrased hits sit at dense rank 15–30.' },
  'rag.retrieval.rerank_sparse_candidates': { label: 'Rerank BM25 Candidates', type: 'number', hint: 'per_list: keyword hits the reranker sees as well.' },
  'rag.retrieval.max_search_folders': { label: 'Max Folders per Search', type: 'number', hint: 'A search across folders reads at most this many.', more: 'The most recently updated folders win; the rest are listed as skipped.' },
  'rag.retrieval.rerank_candidates': { label: 'Rerank Candidates', type: 'number', hint: 'fused: candidates the reranker sees.', more: 'max(3 × Top K, this).' },
  'rag.retrieval.min_relevance': { label: 'Min Relevance (MCP)', type: 'number', step: 0.05, range: [0, 1], hint: 'Below this score an MCP search is flagged low_relevance; 0 = off.', more: 'The agent is told the folder probably does not answer and weaker results are marked. It flags only and never drops — Score Threshold drops. 0.9 suits mxbai-rerank-v2; recalibrate for other models.' },
  'rag.retrieval.default_hybrid_alpha': { label: 'Hybrid Alpha', type: 'number', step: 0.05, range: [0, 1], hint: 'Deprecated and ignored.', more: 'Dense and BM25 hits are combined by rank (Hybrid Fusion).' },
  'rag.retrieval.hybrid_fusion': { label: 'Hybrid Fusion', type: 'select', options: ['rrf', 'concat'], hint: 'How vector and keyword hits are combined.', more: 'rrf = Reciprocal Rank Fusion (recommended). concat = vector hits, then keyword-only hits, left for the reranker to order.' },
  'rag.retrieval.segmenter': { label: 'Chinese Segmenter', type: 'select', options: ['', 'ckip', 'jieba', 'bigram'], nullable: true, hint: 'Keyword-search tokenizer; empty = follow the profile.', more: 'The profile picks ckip (bigram under the cloud profile). ckip = most accurate (local model, not allowed in the cloud profile); jieba = fast, pure Python; bigram = no dependency. After a change, run Rebuild FTS on each flagged folder.' },
  'rag.retrieval.expand_context_default': { label: 'Expand Neighbors by Default', type: 'bool', hint: 'Return the chunks around each hit too.' },
  'rag.retrieval.expand_context_neighbors': { label: 'Neighbor Count', type: 'number', hint: 'Chunks taken on each side of a hit, within its section.' },
  'rag.retrieval.auto_merging.enabled': { label: 'Auto-Merging', type: 'bool', hint: 'Return the parent when enough of its chunks match.' },
  'rag.retrieval.auto_merging.merge_threshold': { label: 'Merge Threshold', type: 'number', step: 0.05, range: [0, 1], hint: 'Share of a parent’s chunks that must match.' },
  'rag.retrieval.query_rewrite.enabled': { label: 'Query Rewriting', type: 'bool', hint: 'When a search finds only weak matches, the LLM rewrites the question and it is searched again.', more: 'Only searches whose best rerank score is below the threshold make the extra LLM call (about 1.5 s); a clear question costs nothing. Needs the reranker and the LLM. If the LLM fails or times out, the first results are returned. MCP callers can turn it off per call with rewrite: false.' },
  'rag.retrieval.query_rewrite.technique': { label: 'Rewrite Technique', type: 'select', options: ['translate', 'rewrite'], hint: 'translate = also search the question in the other language; rewrite = fix typos and abbreviations.', more: 'translate: Chinese questions are searched in English too and the other way round, and the two result lists are merged; it found the most on the hard eval set (a Chinese and English corpus). rewrite: one corrected question in the same language; the better of the two result lists is kept.' },
  'rag.retrieval.query_rewrite.threshold': { label: 'Weak Below', type: 'number', step: 0.01, range: [0, 1], hint: 'A search whose best rerank score is below this is rewritten.', more: '0.95 suits mxbai-rerank-v2: on the eval sets only searches that missed the answer scored below it. Recalibrate for another reranker.' },
  'rag.retrieval.query_rewrite.timeout': { label: 'Rewrite Timeout (s)', type: 'number', hint: 'After this the first results are returned.' },
}

export const PRESETS = {
  precision: { label: 'High Precision', sub: 'Fewer, high-confidence results', patch: { 'rag.retrieval.default_top_k': 3, 'rag.retrieval.default_similarity_cutoff': 0.5, 'rag.rerank.enabled': true, 'rag.rerank.score_threshold': 0.3 } },
  balanced: { label: 'Balanced', sub: 'Default tuning', patch: { 'rag.retrieval.default_top_k': 5, 'rag.retrieval.default_similarity_cutoff': 0.35, 'rag.retrieval.default_sparse_top_k': 12, 'rag.rerank.enabled': true, 'rag.rerank.score_threshold': 0.1 } },
  recall: { label: 'High Recall', sub: 'Cast a wide net', patch: { 'rag.retrieval.default_top_k': 12, 'rag.retrieval.default_similarity_cutoff': 0.15, 'rag.retrieval.default_sparse_top_k': 30, 'rag.rerank.enabled': true, 'rag.rerank.score_threshold': 0.0 } },
}

export function sectionOf(path) {
  let best = ''
  for (const sec of Object.keys(META)) if (path.startsWith(sec + '.') && sec.length > best.length) best = sec
  return best || path.split('.').slice(0, -1).join('.')
}

// Empty select / text values of nullable fields mean "unset" (inherit / follow the profile).
export function normalizeValue(f, v) {
  if (f && f.nullable && v === '') return null
  return v
}

// Key indicator for a secret setting: never the key, only whether one is set and where from.
export function keyIndicator(entry) {
  if (!entry || !entry.is_set) return { cls: 'mute', text: 'Not set' }
  if (entry.env) return { cls: 'ok', text: `Set · from $${entry.env}` }
  return { cls: 'warn', text: 'Set · literal value' }
}

// How PDFs and images are read, for the Overview (GET /api/admin/overview → models.parsing).
export function parsingLabel(parsing) {
  if (!parsing || !parsing.model) return { text: 'Text layer only', state: 'unset', title: 'PDFs are read from their text layer; image uploads are refused (no rag.parsing.vision)' }
  const pdf = parsing.pdf === 'vision' ? 'PDFs + images' : 'images (PDFs: text layer)'
  return { text: `${parsing.model} · ${pdf}`, state: 'ready', title: parsing.summary || '' }
}

// Render a probe result ({status, detail, latency_ms}) as a status line.
export function probeText(r) {
  if (!r) return { cls: '', text: '' }
  const ms = r.latency_ms != null ? ` · ${r.latency_ms} ms` : ''
  if (r.status === 'ok') return { cls: 'ok', text: `✓ ${r.detail}${ms}` }
  if (r.status === 'local') return { cls: 'ok', text: `✓ ${r.detail}` }
  if (r.status === 'disabled' || r.status === 'unset') return { cls: '', text: r.detail }
  return { cls: 'bad', text: `✗ ${r.detail}${ms}` }
}
