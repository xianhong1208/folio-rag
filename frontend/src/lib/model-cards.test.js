import { describe, it, expect } from 'vitest'
import { MODEL_CARDS, cardStatus, testedStatus, cardModel, cardWhere, keyShort, cardOfAnchor } from './model-cards'
import { fieldsOn } from './settings-changes'

const saved = {
  'rag.embedding.model': 'intfloat/multilingual-e5-large', 'rag.embedding.provider': 'vllm', 'rag.embedding.base_url': 'http://emb/v1',
  'rag.llm.model': 'gpt-oss-120b', 'rag.contextual_llm.model': null, 'rag.contextual_retrieval.enabled': true,
  'rag.rerank.enabled': true, 'rag.rerank.model': 'mxbai-rerank-base-v2', 'rag.rerank.api': 'score', 'rag.rerank.base_url': 'http://rr',
  'rag.parsing.vision.model': 'qwen3-vl-8b', 'rag.parsing.vision.base_url': 'https://v/v1',
  'rag.asr.enabled': true, 'rag.asr.base_url': 'https://a/v1', 'rag.asr.model': 'whisper-large-v3-turbo',
}
const values = (edits = {}) => (p) => (p in edits ? edits[p] : saved[p])

describe('model cards', () => {
  it('SET-CARD-001 six cards, one per model, in order, each with fields on the Models tab', () => {
    expect(MODEL_CARDS.map((c) => c.title)).toEqual(['Embedding', 'LLM (answers)', 'Contextual-prefix LLM', 'Reranker', 'Vision model', 'Speech-to-text'])
    for (const c of MODEL_CARDS) {
      const paths = fieldsOn('models', c.sec)
      expect(paths, c.sec).toContain(c.model)
      expect(paths, c.sec).toContain(c.key)
    }
  })
  it('SET-CARD-002 status word: set / not set / inherits LLM / off, following pending values', () => {
    const get = values()
    expect(MODEL_CARDS.map((c) => cardStatus(c.sec, get))).toEqual(['set', 'set', 'inherits LLM', 'set', 'set', 'set'])
    expect(cardStatus('rag.embedding', values({ 'rag.embedding.model': '' }))).toBe('not set')
    expect(cardStatus('rag.rerank', values({ 'rag.rerank.enabled': false }))).toBe('off')
    expect(cardStatus('rag.rerank', values({ 'rag.rerank.model': ' ' }))).toBe('not set')
    expect(cardStatus('rag.asr', values({ 'rag.asr.enabled': false }))).toBe('off')
    expect(cardStatus('rag.asr', values({ 'rag.asr.base_url': '' }))).toBe('not set')
    expect(cardStatus('rag.contextual_llm', values({ 'rag.contextual_retrieval.enabled': false }))).toBe('off')
    expect(cardStatus('rag.contextual_llm', values({ 'rag.contextual_llm.model': 'small' }))).toBe('set')
    // a vision model needs an endpoint too (src/config/roles.py vision_model)
    expect(cardStatus('rag.parsing', values({ 'rag.parsing.vision.base_url': null }))).toBe('not set')
  })
  it('SET-CARD-008 a filled-in card never says ready or reachable before Test (#103)', () => {
    for (const c of MODEL_CARDS) expect(['ready', 'reachable']).not.toContain(cardStatus(c.sec, values()))
  })
  it('SET-CARD-009 after Test the card says what the call found; edits, a running test and off/not set keep the word', () => {
    expect(testedStatus('set', { cls: 'ok', text: '✓ ok' }, false)).toBe('reachable')
    expect(testedStatus('set', { cls: 'bad', text: '✗ 404' }, false)).toBe('unreachable')
    expect(testedStatus('inherits LLM', { cls: 'bad', text: '✗' }, false)).toBe('unreachable')
    expect(testedStatus('set', { cls: '', text: 'Testing…' }, false)).toBe('set')
    expect(testedStatus('set', { cls: 'ok', text: '✓' }, true)).toBe('set')
    expect(testedStatus('set', undefined, false)).toBe('set')
    expect(testedStatus('off', { cls: 'ok', text: '✓' }, false)).toBe('off')
    expect(testedStatus('not set', { cls: 'bad', text: '✗' }, false)).toBe('not set')
  })
  it('SET-CARD-003 the full model name; the contextual-prefix LLM names the LLM it inherits', () => {
    expect(cardModel('rag.embedding', values())).toEqual({ text: 'intfloat/multilingual-e5-large', inherited: false })
    expect(cardModel('rag.contextual_llm', values())).toEqual({ text: 'gpt-oss-120b', inherited: true })
    expect(cardModel('rag.contextual_llm', values({ 'rag.contextual_llm.model': 'small' }))).toEqual({ text: 'small', inherited: false })
    expect(cardModel('rag.rerank', values({ 'rag.rerank.model': '' })).text).toBe('—')
  })
  it('SET-CARD-004 provider · endpoint; without a vision model PDFs still use the text layer', () => {
    expect(cardWhere('rag.embedding', values())).toBe('vllm · http://emb/v1')
    expect(cardWhere('rag.asr', values())).toBe('https://a/v1')
    expect(cardWhere('rag.parsing', values({ 'rag.parsing.vision.model': '' }))).toBe('PDFs: text layer · images refused')
    expect(cardWhere('rag.contextual_llm', values())).toBe('the LLM endpoint')
    expect(cardWhere('rag.embedding', values({ 'rag.embedding.provider': '', 'rag.embedding.base_url': null }))).toBe('provider default endpoint')
  })
  it('SET-CARD-005 key status never shows the key', () => {
    expect(keyShort({ is_set: true, env: 'RERANK_API_KEY', value: '•••' })).toEqual({ cls: 'ok', text: '$RERANK_API_KEY' })
    expect(keyShort({ is_set: true, env: null, value: 'sk-live' })).toEqual({ cls: 'warn', text: 'literal key' })
    expect(keyShort({ is_set: false })).toEqual({ cls: 'mute', text: 'no key' })
    expect(keyShort(undefined).text).toBe('no key')
  })
  it('SET-CARD-006 a link to a model section names its card', () => {
    expect(cardOfAnchor('sec-rag-rerank')).toBe('rag.rerank')
    expect(cardOfAnchor('sec-rag-parsing')).toBe('rag.parsing')
    expect(cardOfAnchor('sec-rag-retrieval')).toBeNull()
    expect(cardOfAnchor('')).toBeNull()
  })
})
