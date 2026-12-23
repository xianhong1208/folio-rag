import { describe, it, expect } from 'vitest'
import { META, PRESETS, FIELDS } from './settings-config'
import { TABS, OVERRIDE_SECTIONS, tabFromParam, tabOfSection, tabOfField, fieldsOn, isModelField, diffChanges, changesPerTab, stagePreset, needsReindex, showValue } from './settings-changes'

const state = {
  'rag.retrieval.default_top_k': { value: 10 },
  'rag.retrieval.default_similarity_cutoff': { value: 0.25 },
  'rag.embedding.model': { value: 'intfloat/multilingual-e5-large' },
  'rag.rerank.enabled': { value: true },
  'rag.rerank.model': { value: 'mxbai-rerank-base-v2' },
  'rag.llm.api_key': { value: '•••', is_set: true },
}

describe('tabs', () => {
  it('SET-TAB-001 every settings field is on exactly one tab', () => {
    for (const path of Object.keys(FIELDS)) {
      const on = TABS.filter((t) => t.sections.some((sec) => fieldsOn(t.key, sec).includes(path)))
      expect(on.map((t) => t.key), path).toEqual([tabOfField(path)])
    }
    // and every section appears somewhere
    expect(Object.keys(META).every((sec) => TABS.some((t) => t.sections.includes(sec)))).toBe(true)
  })
  it('SET-TAB-002 the Models tab holds every model connection and nothing else (Tony, 2026-12-23)', () => {
    const models = TABS.find((t) => t.key === 'models')
    const onModels = models.sections.flatMap((sec) => fieldsOn('models', sec))
    // connection fields of every model, including the reranker, vision and speech-to-text models
    for (const p of ['rag.embedding.model', 'rag.embedding.dimension', 'rag.llm.api_key', 'rag.contextual_llm.base_url',
      'rag.rerank.model', 'rag.rerank.api', 'rag.rerank.endpoint_path', 'rag.rerank.query_template', 'rag.rerank.timeout',
      'rag.parsing.vision.model', 'rag.parsing.vision.base_url', 'rag.asr.base_url', 'rag.asr.model', 'rag.asr.max_retries']) {
      expect(onModels).toContain(p)
    }
    // every api_key, endpoint and model name is on Models
    for (const p of Object.keys(FIELDS)) if (/\.(api_key|base_url|model)$/.test(p)) expect(tabOfField(p), p).toBe('models')
    // switches and tuning are not
    for (const p of ['rag.rerank.enabled', 'rag.rerank.score_threshold', 'rag.rerank.top_n', 'rag.rerank.gap_threshold',
      'rag.rerank.auto_template', 'rag.parsing.pdf', 'rag.parsing.max_pages_per_file', 'rag.parsing.on_page_failure',
      'rag.contextual_retrieval.enabled', 'rag.asr.enabled', 'rag.asr.language', 'rag.asr.chinese_conversion',
      'rag.asr.segment_seconds', 'rag.retrieval.default_top_k']) {
      expect(isModelField(p), p).toBe(false)
      expect(onModels).not.toContain(p)
    }
    expect(tabOfField('rag.rerank.enabled')).toBe('retrieval')
    expect(tabOfField('rag.parsing.pdf')).toBe('indexing')
    expect(tabOfField('rag.asr.segment_seconds')).toBe('speech')
  })
  it('old /settings/<section> links land on the right tab', () => {
    expect(tabFromParam('embedding')).toBe('models')
    expect(tabFromParam('reranker')).toBe('retrieval')
    expect(tabFromParam('asr')).toBe('speech')
    expect(tabFromParam('parsing')).toBe('indexing')
    expect(tabFromParam('retrieval')).toBe('retrieval')
    expect(tabFromParam('settings')).toBe('models')
    expect(tabFromParam(undefined)).toBe('models')
  })
  it('old answer-llm / eval-llm links still open the Models tab (roles removed in 1.5)', () => {
    expect(tabFromParam('answer-llm')).toBe('models')
    expect(tabFromParam('eval-llm')).toBe('models')
    expect(tabFromParam('contextual-llm')).toBe('models')
  })
  it('the Models tab folds one optional contextual override under the LLM', () => {
    const models = TABS.find((t) => t.key === 'models')
    expect(models.sections.slice(0, 3)).toEqual(['rag.embedding', 'rag.llm', 'rag.contextual_llm'])
    expect(OVERRIDE_SECTIONS).toEqual(['rag.contextual_llm'])
  })
  it('maps sections to tabs', () => {
    expect(tabOfSection('rag.rerank')).toBe('retrieval')
    expect(tabOfSection('rag.contextual_llm')).toBe('models')
  })
})

describe('pending changes', () => {
  it('lists real changes with from/to, in field order, across tabs', () => {
    const c = diffChanges({ 'rag.retrieval.default_top_k': 12, 'rag.embedding.model': 'BAAI/bge-m3', 'rag.rerank.enabled': false, 'rag.rerank.model': 'x' }, state)
    expect(c.map((x) => [x.path, x.from, x.to, x.tab])).toEqual([
      ['rag.embedding.model', 'intfloat/multilingual-e5-large', 'BAAI/bge-m3', 'models'],
      ['rag.rerank.enabled', true, false, 'retrieval'],
      ['rag.rerank.model', 'mxbai-rerank-base-v2', 'x', 'models'],
      ['rag.retrieval.default_top_k', 10, 12, 'retrieval'],
    ])
    expect(changesPerTab(c)).toEqual({ models: 2, retrieval: 2 })
  })
  it('an edit typed back to the saved value is not a change', () => {
    expect(diffChanges({ 'rag.retrieval.default_top_k': 10 }, state)).toEqual([])
  })
  it('ignores paths the server did not report', () => {
    expect(diffChanges({ 'rag.retrieval.default_top_k': 3, 'rag.asr.model': 'x' }, state).map((c) => c.path))
      .toEqual(['rag.retrieval.default_top_k'])
  })
  it('only embedding changes need the re-index warning', () => {
    expect(needsReindex(diffChanges({ 'rag.retrieval.default_top_k': 12 }, state))).toBe(false)
    expect(needsReindex(diffChanges({ 'rag.embedding.model': 'BAAI/bge-m3' }, state))).toBe(true)
  })
})

describe('presets', () => {
  it('stage into the pending set instead of being saved, overriding edits to the same field', () => {
    const d = stagePreset({ 'rag.retrieval.default_top_k': 7, 'rag.embedding.model': 'x' }, PRESETS.recall.patch)
    expect(d['rag.retrieval.default_top_k']).toBe(PRESETS.recall.patch['rag.retrieval.default_top_k'])
    expect(d['rag.embedding.model']).toBe('x')
  })
})

describe('showValue', () => {
  it('never echoes a secret', () => {
    expect(showValue('sk-live-123', true)).toBe('new key')
    expect(showValue('', true)).toBe('unset')
  })
  it('formats plain values', () => {
    expect(showValue(true)).toBe('on')
    expect(showValue(null)).toBe('—')
    expect(showValue('a'.repeat(60))).toHaveLength(48)
  })
})
