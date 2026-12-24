import { describe, it, expect } from 'vitest'
import {
  pipelineStages, stageHref, STAGE_KEYS, missingModel, pdfPath, audioPath,
  topKEffect, cutoffEffect, rerankEffect, mergeEffect, neighborEffect, fusionEffect, rewriteEffect,
} from './settings-pipeline'
import { tabFromParam } from './settings-changes'

// Values as the page has them: saved values with pending edits on top.
const saved = {
  'rag.parsing.pdf': 'auto',
  'rag.parsing.vision.model': 'qwen3-vl-8b',
  'rag.parsing.vision.base_url': 'https://vision.example/v1',
  'rag.asr.enabled': true,
  'rag.asr.base_url': 'https://asr.example/v1',
  'rag.contextual_retrieval.enabled': true,
  'rag.rerank.enabled': true,
  'rag.rerank.model': 'mxbai-rerank-base-v2',
  'rag.retrieval.hybrid_fusion': 'rrf',
  'rag.llm.model': 'gpt-oss-120b',
}
const values = (edits = {}) => (p) => (p in edits ? edits[p] : saved[p])
const stage = (stages, key) => stages.find((s) => s.key === key)

describe('pipeline strip', () => {
  it('SET-PIPE-001 shows the eight stages in pipeline order', () => {
    expect(STAGE_KEYS).toEqual(['upload', 'parse', 'chunk', 'context', 'embed', 'search', 'rerank', 'answer'])
    expect(pipelineStages(values()).every((s) => s.state === 'on')).toBe(true)
  })
  it('SET-PIPE-002 a stage click opens its tab at its section', () => {
    expect(stageHref('rerank')).toBe('/settings/retrieval#sec-rag-rerank')
    expect(stageHref('context')).toBe('/settings/indexing#sec-rag-contextual_retrieval')
    expect(stageHref('parse')).toBe('/settings/indexing#sec-rag-parsing')
    expect(stageHref('embed')).toBe('/settings/models#sec-rag-embedding')
    expect(stageHref('answer')).toBe('/settings/models#sec-rag-llm')
    for (const k of STAGE_KEYS) {
      const tab = stageHref(k).split('/')[2].split('#')[0]
      expect(tabFromParam(tab)).toBe(tab) // every stage lands on a real tab
    }
  })
  it('SET-PIPE-003 switched-off stages are skipped and follow pending values', () => {
    const s = pipelineStages(values({ 'rag.contextual_retrieval.enabled': false, 'rag.rerank.enabled': false }),
      new Set(['rag.contextual_retrieval.enabled', 'rag.rerank.enabled']))
    expect(stage(s, 'context')).toMatchObject({ state: 'off', pending: true })
    expect(stage(s, 'rerank')).toMatchObject({ state: 'off', pending: true })
    expect(stage(s, 'search')).toMatchObject({ state: 'on', pending: false })
  })
  it('SET-PIPE-004 without a vision model PDFs take the text layer; ASR off refuses audio', () => {
    const s = pipelineStages(values({ 'rag.parsing.vision.model': '', 'rag.asr.enabled': false }))
    expect(stage(s, 'parse')).toMatchObject({ state: 'alt', note: 'text layer', audio: 'off' })
    // pdf: text never sends PDFs to the model, even with one set
    expect(pdfPath(values({ 'rag.parsing.pdf': 'text' }))).toBe('text')
    // the vision model needs an endpoint too (src/config/roles.py vision_model)
    expect(pdfPath(values({ 'rag.parsing.vision.base_url': null }))).toBe('text')
  })
  it('SET-PIPE-005 the search stage names the fusion in effect', () => {
    expect(stage(pipelineStages(values({ 'rag.retrieval.hybrid_fusion': 'concat' })), 'search').note).toBe('hybrid · concat')
  })
  it('SET-PIPE-006 the search stage says when query rewriting is on, following pending values', () => {
    expect(stage(pipelineStages(values({ 'rag.retrieval.query_rewrite.enabled': true })), 'search').note).toBe('hybrid · rrf · rewrite')
    const pending = stage(pipelineStages(values(), new Set(['rag.retrieval.query_rewrite.enabled'])), 'search')
    expect(pending.pending).toBe(true)
  })
})

describe('needs a model', () => {
  it('SET-NEED-001 a switch that is on without its model links to that model on the Models tab', () => {
    const get = values({ 'rag.rerank.model': '', 'rag.parsing.pdf': 'vision', 'rag.parsing.vision.model': null, 'rag.asr.base_url': ' ' })
    expect(missingModel('rag.rerank.enabled', get)).toEqual({ href: '/settings/models#sec-rag-rerank', label: 'Reranker model' })
    expect(missingModel('rag.parsing.pdf', get)).toEqual({ href: '/settings/models#sec-rag-parsing', label: 'Vision model' })
    expect(missingModel('rag.asr.enabled', get)).toEqual({ href: '/settings/models#sec-rag-asr', label: 'Speech-to-text model' })
    const s = pipelineStages(get)
    expect(stage(s, 'rerank').state).toBe('need')
    expect(stage(s, 'parse')).toMatchObject({ state: 'need', audio: 'need' })
  })
  it('SET-NEED-003 query rewriting that is on needs the reranker and the LLM', () => {
    const on = { 'rag.retrieval.query_rewrite.enabled': true }
    expect(missingModel('rag.retrieval.query_rewrite.enabled', values({ ...on, 'rag.rerank.enabled': false }))).toEqual({ href: '/settings/models#sec-rag-rerank', label: 'Reranker model' })
    expect(missingModel('rag.retrieval.query_rewrite.enabled', values({ ...on, 'rag.llm.model': '' }))).toEqual({ href: '/settings/models#sec-rag-llm', label: 'LLM' })
    expect(missingModel('rag.retrieval.query_rewrite.enabled', values(on))).toBeNull()
    expect(missingModel('rag.retrieval.query_rewrite.enabled', values({ 'rag.llm.model': '' }))).toBeNull() // off: nothing needed
  })
  it('SET-NEED-002 nothing is missing when the model is set or the switch is off', () => {
    expect(missingModel('rag.rerank.enabled', values())).toBeNull()
    expect(missingModel('rag.rerank.enabled', values({ 'rag.rerank.enabled': false, 'rag.rerank.model': '' }))).toBeNull()
    expect(missingModel('rag.parsing.pdf', values({ 'rag.parsing.vision.model': '' }))).toBeNull() // auto falls back to the text layer
    expect(audioPath(values({ 'rag.asr.enabled': false, 'rag.asr.base_url': '' }))).toBe('off')
  })
})

describe('effect diagrams', () => {
  it('SET-FX-001 Top K lights that many result cards', () => {
    expect(topKEffect(5)).toEqual({ lit: 5, total: 12, more: 0 })
    expect(topKEffect(20)).toEqual({ lit: 12, total: 12, more: 8 })
    expect(topKEffect(null).lit).toBe(0)
  })
  it('SET-FX-002 the similarity cutoff drops vector hits only under concat fusion', () => {
    const c = cutoffEffect(0.5, 'concat')
    expect(c.hits.filter((h) => h.kept).map((h) => h.score)).toEqual([0.82, 0.71, 0.64, 0.52])
    expect(cutoffEffect(0.5, 'rrf').hits.every((h) => h.kept)).toBe(true)
    expect(cutoffEffect(0.5, 'rrf').active).toBe(false)
  })
  it('SET-FX-003 the reranker re-sorts by score and drops results below the threshold', () => {
    const r = rerankEffect(true, 0.3)
    const final = [...r.items].sort((a, b) => a.to - b.to)
    expect(final.map((i) => i.id)).toEqual(['B', 'D', 'F', 'A', 'C', 'E'])
    expect(r.items.filter((i) => i.dropped).map((i) => i.id)).toEqual(['C', 'E'])
    const off = rerankEffect(false, 0.3)
    expect(off.items.every((i) => i.from === i.to && !i.dropped)).toBe(true)
  })
  it('SET-FX-004 auto-merging returns the parent when enough of its chunks match', () => {
    expect(mergeEffect(true, 0.5).parents.map((p) => p.merged)).toEqual([true, false])
    expect(mergeEffect(true, 0.8).parents.map((p) => p.merged)).toEqual([false, false])
    // one matching chunk never merges, however low the threshold (MIN_MERGE_HITS = 2)
    expect(mergeEffect(true, 0.1).parents.map((p) => p.merged)).toEqual([true, false])
    expect(mergeEffect(false, 0.1).parents.some((p) => p.merged)).toBe(false)
  })
  it('SET-FX-005 expanding neighbours adds N chunks on each side of the hit', () => {
    expect(neighborEffect(true, 2).chunks.filter((c) => c.added).map((c) => c.i)).toEqual([2, 3, 5, 6])
    expect(neighborEffect(true, 9).chunks.filter((c) => c.added).length).toBe(8) // clipped to the section
    expect(neighborEffect(false, 2).chunks.some((c) => c.added)).toBe(false)
  })
  it('SET-FX-006 rrf ranks by 1/(60 + rank) summed over both lists; concat puts vector hits first', () => {
    // A: 1/61 + 1/64, C: 1/63 + 1/61, B: 1/62, E: 1/62, F: 1/63, D: 1/64
    expect(fusionEffect('rrf').order.map((o) => o.id)).toEqual(['C', 'A', 'B', 'E', 'F', 'D'])
    expect(fusionEffect('concat').order.map((o) => o.id)).toEqual(['A', 'B', 'C', 'D', 'E', 'F'])
    expect(fusionEffect('rrf').order.find((o) => o.id === 'C').src).toBe('both')
  })
  it('SET-FX-007 query rewriting fires only for a search whose best score is below the threshold', () => {
    const fires = (on, t) => rewriteEffect(on, 'translate', t).samples.filter((x) => x.fires).map((x) => x.id)
    expect(fires(true, 0.95)).toEqual(['vague'])
    expect(fires(true, 0.62)).toEqual([]) // at the threshold is not weak
    expect(fires(true, 1)).toEqual(['clear', 'vague'])
    expect(fires(false, 1)).toEqual([])
  })
})
