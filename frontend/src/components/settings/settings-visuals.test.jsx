import { describe, it, expect, vi } from 'vitest'
import { Children, isValidElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import PipelineStrip from './PipelineStrip'
import EffectDemo, { DEMO_PATHS } from './EffectDemo'
import InfoTip from './InfoTip'
import { pipelineStages } from '../../lib/settings-pipeline'

const saved = {
  'rag.parsing.pdf': 'auto', 'rag.parsing.vision.model': 'm', 'rag.parsing.vision.base_url': 'https://v/v1',
  'rag.asr.enabled': true, 'rag.asr.base_url': 'https://a/v1', 'rag.contextual_retrieval.enabled': true,
  'rag.rerank.enabled': true, 'rag.rerank.model': 'r', 'rag.rerank.score_threshold': 0.3,
  'rag.retrieval.hybrid_fusion': 'rrf', 'rag.retrieval.default_top_k': 5, 'rag.retrieval.default_similarity_cutoff': 0.4,
  'rag.retrieval.auto_merging.enabled': true, 'rag.retrieval.auto_merging.merge_threshold': 0.5,
  'rag.retrieval.expand_context_default': true, 'rag.retrieval.expand_context_neighbors': 1,
}
const get = (p) => saved[p]

// Every element in a rendered tree (no DOM needed).
function walk(node, out = []) {
  if (!isValidElement(node)) return out
  out.push(node)
  if (typeof node.type === 'function') walk(node.type(node.props), out)
  Children.forEach(node.props.children, (c) => walk(c, out))
  return out
}

describe('pipeline strip component', () => {
  it('SET-PIPE-101 clicking a stage opens its settings', () => {
    const onGo = vi.fn()
    const els = walk(<PipelineStrip stages={pipelineStages(get)} reduced={false} onGo={onGo} />)
    const rerank = els.find((e) => e.type === 'button' && /^Rerank:/.test(e.props['aria-label']))
    rerank.props.onClick()
    expect(onGo).toHaveBeenCalledWith('/settings/retrieval#sec-rag-rerank')
    const audio = els.find((e) => e.type === 'button' && e.props.className?.startsWith('sp-audio'))
    audio.props.onClick()
    expect(onGo).toHaveBeenLastCalledWith('/settings/speech#sec-rag-asr')
  })
  it('SET-PIPE-102 a skipped stage says so and the items hop over it', () => {
    const html = renderToStaticMarkup(<PipelineStrip stages={pipelineStages((p) => (p === 'rag.rerank.enabled' ? false : get(p)), new Set(['rag.rerank.enabled']))} reduced={false} onGo={() => {}} />)
    expect(html).toMatch(/aria-label="Rerank: skipped \(skipped\), pending change"/)
    expect(html).toMatch(/data-stage="rerank"><span class="sp-link"[^>]*><i[^>]*><\/i><\/span><span class="sp-hop" aria-hidden="true"><i><\/i>/)
  })
})

describe('reduced motion', () => {
  it('SET-MOT-001 the strip renders no moving items', () => {
    const stages = pipelineStages((p) => (p === 'rag.contextual_retrieval.enabled' ? false : get(p)))
    const moving = renderToStaticMarkup(<PipelineStrip stages={stages} reduced={false} onGo={() => {}} />)
    const still = renderToStaticMarkup(<PipelineStrip stages={stages} reduced onGo={() => {}} />)
    expect((moving.match(/<i/g) || []).length).toBe(8) // 7 links + 1 hop
    expect(still).not.toMatch(/<i/)
    expect(still).toMatch(/class="spipe still"/)
    expect(still).toMatch(/class="sp-hop"/) // the bypass path is still drawn
  })
  it('SET-MOT-002 every effect diagram marks itself still', () => {
    for (const path of DEMO_PATHS) {
      expect(renderToStaticMarkup(<EffectDemo path={path} get={get} reduced />)).toMatch(/^<div class="fx still"/)
      expect(renderToStaticMarkup(<EffectDemo path={path} get={get} reduced={false} />)).toMatch(/^<div class="fx"/)
    }
  })
})

describe('effect diagrams', () => {
  it('SET-FX-101 the nine required settings have a diagram with a caption; others none', () => {
    expect([...DEMO_PATHS].sort()).toEqual([
      'rag.contextual_retrieval.enabled', 'rag.parsing.pdf', 'rag.rerank.score_threshold',
      'rag.retrieval.auto_merging.merge_threshold', 'rag.retrieval.default_similarity_cutoff',
      'rag.retrieval.default_top_k', 'rag.retrieval.expand_context_neighbors', 'rag.retrieval.hybrid_fusion',
      'rag.retrieval.query_rewrite.threshold'])
    expect(renderToStaticMarkup(<EffectDemo path="rag.llm.model" get={get} />)).toBe('')
  })
  it('SET-FX-102 captions follow the value', () => {
    const cap = (path, edits = {}) => renderToStaticMarkup(<EffectDemo path={path} get={(p) => (p in edits ? edits[p] : get(p))} />)
    expect(cap('rag.retrieval.default_top_k')).toMatch(/5 results returned/)
    expect(cap('rag.retrieval.default_top_k', { 'rag.retrieval.default_top_k': 1 })).toMatch(/1 result returned/)
    expect(cap('rag.rerank.score_threshold', { 'rag.rerank.enabled': false })).toMatch(/Off: results keep retrieval order/)
    expect(cap('rag.retrieval.default_similarity_cutoff')).toMatch(/No effect: rrf/)
    expect(cap('rag.retrieval.default_similarity_cutoff', { 'rag.retrieval.hybrid_fusion': 'concat' })).toMatch(/5 of 8 sample vector hits kept at 0.4/)
    expect(cap('rag.parsing.pdf', { 'rag.parsing.pdf': 'text' })).toMatch(/Text layer/)
    expect(cap('rag.contextual_retrieval.enabled', { 'rag.contextual_retrieval.enabled': false })).toMatch(/indexed as they are/)
  })
  it('SET-FX-104 the query rewriting caption follows the switch, threshold and technique', () => {
    const cap = (edits = {}) => renderToStaticMarkup(<EffectDemo path="rag.retrieval.query_rewrite.threshold" get={(p) => (p in edits ? edits[p] : get(p))} />)
    expect(cap()).toMatch(/Off: every question is searched once, as asked/)
    const on = { 'rag.retrieval.query_rewrite.enabled': true, 'rag.retrieval.query_rewrite.technique': 'rewrite', 'rag.retrieval.query_rewrite.threshold': 0.95 }
    expect(cap(on)).toMatch(/Best match 0.62 &lt; 0.95: the vague question is rewritten \(rewrite\); the clear one is not/)
    expect(cap({ ...on, 'rag.retrieval.query_rewrite.threshold': 0.5 })).toMatch(/Neither sample scores below 0.5: no rewrite, no LLM call/)
  })
  it('SET-FX-103 the drawing is hidden from screen readers; the caption is not', () => {
    const html = renderToStaticMarkup(<EffectDemo path="rag.retrieval.default_top_k" get={get} />)
    expect(html).toMatch(/<div class="fx-draw" aria-hidden="true">/)
    expect(html).toMatch(/<div class="fx-cap">5 results returned per search<\/div>/)
  })
})

describe('(i) tooltip', () => {
  it('SET-TIP-001 is a labelled button described by a role=tooltip element', () => {
    const html = renderToStaticMarkup(<InfoTip label="About Top K" text="The longer story." />)
    const id = html.match(/aria-describedby="([^"]+)"/)[1]
    expect(html).toMatch(/<button type="button" class="itip-btn" aria-label="About Top K"/)
    expect(html).toContain(`<span role="tooltip" id="${id}" class="itip-body">The longer story.</span>`)
  })
  it('SET-TIP-002 renders nothing without details', () => {
    expect(renderToStaticMarkup(<InfoTip label="x" text={undefined} />)).toBe('')
  })
})

import ModelCard from './ModelCard'

describe('model card', () => {
  const props = { id: 'sec-rag-rerank', title: 'Reranker', status: 'ready', model: { text: 'mixedbread-ai/mxbai-rerank-base-v2', inherited: false }, where: 'score · http://rr', keyInfo: { cls: 'ok', text: '$RERANK_API_KEY' }, onToggle: () => {}, onTest: () => {} }
  const body = <span className="the-fields">fields</span>
  it('SET-CARD-101 closed: summary only, Edit ▾, no fields', () => {
    const html = renderToStaticMarkup(<ModelCard {...props}>{body}</ModelCard>)
    expect(html).toContain('mixedbread-ai/mxbai-rerank-base-v2')
    expect(html).toContain('$RERANK_API_KEY')
    expect(html).toMatch(/aria-expanded="false"[^>]*>Edit ▾/)
    expect(html).not.toContain('the-fields')
  })
  it('SET-CARD-102 open: the fields and the warning sit inside the card', () => {
    const html = renderToStaticMarkup(<ModelCard {...props} open warn="Re-index needed">{body}</ModelCard>)
    expect(html).toMatch(/aria-expanded="true"[^>]*>Edit ▴/)
    expect(html).toContain('the-fields')
    expect(html).toContain('Re-index needed')
  })
  it('SET-CARD-103 a card with pending changes is marked and stays open', () => {
    const html = renderToStaticMarkup(<ModelCard {...props} open={false} pending>{body}</ModelCard>)
    expect(html).toContain('the-fields')
    expect(html).toMatch(/class="mcard open pending"/)
    expect(html).toMatch(/<button type="button" class="btn-ghost sm" aria-expanded="true"[^>]*disabled=""/)
  })
  it('SET-CARD-104 read-only: no Test button', () => {
    const html = renderToStaticMarkup(<ModelCard {...props} readOnly>{body}</ModelCard>)
    expect(html).not.toMatch(/>Test</)
    expect(html).toMatch(/>Details ▾/)
  })
})
