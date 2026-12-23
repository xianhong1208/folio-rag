import { describe, it, expect } from 'vitest'
import { sectionOf, META, FIELDS, PRESETS } from './settings-config'

describe('sectionOf', () => {
  it('maps a field path to its longest matching section', () => {
    expect(sectionOf('rag.embedding.model')).toBe('rag.embedding')
    expect(sectionOf('rag.rerank.score_threshold')).toBe('rag.rerank')
  })
  it('prefers the longest prefix for nested paths', () => {
    // 'rag.retrieval' must win even though the path nests deeper.
    expect(sectionOf('rag.retrieval.auto_merging.enabled')).toBe('rag.retrieval')
  })
  it('falls back to the parent path when no section matches', () => {
    expect(sectionOf('foo.bar.baz')).toBe('foo.bar')
  })
})

describe('settings model integrity', () => {
  it('every field resolves to a defined section', () => {
    for (const path of Object.keys(FIELDS)) {
      expect(Object.keys(META)).toContain(sectionOf(path))
    }
  })
  it('every preset patch only targets known fields', () => {
    for (const preset of Object.values(PRESETS)) {
      for (const path of Object.keys(preset.patch)) {
        expect(FIELDS).toHaveProperty(path)
      }
    }
  })
})

import { normalizeValue, keyIndicator, runsLabel, probeText, parsingLabel } from './settings-config'

describe('per-role settings', () => {
  it('every probing section names a backend role', () => {
    const roles = ['embedding', 'llm', 'contextual_llm', 'rerank', 'vision', 'asr']
    for (const meta of Object.values(META)) if (meta.probe) expect(roles).toContain(meta.probe)
  })
  it('has no removed LLM roles, and says a small model is enough for contextual prefixes', () => {
    for (const path of [...Object.keys(META), ...Object.keys(FIELDS)]) {
      expect(path.startsWith('rag.answer_llm')).toBe(false)
      expect(path.startsWith('rag.eval_llm')).toBe(false)
    }
    // The sentence plus its (i) details (#93 moved the long text into a tooltip).
    const said = (m) => [m.desc, m.more].join(' ')
    expect(said(META['rag.contextual_llm'])).toMatch(/one short sentence/)
    expect(said(META['rag.contextual_llm'])).toMatch(/small, fast model/)
  })
  it('offers no in-process speech-to-text, and the Chinese script choice', () => {
    expect(FIELDS).not.toHaveProperty('rag.asr.provider')
    expect(JSON.stringify(FIELDS)).not.toMatch(/fireredasr|docling-whisper/)
    expect(FIELDS['rag.asr.chinese_conversion'].options).toEqual(['s2twp', 'none'])
  })
  it('offers no in-process PDF / image parsing (1.5)', () => {
    expect(FIELDS).not.toHaveProperty('rag.parsing.images')
    expect(FIELDS['rag.parsing.pdf'].options).toEqual(['auto', 'vision', 'text'])
    expect(FIELDS['rag.parsing.pdf'].nullable).toBeFalsy()
    expect(JSON.stringify({ ...META, ...FIELDS })).not.toMatch(/docling|"local"|"cloud"/)
    expect(Object.keys(FIELDS).some((p) => p.startsWith('rag.docling'))).toBe(false)
    expect([META['rag.parsing'].desc, META['rag.parsing'].more].join(' ')).toMatch(/text layer/)
  })
  it('every api_key field is a secret input', () => {
    for (const [path, f] of Object.entries(FIELDS)) if (path.endsWith('.api_key')) expect(f.type).toBe('secret')
  })
  it('empty nullable values mean unset (inherit / follow the profile)', () => {
    expect(normalizeValue(FIELDS['rag.contextual_llm.model'], '')).toBeNull()
    expect(normalizeValue(FIELDS['rag.retrieval.segmenter'] || { nullable: true }, '')).toBeNull()
    expect(normalizeValue(FIELDS['rag.llm.model'], '')).toBe('')
    expect(normalizeValue(undefined, 'x')).toBe('x')
  })
})

describe('keyIndicator', () => {
  it('never shows a key, only where it comes from', () => {
    expect(keyIndicator(undefined)).toEqual({ cls: 'mute', text: 'Not set' })
    expect(keyIndicator({ is_set: false })).toEqual({ cls: 'mute', text: 'Not set' })
    expect(keyIndicator({ is_set: true, env: 'OPENAI_API_KEY' })).toEqual({ cls: 'ok', text: 'Set · from $OPENAI_API_KEY' })
    expect(keyIndicator({ is_set: true, env: null, value: 'sk-x' }).text).toBe('Set · literal value')
  })
})

describe('runsLabel / probeText', () => {
  it('labels where a role runs', () => {
    expect(runsLabel({ runs: 'off' }).text).toBe('Off')
    expect(runsLabel({ runs: 'in-process' }).text).toBe('In-process')
    expect(runsLabel({ runs: 'endpoint' }).text).toBe('Endpoint')
    expect(runsLabel(null).text).toBe('Off')
  })
  it('renders probe results', () => {
    expect(probeText(null)).toEqual({ cls: '', text: '' })
    expect(probeText({ status: 'ok', detail: '1024-dim vector', latency_ms: 42 })).toEqual({ cls: 'ok', text: '✓ 1024-dim vector · 42 ms' })
    expect(probeText({ status: 'local', detail: 'Local weights found' }).cls).toBe('ok')
    expect(probeText({ status: 'disabled', detail: 'Disabled in settings' })).toEqual({ cls: '', text: 'Disabled in settings' })
    expect(probeText({ status: 'down', detail: 'HTTP 401', latency_ms: null })).toEqual({ cls: 'bad', text: '✗ HTTP 401' })
  })
})

describe('parsing mode in effect', () => {
  it('names the vision model, or says text layer only', () => {
    expect(parsingLabel(null)).toMatchObject({ text: 'Text layer only', state: 'unset' })
    expect(parsingLabel({ pdf: 'text', images: 'refused', model: null }).text).toBe('Text layer only')
    expect(parsingLabel({ pdf: 'vision', images: 'vision', model: 'qwen3-vl-8b', summary: 's' }))
      .toEqual({ text: 'qwen3-vl-8b · PDFs + images', state: 'ready', title: 's' })
    expect(parsingLabel({ pdf: 'text', images: 'vision', model: 'qwen3-vl-8b' }).text).toBe('qwen3-vl-8b · images (PDFs: text layer)')
  })
  it('the vision role without a model reads as text layer only, not off', () => {
    expect(runsLabel({ role: 'vision', runs: 'off' })).toEqual({ cls: 'mute', text: 'Text layer only' })
    expect(runsLabel({ role: 'rerank', runs: 'off' }).text).toBe('Off')
  })
})
