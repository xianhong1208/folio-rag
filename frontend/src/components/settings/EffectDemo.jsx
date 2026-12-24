import { topKEffect, cutoffEffect, rerankEffect, mergeEffect, neighborEffect, fusionEffect, rewriteEffect, pdfPath, FUSION_DENSE, FUSION_SPARSE } from '../../lib/settings-pipeline'

// Small diagrams of what a setting does to sample data, following the value on the page (pending
// edits included). The drawing is decorative (aria-hidden); the caption says the same in words.
// With reduced motion each diagram shows its end state and nothing moves.

const pct = (v) => Math.round(v * 100) / 100

function TopK({ get }) {
  const e = topKEffect(get('rag.retrieval.default_top_k'))
  return {
    key: e.lit,
    caption: `${e.lit + e.more} result${e.lit + e.more === 1 ? '' : 's'} returned per search`,
    body: (
      <div className="fx-cards">
        {Array.from({ length: e.total }, (_, i) => <span key={i} className={'fx-card' + (i < e.lit ? ' lit' : '')} style={{ '--i': i }} />)}
        {e.more > 0 && <span className="fx-more">+{e.more}</span>}
      </div>
    ),
  }
}

function Cutoff({ get }) {
  const e = cutoffEffect(get('rag.retrieval.default_similarity_cutoff'), get('rag.retrieval.hybrid_fusion'))
  const kept = e.hits.filter((h) => h.kept).length
  return {
    key: e.cutoff + (e.active ? 'a' : 'i'),
    caption: e.active ? `${kept} of ${e.hits.length} sample vector hits kept at ${pct(e.cutoff)}` : 'No effect: rrf fusion combines hits by rank, not score',
    body: (
      <div className={'fx-axis' + (e.active ? '' : ' idle')}>
        <span className="fx-axis-line" />
        {e.hits.map((h) => <span key={h.score} className={'fx-dot' + (h.kept ? '' : ' out')} style={{ left: h.score * 100 + '%' }} />)}
        <span className="fx-cut" style={{ left: e.cutoff * 100 + '%' }} />
      </div>
    ),
  }
}

function Rerank({ get }) {
  const e = rerankEffect(get('rag.rerank.enabled'), get('rag.rerank.score_threshold'))
  const dropped = e.items.filter((i) => i.dropped).length
  return {
    key: (e.enabled ? 'on' : 'off') + e.threshold,
    caption: e.enabled ? `Re-sorted by score; ${dropped} of ${e.items.length} below ${pct(e.threshold)} dropped` : 'Off: results keep retrieval order',
    body: (
      <div className={'fx-rr' + (e.enabled ? ' on' : '')}>
        {e.items.map((it) => (
          <span key={it.id} className={'fx-rcard' + (it.dropped ? ' drop' : '')} style={{ '--from': it.from, '--to': it.to }}>
            <b>{it.id}</b><small>{it.score.toFixed(2)}</small>
          </span>
        ))}
      </div>
    ),
  }
}

function Merge({ get }) {
  const e = mergeEffect(get('rag.retrieval.auto_merging.enabled'), get('rag.retrieval.auto_merging.merge_threshold'))
  const merged = e.parents.filter((p) => p.merged).map((p) => p.id)
  return {
    key: (e.enabled ? 'on' : 'off') + e.threshold,
    caption: !e.enabled ? 'Off: matching chunks come back one by one'
      : merged.length ? `${merged.join(', ')} returned whole (3 of 4 chunks ≥ ${pct(e.threshold)})` : `No parent reaches ${pct(e.threshold)}; chunks come back one by one`,
    body: (
      <div className="fx-merge">
        {e.parents.map((p) => (
          <span key={p.id} className={'fx-parent' + (p.merged ? ' merged' : '')}>
            <span className="fx-pid">{p.id}</span>
            {Array.from({ length: p.leaves }, (_, i) => <span key={i} className={'fx-leaf' + (i < p.hits ? ' hit' : '')} />)}
          </span>
        ))}
      </div>
    ),
  }
}

function Neighbors({ get }) {
  const on = get('rag.retrieval.expand_context_default')
  const n = get('rag.retrieval.expand_context_neighbors')
  const e = neighborEffect(on, n)
  const added = e.chunks.filter((c) => c.added).length
  return {
    key: (on ? 'on' : 'off') + n,
    caption: on ? `Each hit comes back with ${added} neighbouring chunk${added === 1 ? '' : 's'}` : 'Off by default: hits come back alone (a search can still ask)',
    body: (
      <div className="fx-strip">
        {e.chunks.map((c) => <span key={c.i} className={'fx-chunk' + (c.hit ? ' hit' : c.added ? ' add' : '')} style={{ '--dist': Math.abs(c.i - e.hit) }} />)}
      </div>
    ),
  }
}

function Fusion({ get }) {
  const e = fusionEffect(get('rag.retrieval.hybrid_fusion'))
  return {
    key: e.mode,
    caption: e.mode === 'rrf' ? 'rrf: hits found by both lists rise to the top' : 'concat: vector hits first, then keyword-only hits',
    body: (
      <div className="fx-fuse">
        <span className="fx-row"><em>vector</em>{FUSION_DENSE.map((id) => <span key={id} className="fx-chip dense">{id}</span>)}</span>
        <span className="fx-row"><em>keyword</em>{FUSION_SPARSE.map((id) => <span key={id} className="fx-chip sparse">{id}</span>)}</span>
        <span className="fx-row out"><em>result</em>{e.order.map((o, i) => <span key={o.id} className={'fx-chip ' + o.src} style={{ '--i': i }}>{o.id}</span>)}</span>
      </div>
    ),
  }
}

function Contextual({ get }) {
  const on = !!get('rag.contextual_retrieval.enabled')
  const prefix = 'From "Leave policy", on carrying days over:'
  return {
    key: on ? 'on' : 'off',
    caption: on ? 'Each chunk is indexed with a one-line context prefix' : 'Off: chunks are indexed as they are',
    body: (
      <div className={'fx-ctx' + (on ? ' on' : '')}>
        {on && <span className="fx-prefix" style={{ '--chars': prefix.length }}>{prefix}</span>}
        <span className="fx-ctext">Unused days move to the next year, up to five.</span>
      </div>
    ),
  }
}

function Pdf({ get }) {
  const p = pdfPath(get)
  return {
    key: p,
    caption: p === 'vision' ? 'The vision model reads every page: text, tables and figures'
      : p === 'text' ? 'Text layer: the words come through; tables lose their grid, figures are lost'
        : 'Vision is chosen but no vision model is set',
    body: (
      <div className={'fx-page ' + p}>
        <span className="fx-pg">
          <span className="fx-ln" /><span className="fx-ln short" />
          <span className="fx-tbl" /><span className="fx-fig" />
          <span className="fx-ln" />
          {p === 'vision' && <span className="fx-scan" />}
        </span>
        <span className="fx-arrow">→</span>
        <span className="fx-out">
          <span className="fx-ln" /><span className="fx-ln short" />
          <span className={'fx-tbl' + (p === 'vision' ? '' : ' lost')} /><span className={'fx-fig' + (p === 'vision' ? '' : ' lost')} />
        </span>
      </div>
    ),
  }
}

function Rewrite({ get }) {
  const e = rewriteEffect(get('rag.retrieval.query_rewrite.enabled'), get('rag.retrieval.query_rewrite.technique'), get('rag.retrieval.query_rewrite.threshold'))
  const fired = e.samples.filter((s) => s.fires)
  return {
    key: (e.enabled ? 'on' : 'off') + e.threshold + e.technique,
    caption: !e.enabled ? 'Off: every question is searched once, as asked'
      : fired.length === 0 ? `Neither sample scores below ${pct(e.threshold)}: no rewrite, no LLM call`
        : fired.length === e.samples.length ? `Both samples score below ${pct(e.threshold)}: both are rewritten (${e.technique})`
          : `Best match ${fired[0].score.toFixed(2)} < ${pct(e.threshold)}: the vague question is rewritten (${e.technique}); the clear one is not`,
    body: (
      <div className={'fx-rw' + (e.enabled ? ' on' : '')}>
        {e.samples.map((s, i) => (
          <span key={s.id} className={'fx-rwrow' + (s.fires ? ' fires' : '')} style={{ '--i': i }}>
            <span className="fx-rwq">{s.q}</span>
            <span className="fx-rwbar"><span className="fx-rwfill" style={{ width: s.score * 100 + '%' }} /><span className="fx-rwcut" style={{ left: e.threshold * 100 + '%' }} /></span>
            <span className="fx-rwout">{s.fires ? <><b>LLM</b> → search again</> : 'done'}</span>
          </span>
        ))}
      </div>
    ),
  }
}

const DEMOS = {
  'rag.retrieval.default_top_k': TopK,
  'rag.retrieval.default_similarity_cutoff': Cutoff,
  'rag.rerank.score_threshold': Rerank,
  'rag.retrieval.auto_merging.merge_threshold': Merge,
  'rag.retrieval.expand_context_neighbors': Neighbors,
  'rag.retrieval.hybrid_fusion': Fusion,
  'rag.contextual_retrieval.enabled': Contextual,
  'rag.parsing.pdf': Pdf,
  'rag.retrieval.query_rewrite.threshold': Rewrite,
}

export const DEMO_PATHS = Object.keys(DEMOS)

export default function EffectDemo({ path, get, reduced }) {
  const make = DEMOS[path]
  if (!make) return null
  const d = make({ get })
  return (
    <div className={'fx' + (reduced ? ' still' : '')} data-fx={path}>
      {/* A new key restarts the animation when the value changes. */}
      <div key={String(d.key)} className="fx-draw" aria-hidden="true">{d.body}</div>
      <div className="fx-cap">{d.caption}</div>
    </div>
  )
}
