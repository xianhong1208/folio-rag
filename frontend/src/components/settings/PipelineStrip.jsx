import { Upload, ScanText, Scissors, MessageSquareQuote, Layers, Search, ArrowDownUp, Sparkles } from 'lucide-react'
import { sectionAnchor } from '../../lib/settings-pipeline'

const ICON = { upload: Upload, parse: ScanText, chunk: Scissors, context: MessageSquareQuote, embed: Layers, search: Search, rerank: ArrowDownUp, answer: Sparkles }
const AUDIO = { on: 'audio · transcribed', off: 'audio · refused', need: 'audio · needs a model' }
const STATE = { on: 'on', alt: 'other path', off: 'skipped', need: 'needs a model' }

// upload → parse → chunk → context → embed → search → rerank → answer. Items move along the links;
// a skipped stage drops down and the items hop over it. With reduced motion nothing moves.
export default function PipelineStrip({ stages, reduced, onGo }) {
  return (
    <nav className={'spipe' + (reduced ? ' still' : '')} aria-label="Pipeline: open a stage's settings">
      <ol>
        {stages.map((s, i) => {
          const Icon = ICON[s.key]
          return (
            <li key={s.key} className={'sp-stage ' + s.state + (s.pending ? ' sp-pending' : '')} data-stage={s.key}>
              {i > 0 && <span className="sp-link" aria-hidden="true">{!reduced && <i style={{ '--d': i }} />}</span>}
              {s.state === 'off' && <span className="sp-hop" aria-hidden="true">{!reduced && <i />}</span>}
              <button type="button" className="sp-node" onClick={() => onGo(s.href)}
                aria-label={`${s.label}: ${s.note}${s.state !== 'on' ? ' (' + STATE[s.state] + ')' : ''}${s.pending ? ', pending change' : ''}`}>
                <span className="sp-orb"><Icon size={18} strokeWidth={1.6} /></span>
                <span className="sp-nm">{s.label}</span>
                <span className="sp-st">{s.note}</span>
                {s.pending && <span className="sp-pend">pending</span>}
              </button>
              {s.key === 'parse' && (
                <button type="button" className={'sp-audio ' + s.audio} onClick={() => onGo('/settings/speech#' + sectionAnchor('rag.asr'))}>
                  {AUDIO[s.audio]}
                </button>
              )}
            </li>
          )
        })}
      </ol>
    </nav>
  )
}
