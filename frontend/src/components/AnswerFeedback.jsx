import { useState } from 'react'
import { ThumbsDown, ThumbsUp, X } from 'lucide-react'
import { put } from '../services/api'
import { REASONS, feedbackPath, ratingBody } from '../lib/feedback'

// Thumbs up / down under a generated answer (#20). A thumbs down is saved at once and
// then asks why (quick choices + an optional sentence); closing the question keeps
// the thumbs down without a reason. Rating again changes the same rating.
export default function AnswerFeedback({ fid, answerId, shown }) {
  const [rating, setRating] = useState(null)
  const [asking, setAsking] = useState(false)
  const [reason, setReason] = useState(null)
  const [comment, setComment] = useState('')
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState('')
  const [err, setErr] = useState('')

  const send = async (r, why = null, text = '') => {
    setBusy(true); setErr('')
    try {
      await put(feedbackPath(fid, answerId), ratingBody(shown, r, why, text))
      setRating(r)
      return true
    } catch (e) {
      setErr(e.message)
      return false
    } finally { setBusy(false) }
  }

  const up = async () => {
    setAsking(false)
    if (await send(1)) setNote('Thanks — marked as helpful')
  }
  const down = async () => {
    if (rating === -1) { setAsking(true); return }
    if (await send(-1)) { setNote(''); setReason(null); setComment(''); setAsking(true) }
  }
  const submit = async (e) => {
    e.preventDefault()
    if (await send(-1, reason, comment)) { setAsking(false); setNote('Thanks — this helps improve answers') }
  }

  return (
    <div className="afb">
      <div className="afb-row">
        <span className="afb-q">Was this answer helpful?</span>
        <button type="button" className={'afb-btn' + (rating === 1 ? ' on up' : '')} aria-pressed={rating === 1}
          aria-label="Helpful" title="Helpful" disabled={busy} onClick={up}><ThumbsUp size={14} /></button>
        <button type="button" className={'afb-btn' + (rating === -1 ? ' on down' : '')} aria-pressed={rating === -1}
          aria-label="Not helpful" title="Not helpful" disabled={busy} onClick={down}><ThumbsDown size={14} /></button>
        {note ? <span className="afb-note" role="status">{note}</span> : null}
        {err ? <span className="afb-err" role="alert">{err}</span> : null}
      </div>
      {asking && (
        <form className="afb-pop" role="dialog" aria-label="What was wrong?" onSubmit={submit}
          onKeyDown={(e) => e.key === 'Escape' && setAsking(false)}>
          <div className="afb-pop-head">
            <span>What was wrong? <span className="afb-opt">(optional)</span></span>
            <button type="button" className="afb-x" aria-label="Close" onClick={() => setAsking(false)}><X size={14} /></button>
          </div>
          <div className="afb-reasons" role="radiogroup" aria-label="Reason">
            {REASONS.map(([code, label]) => (
              <button type="button" key={code} role="radio" aria-checked={reason === code}
                className={'afb-reason' + (reason === code ? ' on' : '')}
                onClick={() => setReason(reason === code ? null : code)}>{label}</button>
            ))}
          </div>
          <input className="afb-text" maxLength={1000} placeholder="Tell us more (optional)"
            value={comment} onChange={(e) => setComment(e.target.value)} aria-label="Comment" />
          <div className="afb-actions">
            <button type="button" className="btn-ghost" onClick={() => setAsking(false)}>Skip</button>
            <button type="submit" className="btn-cyber" disabled={busy || (!reason && !comment.trim())}>Send</button>
          </div>
        </form>
      )}
    </div>
  )
}
