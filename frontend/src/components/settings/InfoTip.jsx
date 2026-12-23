import { useId } from 'react'

// An (i) button that shows longer details on hover and keyboard focus. The text stays in the DOM
// so screen readers get it through aria-describedby; Escape hides it (WCAG 1.4.13).
export default function InfoTip({ text, label }) {
  const id = useId()
  if (!text) return null
  return (
    <span className="itip">
      <button type="button" className="itip-btn" aria-label={label} aria-describedby={id}
        onKeyDown={(e) => { if (e.key === 'Escape') e.currentTarget.blur() }}>i</button>
      <span role="tooltip" id={id} className="itip-body">{text}</span>
    </span>
  )
}
