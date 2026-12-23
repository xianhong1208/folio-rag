import { Suspense, lazy } from 'react'
import { FileText } from 'lucide-react'

// The PDF viewer is a separate chunk with pdf.js in it, fetched the first time a
// viewer opens (#19).
const PdfViewer = lazy(() => import('./PdfViewer'))

// The page chip of a PDF source, as a button that opens the viewer there.
export function PdfChip({ target, onOpen }) {
  const label = target.page != null ? `p.${target.page}` : 'PDF'
  return (
    <button type="button" className="pdf-chip" onClick={() => onOpen(target)}
      title={target.page != null ? `Open the PDF at page ${target.page}, passage marked` : 'Open the PDF, passage marked'}>
      <FileText size={11} aria-hidden="true" />{label}
    </button>
  )
}

export function PdfModal({ target, onClose }) {
  if (!target) return null
  return (
    <Suspense fallback={<div className="modal-scrim"><div className="pdf-loading">Loading the PDF viewer…</div></div>}>
      <PdfViewer target={target} onClose={onClose} />
    </Suspense>
  )
}
