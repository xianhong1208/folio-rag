import InfoTip from './InfoTip'

const STATUS_CLS = { set: 'run', 'not set': 'mute', 'inherits LLM': 'run', off: 'mute', reachable: 'ok', unreachable: 'bad' }

// One model on the Models tab: a summary that is always shown, and the model's fields inside the
// card when it is open. A card with pending changes stays open.
export default function ModelCard({ id, title, desc, more, status, model, where, keyInfo, warn, pending, open, onToggle, onTest, probe, readOnly, children }) {
  const isOpen = !!(open || pending)
  const bodyId = id + '-body'
  return (
    <section id={id} className={'mcard' + (isOpen ? ' open' : '') + (pending ? ' pending' : '')}>
      <div className="mc-head">
        <h3 className="mc-title">{title}</h3>
        <InfoTip text={more} label={'About ' + title} />
        <span className={'mc-status ' + (STATUS_CLS[status] || 'mute')}>{status}</span>
        {pending && <span className="pend" title="Changed here, not applied yet">pending</span>}
      </div>
      <div className={'mc-model' + (model.inherited ? ' inherited' : '')}>{model.text}</div>
      {where && <div className="mc-where">{where}</div>}
      <div className="mc-foot">
        {keyInfo && <span className={'mc-key ' + keyInfo.cls}>{keyInfo.text}</span>}
        <div className="grow" />
        {!readOnly && onTest && <button type="button" className="btn-ghost sm" onClick={onTest}>Test</button>}
        <button type="button" className="btn-ghost sm" aria-expanded={isOpen} aria-controls={bodyId} disabled={pending}
          title={pending ? 'Has pending changes: stays open until you apply or discard them' : undefined}
          onClick={onToggle}>{readOnly ? 'Details' : 'Edit'} {isOpen ? '▴' : '▾'}</button>
      </div>
      {probe && probe.text && <div className={'probe-result mc-probe ' + probe.cls}>{probe.text}</div>}
      {isOpen && (
        <div id={bodyId} className="mc-body">
          {desc && <p className="mc-desc">{desc}</p>}
          {warn && <div className="warnnote"><span>⚠</span><span>{warn}</span></div>}
          <div className="mc-form">{children}</div>
        </div>
      )}
    </section>
  )
}
