import { useEffect, useState, useCallback, useMemo } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { Layers, Sparkles, List, ArrowDownUp, Mic, SlidersHorizontal, ScanText } from 'lucide-react'
import { get, post, api } from '../services/api'
import { fmtNum } from '../lib/format'
import { META, FIELDS, PRESETS, normalizeValue, keyIndicator, runsLabel, probeText } from '../lib/settings-config'
import { useModal } from '../contexts/ModalContext'
import { useToast } from '../contexts/ToastContext'
import { useSession } from '../contexts/SessionContext'
import PageCap from '../components/PageCap'
import { TABS, OVERRIDE_SECTIONS, tabFromParam, fieldsOn, diffChanges, changesPerTab, stagePreset, needsReindex, showValue } from '../lib/settings-changes'
import { pipelineStages, missingModel, sectionAnchor, fieldAnchor } from '../lib/settings-pipeline'
import PipelineStrip from '../components/settings/PipelineStrip'
import EffectDemo from '../components/settings/EffectDemo'
import InfoTip from '../components/settings/InfoTip'
import { useReducedMotion } from '../components/settings/motion'

const ICON = { layers: Layers, spark: Sparkles, list: List, sort: ArrowDownUp, mic: Mic, sliders: SlidersHorizontal, scan: ScanText }

function Field({ path, f, value, entry, onChange, disabled, pending, get, reduced }) {
  const wide = f.type === 'textarea'
  const isBool = f.type === 'bool'
  const overridden = entry?.overridden
  const setV = (v) => onChange(path, normalizeValue(f, v))
  const key = f.type === 'secret' ? keyIndicator(entry) : null
  const need = get ? missingModel(path, get) : null

  return (
    <div id={fieldAnchor(path)} className={'field' + (wide ? ' wide' : '') + (pending ? ' pending' : '')}>
      <div className="f-head">
        <label htmlFor={isBool ? undefined : path}>{f.label}</label>
        <InfoTip text={f.more} label={'About ' + f.label} />
        <div className="grow" />
        {key && <span className={'pill ' + key.cls} title="API keys are never shown; only whether one is set and which environment variable it comes from">{key.text}</span>}
        {pending && <span className="pend" title="Changed here, not applied yet">pending</span>}
        {overridden && <span className="ovr" title="Differs from the config files">Overridden</span>}
        {isBool && (
          <label className="toggle"><input type="checkbox" aria-label={f.label} checked={!!value} disabled={disabled} onChange={(e) => setV(e.target.checked)} /><span /></label>
        )}
      </div>
      {f.hint && <div className="hint">{f.hint}</div>}
      {need && <Link className="needs-model" to={need.href}>Needs a model → {need.label}</Link>}
      {isBool ? null
        : f.type === 'select' ? (
          <select id={path} value={value ?? ''} disabled={disabled} onChange={(e) => setV(e.target.value)}>
            {f.options.map((o) => <option key={o} value={o}>{o}</option>)}
          </select>
        ) : f.type === 'textarea' ? (
          <textarea id={path} value={value ?? ''} disabled={disabled} onChange={(e) => setV(e.target.value)} />
        ) : f.type === 'secret' ? (
          <input id={path} type="password" autoComplete="off" placeholder={'A ${ENV_VAR} from config/models.yaml, or type the key'} value={value === '•••' ? '' : (value ?? '')} disabled={disabled} onChange={(e) => setV(e.target.value)} />
        ) : f.range ? (
          <div className="slider-wrap">
            <input id={path} type="range" min={f.range[0]} max={f.range[1]} step={f.step || 0.05} disabled={disabled}
              value={value ?? f.range[0]}
              style={{ '--fill': (((value ?? f.range[0]) - f.range[0]) / (f.range[1] - f.range[0]) * 100) + '%' }}
              onChange={(e) => setV(parseFloat(e.target.value))} />
            <input type="number" aria-label={f.label + ' (number)'} step={f.step || 0.05} value={value ?? ''} disabled={disabled} onChange={(e) => setV(e.target.value === '' ? null : parseFloat(e.target.value))} />
          </div>
        ) : (
          <input id={path} type={f.type === 'number' ? 'number' : 'text'} value={value ?? ''} disabled={disabled}
            onChange={(e) => setV(f.type === 'number' ? (e.target.value === '' ? null : Number(e.target.value)) : e.target.value)} />
        )}
      {get && <EffectDemo path={path} get={get} reduced={reduced} />}
    </div>
  )
}

function RolesPanel({ view, readOnly, probes, onProbe }) {
  if (!view || !view.roles || !view.roles.length) return null
  const usage = view.usage || {}
  return (
    <section className="set-block" id="model-roles">
      <div className="sec">Model roles <span className="r">profile {view.profile} · keys are never shown, only whether one is set</span></div>
      <div className="role-grid">
        {view.roles.map((r) => {
          const runs = runsLabel(r)
          const key = r.runs === 'endpoint' ? keyIndicator({ is_set: r.key_set, env: r.key_env }) : null
          const pr = probeText(probes[r.role])
          return (
            <div className="role" key={r.role}>
              <div className="role-head">
                <span className="name">{r.label}</span>
                <span className={'pill ' + runs.cls}>{runs.text}</span>
              </div>
              <div className="val" title={r.summary || r.base_url || ''}>{r.runs === 'off' ? (r.role === 'vision' ? 'PDFs: text layer · images refused' : '—') : `${r.provider || '—'} · ${r.model || '—'}`}</div>
              {r.runs === 'endpoint' && <div className="sub" title={r.base_url || ''}>{r.base_url || 'provider default endpoint'}</div>}
              {r.inherits && r.runs !== 'off' && <div className="sub">inherits the LLM section</div>}
              <div className="role-foot">
                {key && <span className={'pill ' + key.cls}>{key.text}</span>}
                <div className="grow" />
                {!readOnly && r.runs !== 'off' && <button className="btn-ghost sm" onClick={() => onProbe(r.role)}>Test</button>}
              </div>
              {pr.text && <div className={'probe-result ' + pr.cls}>{pr.text}</div>}
            </div>
          )
        })}
      </div>
      {(usage.vision_pages || usage.prefix_tokens) ? (
        <div className="set-foot"><span className="probe-result">Today (UTC): {fmtNum(usage.vision_pages || 0)} vision-model page(s) · {fmtNum(usage.prefix_tokens || 0)} estimated prefix token(s) against daily caps</span></div>
      ) : null}
    </section>
  )
}

export default function SettingsPage() {
  const { confirm } = useModal()
  const toast = useToast()
  const { isAdmin } = useSession()
  const readOnly = !isAdmin
  const [state, setState] = useState(null) // path -> {value, overridden, is_set, env}
  const [view, setView] = useState(null) // {profile, roles, usage}
  const [roleProbe, setRoleProbe] = useState({}) // role -> probe result
  const [dirty, setDirty] = useState({}) // path -> pending value, across every tab
  const [applying, setApplying] = useState(false)
  const [review, setReview] = useState(false)
  const [probe, setProbe] = useState({}) // sec -> {cls,text}

  const reduced = useReducedMotion()
  const loc = useLocation()
  const navigate = useNavigate()
  const param = loc.pathname.split('/').filter(Boolean)[1]
  const tabKey = tabFromParam(param)
  const tab = TABS.find((t) => t.key === tabKey)
  // Old /settings/<section> links (and bare /settings) settle on their tab's URL.
  useEffect(() => { if (param !== tabKey) navigate('/settings/' + tabKey, { replace: true }) }, [param, tabKey, navigate])

  const loadSettings = useCallback(async () => {
    const r = await get('/api/admin/settings')
    const m = {}
    for (const s of r.data.settings) m[s.path] = s
    setState(m)
    setView({ profile: r.data.profile, roles: r.data.roles || [], usage: r.data.usage || {} })
  }, [])
  useEffect(() => { loadSettings().catch(() => {}) }, [loadSettings])

  // /settings/<tab>#<anchor> (a pipeline stage, a "needs a model" link) scrolls to that section
  // or field once it is on the page, and marks it briefly.
  useEffect(() => {
    if (!state || !loc.hash) return undefined
    const el = document.getElementById(decodeURIComponent(loc.hash.slice(1)))
    if (!el) return undefined
    el.scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'start' })
    el.classList.add('flash')
    const t = setTimeout(() => el.classList.remove('flash'), 1600)
    return () => { clearTimeout(t); el.classList.remove('flash') }
  }, [state, loc.hash, loc.key, tabKey, reduced])

  const changes = useMemo(() => diffChanges(dirty, state), [dirty, state])
  const perTab = changesPerTab(changes)
  const pendingPaths = new Set(changes.map((c) => c.path))

  // Leaving the page with unapplied changes asks first (tab switches keep them).
  useEffect(() => {
    if (!changes.length) return
    const onBefore = (e) => { e.preventDefault(); e.returnValue = '' }
    window.addEventListener('beforeunload', onBefore)
    return () => window.removeEventListener('beforeunload', onBefore)
  }, [changes.length])

  const onChange = (path, v) => setDirty((d) => ({ ...d, [path]: v }))
  const valOf = (p) => (p in dirty ? dirty[p] : state?.[p]?.value)

  const discard = () => { setDirty({}); setReview(false) }

  const apply = async () => {
    if (!changes.length) return
    if (needsReindex(changes)) {
      let impact = 'Existing vectors become incompatible with the new model and must be rebuilt.'
      try {
        const o = (await get('/api/admin/overview')).data
        impact = `${fmtNum(o.index.indexed_files)} indexed file(s) across ${fmtNum(o.folders)} folder(s) will need re-indexing to use the new embedding settings.`
      } catch { /* ignore */ }
      const ok = await confirm({ title: `Apply ${changes.length} change(s)?`, danger: true, action: 'Apply', note: impact + ' New uploads use the new settings immediately.' })
      if (!ok) return
    }
    const patch = Object.fromEntries(changes.map((c) => [c.path, c.to]))
    setApplying(true)
    try {
      const r = await api('PUT', '/api/admin/settings', { settings: patch })
      setDirty({})
      setReview(false)
      await loadSettings()
      const warns = (r.data && r.data.warnings) || []
      // A cleared key matters more than any other note: show it first.
      const note = warns.find((w) => w.includes(' was cleared')) || warns[0]
      toast(warns.length ? 'Applied — note: ' + note : `Applied ${changes.length} change(s)`, warns.length ? 'warn' : 'ok')
    } catch (e) { toast('Apply failed: ' + e.message, 'bad') }
    setApplying(false)
  }

  // A preset only fills the form; it is reviewed and applied like any other change.
  const usePreset = (key) => {
    setDirty((d) => stagePreset(d, PRESETS[key].patch))
    toast(`"${PRESETS[key].label}" staged — review and apply below`, 'ok')
  }

  // Per-role probe: one minimal real request with the *saved* settings (the key stays on the server).
  const runProbe = async (role) => {
    setRoleProbe((p) => ({ ...p, [role]: { status: 'unset', detail: 'Testing…' } }))
    try {
      const r = await post('/api/admin/probe/' + role, {})
      setRoleProbe((p) => ({ ...p, [role]: r.data }))
      return r.data
    } catch (e) {
      const res = { status: 'down', detail: e.message }
      setRoleProbe((p) => ({ ...p, [role]: res }))
      return res
    }
  }

  const testConn = async (sec) => {
    const pendingHere = changes.some((c) => c.section === sec)
    setProbe((p) => ({ ...p, [sec]: { cls: '', text: 'Testing…' } }))
    const res = probeText(await runProbe(META[sec].probe))
    setProbe((p) => ({ ...p, [sec]: pendingHere ? { ...res, text: res.text + ' (tests the applied settings — apply to test your edits)' } : res }))
  }

  const block = (sec) => {
    const meta = META[sec]
    const paths = fieldsOn(tabKey, sec).filter((p) => p in state)
    if (!paths.length) return null
    const Icon = ICON[meta.icon] || SlidersHorizontal
    const pr = probe[sec]
    const onModels = tabKey === 'models'
    return (
      <section key={sec} id={sectionAnchor(sec)} className={'set-block' + (meta.warn && onModels ? ' warnband' : '')}>
        <div className="sec"><Icon size={12} className="sec-ico" />{(onModels && meta.modelTitle) || meta.title} <span className="r">{meta.desc}<InfoTip text={meta.more} label={'About ' + meta.title} /></span></div>
        {meta.warn && onModels && <div className="warnnote"><span>⚠</span><span>{meta.warn}</span></div>}
        <div className="fields">
          {paths.map((p) => (
            <Field key={p} path={p} f={FIELDS[p]} value={valOf(p)} entry={state[p]} onChange={onChange} disabled={readOnly} pending={pendingPaths.has(p)} get={valOf} reduced={reduced} />
          ))}
        </div>
        {meta.probe && onModels && !readOnly && (
          <div className="set-foot">
            <button className="btn-ghost sm" onClick={() => testConn(sec)}>Test connection</button>
            {pr && <span className={'probe-result ' + pr.cls}>{pr.text}</span>}
          </div>
        )}
      </section>
    )
  }

  const overridesPending = changes.some((c) => OVERRIDE_SECTIONS.includes(c.section))
  const stages = tabKey === 'models' ? null : pipelineStages(valOf, pendingPaths)

  return (
    <div id="view-settings" className={changes.length ? 'has-savebar' : undefined}>
      <PageCap title="Settings" query={tab.query} />
      <nav className="subtabs" role="tablist" aria-label="Settings">
        {TABS.map((t) => (
          <button key={t.key} role="tab" aria-selected={t.key === tabKey} className={'subtab' + (t.key === tabKey ? ' active' : '')}
            onClick={() => navigate('/settings/' + t.key)}>
            {t.label}{perTab[t.key] ? <span className="tab-dot" title={`${perTab[t.key]} pending change(s)`}>{perTab[t.key]}</span> : null}
          </button>
        ))}
      </nav>
      {readOnly && (
        <div className="ro-note" role="note">
          <span>🔒</span>
          <span>Read-only. Your token can view these settings but not change them — changing settings (and testing connections) needs a token with the <code>rag:admin</code> scope.</span>
        </div>
      )}
      {tabKey === 'models' && (
        <p className="set-notes">
          Edits wait in the bar at the bottom until you <b>Apply</b> them.
          <InfoTip label="How settings work" text={'Applied edits survive restarts. "Overridden" marks a value that differs from the config files (config/*.yaml). Give a key as ${ENV_VAR} to keep it out of the database (required under the cloud profile): only a variable that config/models.yaml uses as a model key, for the same server it uses it with. Otherwise type the key. Moving a model to another server (another scheme, host or port in its base URL) clears its key: enter the key for the new server in the same change.'} />
        </p>
      )}
      {stages && <PipelineStrip stages={stages} reduced={reduced} onGo={(href) => navigate(href)} />}
      {tabKey === 'models' && <RolesPanel view={view} readOnly={readOnly} probes={roleProbe} onProbe={runProbe} />}
      {tabKey === 'retrieval' && (
        <div className="preset-bar">
          <span className="preset-label">start from</span>
          {Object.entries(PRESETS).map(([k, p]) => (
            <button key={k} className="preset-btn" disabled={readOnly} title={readOnly ? 'Needs rag:admin' : 'Fills the form; nothing is saved until you apply'} onClick={() => usePreset(k)}><b>{p.label}</b><span>{p.sub}</span></button>
          ))}
        </div>
      )}

      {state == null ? <div className="sec">loading…</div> : (
        <>
          {tab.sections.map((sec) => (OVERRIDE_SECTIONS.includes(sec) ? (
            <details key={sec} className="overrides" open={overridesPending || undefined}>
              <summary><span className="sec">Contextual-prefix override <span className="r">optional · a small, fast model is enough · empty fields inherit the LLM above</span></span></summary>
              {block(sec)}
            </details>
          ) : block(sec)))}
        </>
      )}

      {changes.length > 0 && (
        <div className="savebar" role="region" aria-label="Pending changes">
          {review && (
            <div className="savebar-review">
              {changes.map((c) => (
                <div key={c.path} className="chg">
                  <button className="chg-tab" onClick={() => navigate('/settings/' + c.tab)}>{c.tab}</button>
                  <span className="chg-name" title={c.path}>{c.label}</span>
                  <span className="chg-from">{showValue(c.from, c.secret)}</span>
                  <span className="chg-arrow">→</span>
                  <span className="chg-to">{showValue(c.to, c.secret)}</span>
                  <button className="chg-undo" title="Undo this change" aria-label={'Undo ' + c.label}
                    onClick={() => setDirty((d) => { const n = { ...d }; delete n[c.path]; return n })}>undo</button>
                </div>
              ))}
            </div>
          )}
          <div className="savebar-row">
            <span className="savebar-count"><span className="cursor blink">&#9613;</span> {changes.length} pending change{changes.length > 1 ? 's' : ''}</span>
            <span className="savebar-peek">{changes.slice(0, 2).map((c) => `${c.label.split(' · ').pop()} ${showValue(c.from, c.secret)}→${showValue(c.to, c.secret)}`).join(' · ')}{changes.length > 2 ? ' …' : ''}</span>
            <div className="grow" />
            <button className="btn-ghost sm" onClick={() => setReview((r) => !r)} aria-expanded={review}>{review ? 'Hide' : 'Review'}</button>
            <button className="btn-ghost sm" onClick={discard}>Discard</button>
            <button className="btn-cyber sm" disabled={applying} onClick={apply}>{applying ? 'Applying…' : 'Apply'}</button>
          </div>
        </div>
      )}
    </div>
  )
}
