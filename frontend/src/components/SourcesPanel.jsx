import { useCallback, useEffect, useState } from 'react'
import { FolderSync, RefreshCw, Trash2 } from 'lucide-react'
import { get, post, api } from '../services/api'
import { fmtNum, fmtTime } from '../lib/format'
import { isJobActive } from '../lib/jobs'
import { addSourceBody, lastRunLine, runProblems, sourcePill } from '../lib/sources'
import { useModal } from '../contexts/ModalContext'
import { useToast } from '../contexts/ToastContext'
import { useSession } from '../contexts/SessionContext'

// Folder sources (#21): where this folder syncs files from. Admins add server
// directories (under the roots in rag.sources.directory_roots); the folder's owner
// syncs and removes them. A removed source's files stay in the folder.
export default function SourcesPanel({ folderId, onChanged }) {
  const { confirm, form } = useModal()
  const toast = useToast()
  const { isAdmin } = useSession()
  const [sources, setSources] = useState(null)
  const [roots, setRoots] = useState(null)
  const [job, setJob] = useState(null) // { sourceId, job } while a sync runs

  const load = useCallback(async () => {
    try { const r = await get(`/api/admin/manage/folders/${folderId}/sources`); setSources(r.data) }
    catch { setSources([]) }
  }, [folderId])
  useEffect(() => { setSources(null); load() }, [load])
  useEffect(() => {
    if (!isAdmin) return
    get('/api/admin/manage/source-roots').then((r) => setRoots(r.data.directory_roots)).catch(() => setRoots([]))
  }, [isAdmin])

  // Follow a running sync until it ends, then refresh the sources and the file list.
  useEffect(() => {
    if (!job || !isJobActive(job.job)) return
    let alive = true
    const t = setTimeout(async () => {
      try {
        const r = await get(`/api/admin/manage/folders/${folderId}/jobs/${job.job.job_id}`)
        if (!alive) return
        setJob({ ...job, job: r.data })
        if (!isJobActive(r.data)) {
          load(); onChanged?.()
          toast(r.data.message || `Sync ${r.data.status}`, r.data.status === 'failed' ? 'bad' : 'ok')
        } else onChanged?.()
      } catch { if (alive) setJob({ ...job }) }
    }, 1500)
    return () => { alive = false; clearTimeout(t) }
  }, [job, folderId, load, onChanged, toast])

  const syncing = (id) => !!job && job.sourceId === id && isJobActive(job.job)

  const sync = async (src, confirmRemoval = false) => {
    try {
      const r = await post(`/api/admin/manage/folders/${folderId}/sources/${src.id}/sync`,
        confirmRemoval ? { confirm_removal: true } : {})
      setJob({ sourceId: src.id, job: r.data }); toast('Sync started', 'ok')
    } catch (e) { toast('Sync failed: ' + e.message, 'bad') }
  }

  const confirmRemoval = async (src) => {
    const r = src.last_result || {}
    const ok = await confirm({
      title: `Remove ${r.pending_removal} file(s)?`, action: 'Remove and sync', danger: true,
      note: `The last sync stopped: these files are gone from the directory and would be removed from the folder (${r.pending_removal} of ${r.tracked_files}). ${(r.would_remove || []).slice(0, 5).join(', ')}${(r.would_remove || []).length > 5 ? ', …' : ''}`,
    })
    if (ok) sync(src, true)
  }

  const add = async () => {
    const vals = await form({
      title: 'Add a server directory', action: 'Add',
      fields: [
        { id: 'path', label: 'Directory (absolute path)', placeholder: roots?.[0] ? roots[0] + '/…' : '/srv/docs', required: true },
        { id: 'include', label: 'Include (optional, comma-separated globs)', placeholder: '*.md, *.pdf' },
        { id: 'exclude', label: 'Exclude (optional, comma-separated globs)', placeholder: 'drafts/*' },
      ],
      note: `Allowed roots: ${(roots || []).join(', ')}. Files are imported on Sync now; a pattern without "/" matches the file name at any depth. Hidden files are skipped.`,
    })
    if (!vals) return
    try {
      await post(`/api/admin/manage/folders/${folderId}/sources`, addSourceBody(vals))
      toast('Source added — use Sync now to import its files', 'ok'); load()
    } catch (e) { toast('Could not add the source: ' + e.message, 'bad') }
  }

  const remove = async (src) => {
    const ok = await confirm({
      title: 'Remove this source?', action: 'Remove', danger: true,
      note: `${src.config.path} stops syncing. Its ${fmtNum(src.file_count)} file(s) stay in the folder as ordinary files; delete them from the file list if you no longer want them.`,
    })
    if (!ok) return
    try { await api('DELETE', `/api/admin/manage/folders/${folderId}/sources/${src.id}`); toast('Source removed', 'ok'); load() }
    catch (e) { toast('Remove failed: ' + e.message, 'bad') }
  }

  const list = sources || []
  if (sources != null && list.length === 0 && !isAdmin) return null
  const canAdd = isAdmin && roots && roots.length > 0
  return (
    <div className="card sources-card">
      <div className="card-head">
        <div className="icon"><FolderSync size={16} /></div>
        <div><h2>Sources</h2><div className="desc">Directories this folder syncs files from</div></div>
        <div className="grow" />
        {isAdmin && <button className="btn-ghost tip" onClick={add} disabled={!canAdd}
          data-tip={canAdd ? 'Sync a directory on the server into this folder' : 'No directory roots are configured (rag.sources.directory_roots)'}>+ Add directory</button>}
      </div>
      {sources == null ? <div className="sources-empty">loading…</div>
        : list.length === 0 ? <div className="sources-empty">No sources. {canAdd ? 'Add a directory to keep this folder in sync with it.' : 'Directory roots are set in rag.sources.directory_roots.'}</div>
          : <ul className="source-list">
            {list.map((s) => {
              const problems = runProblems(s)
              return (
                <li key={s.id} className="source-row">
                  <div className="source-main">
                    <div className="source-path mono">{s.config.path}</div>
                    {(s.config.include?.length > 0 || s.config.exclude?.length > 0) &&
                      <div className="sub">{s.config.include?.length ? 'include ' + s.config.include.join(', ') : ''}{s.config.include?.length && s.config.exclude?.length ? ' · ' : ''}{s.config.exclude?.length ? 'exclude ' + s.config.exclude.join(', ') : ''}</div>}
                    <div className="source-run">
                      {syncing(s.id)
                        ? <span className="pill run">{job.job.message || 'Syncing…'}</span>
                        : <><span className={'pill ' + sourcePill(s.last_status)}>{s.last_status ? s.last_status.replace(/_/g, ' ') : 'new'}</span>
                          <span className="source-line">{lastRunLine(s)}</span></>}
                    </div>
                    {problems.length > 0 && !syncing(s.id) && <ul className="source-problems">
                      {problems.slice(0, 5).map((p) => <li key={p}>{p}</li>)}
                      {problems.length > 5 && <li>… {problems.length - 5} more</li>}
                    </ul>}
                    {s.last_status === 'needs_confirmation' && !syncing(s.id) &&
                      <button className="btn-danger source-confirm" onClick={() => confirmRemoval(s)}>Review and remove</button>}
                  </div>
                  <div className="source-meta">
                    <div><span className="k">Files</span> {fmtNum(s.file_count)}</div>
                    <div><span className="k">Last sync</span> {fmtTime(s.last_run_at)}</div>
                  </div>
                  <div className="actions">
                    <button className="btn-ghost" onClick={() => sync(s)} disabled={syncing(s.id)}>
                      <RefreshCw size={13} style={{ animation: syncing(s.id) ? 'spin 1s linear infinite' : 'none' }} />{syncing(s.id) ? 'Syncing…' : 'Sync now'}
                    </button>
                    <button className="act-btn danger" title="Remove source" aria-label="Remove source" onClick={() => remove(s)}><Trash2 size={14} /></button>
                  </div>
                </li>
              )
            })}
          </ul>}
    </div>
  )
}
