
"""Read-only aggregate queries for the admin console (cross-table reads; never writes).

Backs the Control Center data views: overview KPIs, per-folder index status,
file-level status, and the index job list. Each view is a single aggregate/join
query to avoid N+1.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import and_, func, or_

from db.db import File, FileIndex, Folder, IndexJob, Session
from src.domain.rag.chunk_identity import (
    CHUNK_PIPELINE_VERSION,
    configured_embedding,
    reindex_reason,
)
from src.domain.rag.doc_meta import stored_metadata, stored_tags
from src.log import get_db_logger

log = get_db_logger()

# Any non-terminal status counts as "in progress" (matches IndexingJobManager's state machine)
_JOB_ACTIVE = ("pending", "running", "queued")
# FileIndex statuses that need attention (and a Retry) in the console: a failed parse,
# a file the server restart interrupted, or one the user cancelled.
_FILE_NEEDS_RETRY = ("failed", "interrupted", "cancelled")

def _file_needs_reindex(current):
    """SQL form of chunk_identity.reindex_recommended(): indexed by an older chunking
    pipeline (NULL = indexed before versions were recorded), or by an embedding model
    or dimension other than ``current`` (model, dimension); an unrecorded (NULL) model
    or dimension flags nothing. Keep the two in step."""
    model, dim = current
    stale = [FileIndex.pipeline_version.is_(None),
             FileIndex.pipeline_version != CHUNK_PIPELINE_VERSION]
    if model:
        stale.append(and_(FileIndex.embedding_model.isnot(None),
                          FileIndex.embedding_model != model))
    if dim:
        stale.append(and_(FileIndex.embedding_dimension.isnot(None),
                          FileIndex.embedding_dimension != int(dim)))
    return and_(FileIndex.status == "indexed", or_(*stale))


def _ensure_bound() -> None:
    """Ensure the Session is bound — the admin API may be hit before any other DB call."""
    from db.db import get_engine
    get_engine()


def _filter_to_owner(q, folder_id_col, owner: Optional[str]):
    """Restrict a query to folders bound to ``owner`` (None = every folder)."""
    if owner is None:
        return q
    from sqlalchemy import select
    return q.filter(folder_id_col.in_(select(Folder.id).where(Folder.user_token == owner)))


def overview(owner: Optional[str] = None) -> Dict[str, Any]:
    """Overview KPIs: folder/file/index/job statistics.

    ``owner`` limits every count to the folders bound to that owner key (a console
    session's ``sub:<sub>``); None covers the whole server.
    """
    _ensure_bound()
    with Session() as s:
        folders = _filter_to_owner(s.query(func.count(Folder.id)), Folder.id, owner).scalar() or 0
        files, total_size = _filter_to_owner(s.query(
            func.count(File.id), func.coalesce(func.sum(File.file_size), 0)
        ), File.folder_id, owner).one()
        idx_rows = _filter_to_owner(s.query(
            FileIndex.status, func.count(FileIndex.id), func.coalesce(func.sum(FileIndex.num_chunks), 0)
        ), FileIndex.folder_id, owner).group_by(FileIndex.status).all()
        by_status = {r[0]: {"files": r[1], "chunks": int(r[2])} for r in idx_rows}
        job_rows = _filter_to_owner(s.query(IndexJob.status, func.count(IndexJob.job_id)),
                          IndexJob.folder_id, owner).group_by(IndexJob.status).all()
        jobs_by_status = {r[0]: r[1] for r in job_rows}
        running = _filter_to_owner(s.query(IndexJob), IndexJob.folder_id, owner) \
            .filter(IndexJob.status.in_(_JOB_ACTIVE)) \
            .order_by(IndexJob.last_updated_at.desc()).limit(5).all()
    indexed = by_status.get("indexed", {"files": 0, "chunks": 0})
    failed = {"files": sum(by_status.get(k, {"files": 0})["files"] for k in _FILE_NEEDS_RETRY)}
    return {
        "folders": folders,
        "files": files,
        "total_size_bytes": int(total_size or 0),
        "index": {
            "indexed_files": indexed["files"],
            "failed_files": failed["files"],
            "unindexed_files": max(files - sum(v["files"] for v in by_status.values()), 0),
            "total_chunks": sum(v["chunks"] for v in by_status.values()),
        },
        "jobs": {
            "by_status": jobs_by_status,
            "active": [_job_dict(j) for j in running],
        },
    }


def folders_with_index_stats(owner: Optional[str] = None) -> List[Dict[str, Any]]:
    """Folders plus their index summaries (single join query, no N+1).

    ``reindex_recommended_files`` counts the folder's indexed files made by an older
    chunking pipeline or another embedding model — the per-folder total of the
    per-file ``reindex_recommended`` flag, computed in SQL.

    ``owner`` limits the list to folders bound to that owner key; None lists all.
    """
    _ensure_bound()
    needs_reindex = _file_needs_reindex(configured_embedding())
    with Session() as s:
        idx = s.query(
            FileIndex.folder_id.label("fid"),
            func.count(FileIndex.id).filter(FileIndex.status == "indexed").label("indexed"),
            func.count(FileIndex.id).filter(FileIndex.status.in_(_FILE_NEEDS_RETRY)).label("failed"),
            func.count(FileIndex.id).filter(needs_reindex).label("stale"),
            func.coalesce(func.sum(FileIndex.num_chunks), 0).label("chunks"),
            func.max(FileIndex.indexed_at).label("last_indexed"),
        ).group_by(FileIndex.folder_id).subquery()
        q = s.query(Folder, idx.c.indexed, idx.c.failed, idx.c.stale, idx.c.chunks,
                    idx.c.last_indexed) \
            .outerjoin(idx, Folder.id == idx.c.fid)
        if owner is not None:
            q = q.filter(Folder.user_token == owner)
        rows = q.order_by(Folder.updated_at.desc()).all()
        out = []
        for f, indexed, failed_n, stale_n, chunks, last_indexed in rows:
            out.append({
                "id": f.id,
                "name": f.name,
                "description": f.description,
                "file_count": f.file_count or 0,
                "total_size_bytes": int(f.total_size or 0),
                "indexed_files": indexed or 0,
                "failed_files": failed_n or 0,
                # Indexed by an older chunking pipeline or another embedding model:
                # a re-index is recommended
                "reindex_recommended_files": stale_n or 0,
                "chunks": int(chunks or 0),
                "vector_table": f"data_{f.id}_{f.vector_table_uuid}",
                "token_prefix": (f.user_token or "")[:8] + "…" if f.user_token else None,
                "created_at": _iso(f.created_at),
                "last_indexed_at": _iso(last_indexed),
            })
        return out


def files_with_index_status(folder_id: int) -> List[Dict[str, Any]]:
    """File list for a single folder plus index status (left join FileIndex)."""
    _ensure_bound()
    current = configured_embedding()
    with Session() as s:
        rows = s.query(File, FileIndex).outerjoin(
            FileIndex, File.id == FileIndex.file_id
        ).filter(File.folder_id == folder_id) \
         .order_by(File.upload_time.desc()).all()
        out = []
        for f, ix in rows:
            err = (ix.error_message or "") if ix else ""
            reason = reindex_reason(
                ix.status, getattr(ix, "pipeline_version", None), ix.embedding_model,
                getattr(ix, "embedding_dimension", None), current) if ix else None
            out.append({
                "id": str(f.id),
                "name": f.file_name,
                "size_bytes": int(f.file_size or 0),
                "mime": f.mime_type,
                "uploaded_at": _iso(f.upload_time),
                "description": f.description,
                "tags": stored_tags(f.tags),
                "metadata": stored_metadata(getattr(f, "doc_metadata", None)),
                "status": (ix.status if ix else "unindexed"),
                "chunks": (ix.num_chunks or 0) if ix else 0,
                "embedding_model": ix.embedding_model if ix else None,
                "embedding_dimension": getattr(ix, "embedding_dimension", None) if ix else None,
                "indexed_at": _iso(ix.indexed_at) if ix else None,
                # Truncate the error message to 300 chars (full message stays in the DB; keep the list view lean)
                "error": (err[:300] + ("…" if len(err) > 300 else "")) or None,
                # Indexed with a caveat (e.g. pages that could not be parsed)
                "warning": (getattr(ix, "index_warning", None) or None) if ix else None,
                "pipeline_version": getattr(ix, "pipeline_version", None) if ix else None,
                "reindex_recommended": reason is not None,
                # "embedding" (another embedding model / dimension) or "pipeline"
                "reindex_reason": reason,
            })
        return out


def recent_jobs(limit: int = 20, owner: Optional[str] = None,
                viewer: Optional[str] = None) -> List[Dict[str, Any]]:
    """Recent index jobs (including folder name), ordered by last update.

    ``owner`` limits the list to jobs on folders bound to that owner key (None = all).
    Each row carries ``owned``: whether ``viewer`` owns the job's folder (always true
    when ``viewer`` is None), so the console only offers actions it can perform.
    """
    _ensure_bound()
    with Session() as s:
        q = s.query(IndexJob, Folder.name, Folder.user_token).outerjoin(
            Folder, IndexJob.folder_id == Folder.id)
        if owner is not None:
            q = q.filter(Folder.user_token == owner)
        rows = q.order_by(IndexJob.last_updated_at.desc()).limit(limit).all()
        return [{**_job_dict(j), "folder_name": name,
                 "owned": viewer is None or (bool(tok) and tok == viewer)}
                for j, name, tok in rows]


def indexing_trend(days: int = 7, owner: Optional[str] = None) -> List[Dict[str, Any]]:
    """Daily count of files indexed over the last N days (for the sparkline; by FileIndex.indexed_at)."""
    _ensure_bound()
    from sqlalchemy import func as _f
    from datetime import datetime, timedelta, timezone
    since = datetime.now(timezone.utc) - timedelta(days=days - 1)
    with Session() as s:
        rows = _filter_to_owner(s.query(
            _f.date(FileIndex.indexed_at).label("d"), _f.count(FileIndex.id)
        ), FileIndex.folder_id, owner) \
         .filter(FileIndex.status == "indexed", FileIndex.indexed_at >= since) \
         .group_by("d").all()
    by_day = {str(r[0]): r[1] for r in rows}
    out = []
    for i in range(days):
        day = (since + timedelta(days=i)).date().isoformat()
        out.append({"date": day, "count": by_day.get(day, 0)})
    return out


def chunks_for_file(folder_id: int, file_id: str, limit: int = 500) -> Dict[str, Any]:
    """List the leaf chunks of a file (ordered by chunk_index; lets users inspect what the index looks like).

    Reads the folder's physical pgvector table directly. file_id is passed as a bind
    param to prevent injection; the table name is composed from folder_id and the
    server-side vector_table_uuid (not user input). A missing table (not indexed)
    returns an empty list rather than raising.
    """
    found = leaf_chunks(folder_id, file_id, limit)
    if found is None:
        return {"chunks": [], "total": 0, "file_name": None}
    chunks = [{k: v for k, v in c.items() if k != "node_id"} for c in found["chunks"]]
    return {"chunks": chunks, "total": len(chunks), "file_name": found["file_name"]}


def leaf_chunks(folder_id: int, file_id: str, limit: int = 500) -> Optional[Dict[str, Any]]:
    """``{"file_name", "file_path", "chunks"}`` for a file of the folder (chunks carry their
    ``node_id``), or None when the folder or the file in it does not exist."""
    _ensure_bound()
    from sqlalchemy import text
    from db.db import get_engine
    with Session() as s:
        folder = s.get(Folder, folder_id)
        if folder is None:
            return None
        table = f"data_{folder_id}_{folder.vector_table_uuid}"
        # The file must belong to this folder (no reading another folder's file name).
        found = s.query(File.file_name, File.file_path).filter(
            File.id == file_id, File.folder_id == folder_id).first()
        if found is None:
            return None
        file_name, file_path = found
    out: Dict[str, Any] = {"file_name": file_name, "file_path": file_path, "chunks": []}
    try:
        with get_engine().connect() as conn:
            rows = conn.execute(text(
                f'SELECT text, metadata_, node_id FROM "{table}" '
                "WHERE metadata_->>'file_id' = :fid "
                "AND COALESCE(metadata_->>'node_role', 'leaf') = 'leaf' "
                "ORDER BY (metadata_->>'chunk_index')::int NULLS LAST "
                "LIMIT :lim"),
                {"fid": str(file_id), "lim": limit},
            ).fetchall()
    except Exception as e:
        log.warning(f"chunks_for_file: table {table} unavailable: {e}")
        return out
    for txt, meta, node_id in rows:
        meta = meta or {}
        out["chunks"].append({
            "index": meta.get("chunk_index"),
            "node_id": node_id,
            "text": txt or "",
            "chars": len(txt or ""),
            "headings": meta.get("headings"),
            "page": meta.get("page_no"),
            "content_type": meta.get("content_type"),
            # LLM-written situating sentence: retrieval aid, not document text (shown apart)
            "context": meta.get("context_prefix"),
            # Set when a person edited the chunk in the console (chunk_edit).
            "edited_at": meta.get("edited_at"),
            "edited_by": meta.get("edited_by"),
        })
    return out


def system_resources() -> Dict[str, Any]:
    """DB size / total vector-table size / disk usage (overview resource card). All best-effort."""
    _ensure_bound()
    from sqlalchemy import text
    from db.db import get_engine
    out = {"db_size_bytes": None, "vector_bytes": None, "vector_tables": 0,
           "disk_used_bytes": None, "disk_total_bytes": None}
    try:
        with get_engine().connect() as conn:
            out["db_size_bytes"] = conn.execute(
                text("SELECT pg_database_size(current_database())")).scalar()
            # One round trip for every vector table (was one query per table).
            # to_regclass yields NULL (skipped by SUM) for a table dropped meanwhile.
            count, total = conn.execute(text(
                "SELECT count(*), COALESCE(SUM(pg_total_relation_size("
                "to_regclass(format('%I.%I', schemaname, tablename)))), 0) "
                "FROM pg_tables WHERE tablename LIKE 'data\\_%'")).one()
            out["vector_tables"] = int(count)
            out["vector_bytes"] = int(total)
    except Exception as e:
        log.warning(f"system_resources db size failed: {e}")
    try:
        import shutil
        du = shutil.disk_usage(".")
        out["disk_used_bytes"] = du.used
        out["disk_total_bytes"] = du.total
    except Exception:
        pass
    return out


def _job_dict(j: IndexJob) -> Dict[str, Any]:
    return {
        "job_id": str(j.job_id),
        "folder_id": j.folder_id,
        "status": j.status,
        "kind": getattr(j, "kind", None) or "index",
        "total_files": j.total_files or 0,
        "processed_files": j.processed_files or 0,
        "current_file_name": j.current_file_name,
        "last_file_status": j.last_file_status,
        "message": j.message,
        "error": (j.error or "")[:300] or None,
        "started_at": j.started_at,
        "completed_at": j.completed_at,
        "last_updated_at": j.last_updated_at,
    }


def _iso(dt) -> Optional[str]:
    return dt.isoformat() if dt is not None else None
