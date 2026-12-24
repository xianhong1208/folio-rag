"""FolderSources / SourceItems persistence (#21).

Every write that changes a file a source made carries the source's id in its WHERE
clause (``Files.source_id = :source``), so a sync cannot rewrite or delete an upload
or another source's file even when its own bookkeeping is wrong.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import func

from .db import File, FolderSource, Session, SourceItem


def _iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt is not None else None


def _source_dict(src: FolderSource, file_count: int = 0) -> Dict[str, Any]:
    return {"id": src.id, "folder_id": src.folder_id, "kind": src.kind,
            "config": dict(src.config or {}), "created_by": src.created_by,
            "created_at": _iso(src.created_at), "last_run_at": _iso(src.last_run_at),
            "last_status": src.last_status, "last_result": src.last_result,
            "file_count": file_count}


def create_source(*, folder_id: int, kind: str, config: Dict[str, Any],
                  created_by: Optional[str]) -> Dict[str, Any]:
    with Session() as s:
        src = FolderSource(folder_id=folder_id, kind=kind, config=config, created_by=created_by,
                           created_at=datetime.now(timezone.utc))
        s.add(src)
        s.commit()
        s.refresh(src)
        return _source_dict(src)


def list_sources(folder_id: int) -> List[Dict[str, Any]]:
    with Session() as s:
        counts = dict(s.query(File.source_id, func.count(File.id))
                      .filter(File.folder_id == folder_id, File.source_id.isnot(None))
                      .group_by(File.source_id).all())
        rows = (s.query(FolderSource).filter(FolderSource.folder_id == folder_id)
                .order_by(FolderSource.id).all())
        return [_source_dict(r, counts.get(r.id, 0)) for r in rows]


def get_source(source_id: int, folder_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
    with Session() as s:
        q = s.query(FolderSource).filter(FolderSource.id == source_id)
        if folder_id is not None:
            q = q.filter(FolderSource.folder_id == folder_id)
        row = q.first()
        if row is None:
            return None
        n = s.query(func.count(File.id)).filter(File.source_id == row.id).scalar() or 0
        return _source_dict(row, n)


def delete_source(source_id: int, folder_id: int) -> bool:
    """Remove a source; its files stay in the folder as plain files.

    The foreign keys do the rest: Files.source_id is SET NULL, SourceItems CASCADE.
    """
    with Session() as s:
        row = (s.query(FolderSource)
               .filter(FolderSource.id == source_id, FolderSource.folder_id == folder_id).first())
        if row is None:
            return False
        s.delete(row)
        s.commit()
        return True


def load_state(source_id: int, folder_id: int):
    """``(stored, taken_names)`` for src.domain.sources.plan.plan_sync."""
    from src.domain.sources.plan import StoredItem
    with Session() as s:
        rows = (s.query(SourceItem, File.source_id)
                .outerjoin(File, File.id == SourceItem.file_id)
                .filter(SourceItem.source_id == source_id).all())
        stored = {r.item_key: StoredItem(key=r.item_key,
                                         file_id=str(r.file_id) if r.file_id else None,
                                         version=r.version, miss_count=r.miss_count or 0,
                                         file_source_id=fsid)
                  for r, fsid in rows}
        names = {n: sid for n, sid in
                 s.query(File.file_name, File.source_id).filter(File.folder_id == folder_id).all()}
        return stored, names


def _upsert_item(s, source_id: int, key: str, **values) -> None:
    row = (s.query(SourceItem)
           .filter(SourceItem.source_id == source_id, SourceItem.item_key == key).first())
    if row is None:
        s.add(SourceItem(source_id=source_id, item_key=key, **values))
    else:
        for k, v in values.items():
            setattr(row, k, v)


def set_item(source_id: int, key: str, **values) -> None:
    """Create or update one item row (``version``, ``file_id``, ``last_error``, ``miss_count``)."""
    with Session() as s:
        _upsert_item(s, source_id, key, **values)
        s.commit()


def add_file(*, source_id: int, folder_id: int, key: str, version: str, file_id: uuid.UUID,
             file_name: str, file_path: str, file_size: int, mime_type: Optional[str],
             content_hash: str) -> bool:
    """Record a file a source added, and its item, in one transaction.

    False (nothing written) when the name was taken in the meantime (an upload raced
    the run): the caller deletes the stored bytes and reports a conflict.
    """
    with Session() as s:
        taken = s.query(File.id).filter(File.folder_id == folder_id,
                                        File.file_name == file_name).first()
        if taken is not None:
            return False
        s.add(File(id=file_id, folder_id=folder_id, file_name=file_name, file_path=file_path,
                   file_size=file_size, mime_type=mime_type, tags=[], doc_metadata={},
                   content_hash=content_hash, source_id=source_id))
        s.flush()
        _upsert_item(s, source_id, key, file_id=file_id, version=version, miss_count=0,
                     last_error=None)
        s.commit()
        return True


def owned_file(file_id: str, source_id: int) -> Optional[Tuple[str, str]]:
    """``(file_path, content_hash)`` of a file this source created; None for any other file."""
    with Session() as s:
        row = (s.query(File.file_path, File.content_hash)
               .filter(File.id == uuid.UUID(str(file_id)), File.source_id == source_id).first())
        return (row[0], row[1]) if row else None


def replace_content(*, source_id: int, file_id: str, key: str, version: str, file_size: int,
                    content_hash: str) -> bool:
    """Point a source's own file at new content (row, tags and metadata kept).

    The UPDATE only matches a file whose ``source_id`` is this source: False when it
    matched none (then nothing was written).
    """
    with Session() as s:
        n = (s.query(File)
             .filter(File.id == uuid.UUID(str(file_id)), File.source_id == source_id)
             .update({File.file_size: file_size, File.content_hash: content_hash,
                      File.updated_time: func.now()},
                     synchronize_session=False))
        if n != 1:
            s.rollback()
            return False
        _upsert_item(s, source_id, key, version=version, miss_count=0, last_error=None)
        s.commit()
        return True


def forget_items(source_id: int, keys: List[str]) -> None:
    if not keys:
        return
    with Session() as s:
        s.query(SourceItem).filter(SourceItem.source_id == source_id,
                                   SourceItem.item_key.in_(keys)).delete(synchronize_session=False)
        s.commit()


def set_misses(source_id: int, misses: Dict[str, int]) -> None:
    if not misses:
        return
    with Session() as s:
        for key, n in misses.items():
            s.query(SourceItem).filter(SourceItem.source_id == source_id,
                                       SourceItem.item_key == key).update(
                {SourceItem.miss_count: n}, synchronize_session=False)
        s.commit()


def mark_seen(source_id: int, keys: List[str]) -> None:
    """Items listed again unchanged: no misses, no error."""
    if not keys:
        return
    with Session() as s:
        s.query(SourceItem).filter(SourceItem.source_id == source_id,
                                   SourceItem.item_key.in_(keys)).update(
            {SourceItem.miss_count: 0, SourceItem.last_error: None}, synchronize_session=False)
        s.commit()


def save_run(source_id: int, *, status: str, result: Dict[str, Any]) -> None:
    with Session() as s:
        s.query(FolderSource).filter(FolderSource.id == source_id).update(
            {FolderSource.last_run_at: datetime.now(timezone.utc),
             FolderSource.last_status: status, FolderSource.last_result: result},
            synchronize_session=False)
        s.commit()
