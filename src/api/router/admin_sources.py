"""Folder sources over REST and in the console (#21).

The routes take the console session cookie or ``Authorization: Bearer`` (a PAT or an
API key), like the rest of /api/admin/manage. A folder you do not own is 404.

- ``GET  /api/admin/manage/source-roots``: the configured directory roots (rag:admin).
- ``GET  /api/admin/manage/folders/{id}/sources``: the folder's sources and last runs.
- ``POST /api/admin/manage/folders/{id}/sources``: add one. A server directory source
  needs rag:admin and a path at or below a root in ``rag.sources.directory_roots``.
- ``POST /api/admin/manage/folders/{id}/sources/{sid}/sync``: "Sync now" (202, the
  job). ``{"confirm_removal": true}`` lets a stopped run remove what it reported.
- ``DELETE /api/admin/manage/folders/{id}/sources/{sid}``: remove the source; its
  files stay in the folder as ordinary files.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from fastapi import APIRouter, Body, Depends, HTTPException
from pydantic import BaseModel, ConfigDict

from src.adapter.db_offload import run_db
from src.api.router.admin_scope import owned_folder
from src.auth.console_session import ConsoleIdentity, require_console_session
from src.log import get_api_logger

logger = get_api_logger()

router = APIRouter(tags=["Admin: Sources"], dependencies=[Depends(require_console_session)])
_Session = Depends(require_console_session)


def _require_admin(ident: ConsoleIdentity, what: str) -> None:
    if not ident.is_admin:
        raise HTTPException(403, {"error": "admin_required",
                                  "error_description": f"{what} needs the admin scope (rag:admin)."})


def _actor(ident: ConsoleIdentity) -> Optional[str]:
    if ident.is_open:
        return "console"
    return f"key:{ident.api_key}" if ident.api_key else ident.sub


class AddSourceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["directory"]
    path: str
    include: Optional[List[str]] = None
    exclude: Optional[List[str]] = None


class SyncRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirm_removal: bool = False


@router.get("/api/admin/manage/source-roots")
async def admin_source_roots(ident: ConsoleIdentity = _Session):
    """The server directories a directory source may read (empty = the feature is off)."""
    _require_admin(ident, "Listing directory roots")
    from src.domain.sources.directory import configured_roots
    return {"data": {"directory_roots": configured_roots()}}


@router.get("/api/admin/manage/folders/{folder_id}/sources")
async def admin_list_sources(folder_id: int, ident: ConsoleIdentity = _Session):
    owned_folder(folder_id, ident)
    from db import source_db
    return {"data": await run_db(source_db.list_sources, folder_id)}


@router.post("/api/admin/manage/folders/{folder_id}/sources", status_code=201)
async def admin_add_source(folder_id: int,
                           body: AddSourceRequest = Body(..., examples=[{
                               "kind": "directory", "path": "/srv/docs/handbook",
                               "include": ["*.md", "*.pdf"], "exclude": ["drafts/*"]}]),
                           ident: ConsoleIdentity = _Session):
    """Add a source to the folder. Nothing is synced until "Sync now"."""
    owned_folder(folder_id, ident)
    _require_admin(ident, "Adding a server directory source")
    from db import source_db
    from src.domain.sources.base import SourceConfigError
    from src.domain.sources.directory import configured_roots, validate_config
    try:
        config = validate_config(body.model_dump(exclude={"kind"}), configured_roots())
    except SourceConfigError as e:
        raise HTTPException(422, str(e))
    existing = await run_db(source_db.list_sources, folder_id)
    if any(s["kind"] == body.kind and s["config"].get("path") == config["path"] for s in existing):
        raise HTTPException(409, "This folder already has a source for that directory")
    src = await run_db(source_db.create_source, folder_id=folder_id, kind=body.kind,
                       config=config, created_by=_actor(ident))
    logger.info(f"[SOURCES] folder {folder_id}: added {body.kind} source {src['id']}")
    return {"data": src, "message": "Source added — use Sync now to import its files"}


def _source_of(folder_id: int, source_id: int) -> dict:
    from db import source_db
    src = source_db.get_source(source_id, folder_id)
    if src is None:
        raise HTTPException(404, f"Source {source_id} not found")
    return src


@router.post("/api/admin/manage/folders/{folder_id}/sources/{source_id}/sync", status_code=202)
async def admin_sync_source(folder_id: int, source_id: int,
                            body: Optional[SyncRequest] = Body(default=None),
                            ident: ConsoleIdentity = _Session):
    """Sync now: a background job of kind "sync" (409 while the folder has a running job)."""
    folder = owned_folder(folder_id, ident)
    src = await run_db(_source_of, folder_id, source_id)
    from src.adapter.source_sync import start_sync
    from src.domain.exceptions import ConflictError
    from src.domain.sources.base import SourceConfigError
    try:
        job = await start_sync(src, folder, confirm_removal=bool(body and body.confirm_removal))
    except SourceConfigError as e:
        raise HTTPException(409, f"The source cannot run: {e}")
    except ConflictError as e:
        raise HTTPException(409, e.message)
    return {"data": job, "message": "Sync started"}


@router.delete("/api/admin/manage/folders/{folder_id}/sources/{source_id}")
async def admin_remove_source(folder_id: int, source_id: int, ident: ConsoleIdentity = _Session):
    """Remove the source. Its files stay in the folder, as ordinary (uploaded) files."""
    owned_folder(folder_id, ident)
    src = await run_db(_source_of, folder_id, source_id)
    from db import source_db
    await run_db(source_db.delete_source, source_id, folder_id)
    logger.info(f"[SOURCES] folder {folder_id}: removed source {source_id} "
                f"({src['file_count']} file(s) kept)")
    return {"data": {"id": source_id, "files_kept": src["file_count"]},
            "message": f"Source removed; its {src['file_count']} file(s) stay in the folder"}
