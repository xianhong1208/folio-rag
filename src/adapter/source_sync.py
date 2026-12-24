"""One sync run of a folder source (#21, #22), as an IndexJobs job of kind "sync".

1. List the source (a listing that missed something is *incomplete*: nothing is removed).
2. Plan the run (src/domain/sources/plan.py). A run that would remove more than half of
   the source's files stops here, before any change, until the person confirms.
3. Add new items as files (``Files.source_id`` = the source); for items whose change
   token moved, read them again and replace the content of the source's own file when
   the sha256 differs, keeping the file's row, id, tags, metadata and description.
4. Remove the source's files whose items are gone (through the normal file delete,
   which also drops their chunks).
5. Index the added and changed files inside the same job. An unchanged hash is skipped
   by the indexing pipeline; a changed file reuses the chunks whose text did not change.
   Edited chunks of a changed file are replaced (the source wins) and the file shows
   the usual "edits were replaced" note.

Safety fact: a sync never deletes or rewrites a file it did not create. Every content
replace is an UPDATE ... WHERE source_id = this source, every removal is checked the same
way just before it, and a new item whose name is taken is reported as a conflict.
"""

from __future__ import annotations

import os
import uuid
from typing import Any, Dict, List, Optional

from db import source_db
from src.adapter.db_offload import run_db
from src.domain.rag.index_job_manager import IndexProgressTracker
from src.domain.sources.base import ListedItem, Source, SourceConfigError
from src.domain.sources.plan import NOT_OURS, plan_sync
from src.log import get_adapter_logger

logger = get_adapter_logger()

# Item errors and conflicts listed in a run's result, at most.
MAX_LISTED = 20


def build_source(source: Dict[str, Any]) -> Source:
    """The source object for a FolderSources row; SourceConfigError when it cannot run."""
    kind = source.get("kind")
    if kind == "directory":
        from src.domain.sources.directory import DirectorySource, check_path, configured_roots
        roots = configured_roots()
        check_path((source.get("config") or {}).get("path"), roots)
        return DirectorySource(source.get("config") or {}, roots)
    raise SourceConfigError(f"Unknown source kind: {kind!r}")


def _confirmed_removal(source: Dict[str, Any], confirm: bool) -> int:
    """Removals the person confirmed: the count the stopped run reported (0: none)."""
    if not confirm:  # only a stopped run stores pending_removal
        return 0
    return int((source.get("last_result") or {}).get("pending_removal") or 0)


async def start_sync(source: Dict[str, Any], folder, *, confirm_removal: bool = False,
                     indexer=None) -> Dict[str, Any]:
    """Start the run as a background job; returns the job. ConflictError while the
    folder has a running job, SourceConfigError when the source cannot run now."""
    from src.domain.rag.index_job_manager import IndexingJobManager
    built = build_source(source)
    confirmed = _confirmed_removal(source, confirm_removal)

    async def _run(tracker):
        await run_sync(source["id"], folder, built, tracker, confirmed_removal=confirmed,
                       indexer=indexer)

    return await IndexingJobManager.get_instance().start_sync_job(
        folder_id=folder.id, run=_run, message=f"Syncing {source['kind']} source {source['id']}")


class _Counts:
    def __init__(self):
        self.added = self.updated = self.unchanged = self.removed = 0
        self.conflicts: List[Dict[str, str]] = []
        self.failed: List[Dict[str, str]] = []

    def conflict(self, key: str, reason: str) -> None:
        self.conflicts.append({"key": key, "error": reason})

    def fail(self, key: str, error: str) -> None:
        self.failed.append({"key": key, "error": error})

    def as_dict(self) -> Dict[str, int]:
        return {"added": self.added, "updated": self.updated, "unchanged": self.unchanged,
                "removed": self.removed, "conflicts": len(self.conflicts),
                "failed": len(self.failed)}


def _check_type(name: str) -> Optional[str]:
    """The upload's type refusals (type, audio without speech-to-text, image without a
    vision model) for a source item; the reason, or None."""
    from db.filedb import FileDB
    from src.domain.rag.asr_provider import check_audio_upload
    from src.domain.rag.cloud_parser import check_image_upload
    try:
        FileDB.check_file_name(name)
        check_audio_upload(name)
        check_image_upload(name)
    except ValueError as e:
        return str(e)
    return None


def _store(src: Source, item: ListedItem, folder, store_name: str):
    """Copy an item to the folder's storage under ``store_name``: (path, size, sha256)."""
    from db.filedb import FileDB
    from src.storage.file_storage import FileStorage
    with src.open_item(item) as fh:
        return FileStorage.save_stream(folder.user_token, folder.name, store_name, fh,
                                       FileDB.MAX_FILE_SIZE)


def _add(src: Source, item: ListedItem, folder, source_id: int, counts: _Counts) -> Optional[str]:
    import mimetypes
    from src.storage.file_storage import FileStorage
    file_id = uuid.uuid4()
    path, size, digest = _store(src, item, folder, str(file_id))
    ok = source_db.add_file(source_id=source_id, folder_id=folder.id, key=item.key,
                            version=item.version, file_id=file_id, file_name=item.name,
                            file_path=path, file_size=size,
                            mime_type=mimetypes.guess_type(item.name)[0], content_hash=digest)
    if not ok:  # an upload took the name while the run was reading the item
        FileStorage.delete_file(path)
        from src.domain.sources.plan import NAME_TAKEN
        source_db.set_item(source_id, item.key, last_error=NAME_TAKEN)
        counts.conflict(item.key, NAME_TAKEN)
        return None
    counts.added += 1
    return str(file_id)


def _check(src: Source, item: ListedItem, file_id: str, folder, source_id: int,
           counts: _Counts) -> Optional[str]:
    """Read an item whose change token moved; replace the file's content when it differs."""
    from src.domain.rag.doc_view import remove_view
    from src.storage.file_storage import FileStorage
    owned = source_db.owned_file(file_id, source_id)
    if owned is None:
        source_db.set_item(source_id, item.key, last_error=NOT_OURS)
        counts.conflict(item.key, NOT_OURS)
        return None
    old_path, old_hash = owned
    tmp_path, size, digest = _store(src, item, folder, f"{file_id}.sync-new")
    tmp_abs = FileStorage.resolve_path(tmp_path)
    if digest == old_hash:
        tmp_abs.unlink(missing_ok=True)
        source_db.set_item(source_id, item.key, version=item.version, miss_count=0,
                           last_error=None)
        counts.unchanged += 1
        return None
    if not source_db.replace_content(source_id=source_id, file_id=file_id, key=item.key,
                                     version=item.version, file_size=size, content_hash=digest):
        tmp_abs.unlink(missing_ok=True)
        source_db.set_item(source_id, item.key, last_error=NOT_OURS)
        counts.conflict(item.key, NOT_OURS)
        return None
    final_abs = FileStorage.resolve_path(old_path)
    os.replace(tmp_abs, final_abs)
    remove_view(final_abs)  # the parsed view of the old content
    counts.updated += 1
    return file_id


async def run_sync(source_id: int, folder, src: Source, tracker, *, confirmed_removal: int = 0,
                   indexer=None) -> Dict[str, Any]:
    """The whole run (see the module docstring). Ends the job through ``tracker`` and
    records the outcome on the source; returns the source's ``last_result``."""
    counts = _Counts()
    try:
        tracker.note("Listing the source")
        listing = await run_db(src.list_items)
        stored, names = await run_db(source_db.load_state, source_id, folder.id)
        plan = plan_sync(listing, stored, names, source_id=source_id,
                         prune_after_misses=src.prune_after_misses,
                         confirmed_removal=confirmed_removal)
        base = {"source_id": source_id, "complete": listing.complete,
                "problems": listing.problems, "listed": len(listing.items)}

        if plan.stop_removal is not None:
            message = (f"Stopped: this run would remove {plan.stop_removal} of "
                       f"{plan.tracked_files} files. Confirm to continue.")
            result = {**base, "pending_removal": plan.stop_removal,
                      "tracked_files": plan.tracked_files, "counts": counts.as_dict(),
                      "would_remove": [k for k, _ in plan.remove[:MAX_LISTED]]}
            await run_db(source_db.save_run, source_id, status="needs_confirmation",
                         result={**result, "job_id": tracker.job_id})
            tracker.mark_completed({"total_files": 0, "successful": 0, "failed": 0,
                                    "message": message, "sync": result})
            return result

        # Every listed item: no misses, and its error is rewritten below if it still has one.
        await run_db(source_db.mark_seen, source_id, [i.key for i in listing.items])
        for item, reason in plan.conflicts:
            counts.conflict(item.key, reason)
            await run_db(source_db.set_item, source_id, item.key, last_error=reason)
        for item in plan.failed:
            counts.fail(item.key, item.error)
            await run_db(source_db.set_item, source_id, item.key, last_error=item.error)
        counts.unchanged += len(plan.unchanged)
        await run_db(source_db.forget_items, source_id, plan.forget)
        await run_db(source_db.set_misses, source_id, plan.missed)

        to_index: List[str] = []
        work = [(item, None) for item in plan.add] + list(plan.check)
        for n, (item, file_id) in enumerate(work, 1):
            tracker.note(f"Syncing {n}/{len(work)}: {item.name}", current_file_name=item.name)
            refusal = _check_type(item.name)
            if refusal:
                counts.fail(item.key, refusal)
                await run_db(source_db.set_item, source_id, item.key, last_error=refusal)
                continue
            try:
                if file_id is None:
                    fid = await run_db(_add, src, item, folder, source_id, counts)
                else:
                    fid = await run_db(_check, src, item, file_id, folder, source_id, counts)
            except (ValueError, OSError) as e:
                counts.fail(item.key, str(e))
                await run_db(source_db.set_item, source_id, item.key, last_error=str(e))
                continue
            if fid:
                to_index.append(fid)

        if plan.remove:
            from src.adapter.file import FileAdapter
            for key, file_id in plan.remove:
                tracker.note(f"Removing {key}")
                # The removal check, just before the delete: only this source's own file.
                if await run_db(source_db.owned_file, file_id, source_id) is None:
                    counts.conflict(key, NOT_OURS)
                    await run_db(source_db.forget_items, source_id, [key])
                    continue
                await FileAdapter.delete_file(uuid.UUID(file_id), folder.id, folder.user_token)
                await run_db(source_db.forget_items, source_id, [key])
                counts.removed += 1

        from src.adapter.file import FileAdapter
        await run_db(FileAdapter._update_folder_stats, folder.id)

        sync = {**base, "counts": counts.as_dict(), "conflicts": counts.conflicts[:MAX_LISTED],
                "errors": counts.failed[:MAX_LISTED], "indexed_file_ids": to_index}
        summary_msg = ("Sync: {added} added, {updated} updated, {unchanged} unchanged, "
                       "{removed} removed, {conflicts} conflicts, {failed} failed"
                       ).format(**counts.as_dict())
        index_failed = 0
        if to_index:
            if indexer is None:
                from src.adapter.rag import get_rag_adapter
                indexer = get_rag_adapter()
            tracker.note(summary_msg + " — indexing", scope_file_ids=list(to_index))
            response = await indexer.index_files(
                file_ids=to_index, folder_id=folder.id, token=folder.user_token,
                progress_tracker=_SyncTracker(tracker, sync, summary_msg))
            index_failed = getattr(response, "failed", 0) or 0
        else:
            tracker.mark_completed({"total_files": 0, "successful": 0, "failed": 0,
                                    "message": summary_msg, "sync": sync})

        partial = (counts.conflicts or counts.failed or not listing.complete or index_failed)
        result = {**sync, "job_id": tracker.job_id, "index_failed": index_failed}
        await run_db(source_db.save_run, source_id,
                     status="partial" if partial else "succeeded", result=result)
        return result
    except Exception as e:
        logger.error(f"Sync of source {source_id} failed: {e}")
        result = {"source_id": source_id, "job_id": tracker.job_id, "error": str(e),
                  "counts": counts.as_dict()}
        await run_db(source_db.save_run, source_id, status="failed", result=result)
        raise


class _SyncTracker(IndexProgressTracker):
    """The job's tracker for the indexing part: its final summary carries the sync's."""

    def __init__(self, base, sync: Dict[str, Any], message: str):
        super().__init__(base._manager, base.job_id)
        self._sync = sync
        self._message = message

    def mark_completed(self, summary: Dict[str, Any]):
        super().mark_completed({**summary, "sync": self._sync,
                                "message": f"{self._message}; {summary.get('message', '')}"})
