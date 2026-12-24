"""Directory-source sync runs against real PostgreSQL and real files (#21, #22).

Each run goes through the job manager (a fresh instance per test) exactly as "Sync now"
starts it; only indexing is a stand-in that records which files it was asked to index.

Requirement: new files are added, changed files keep their row, id, tags and metadata
while their content is replaced, unchanged files are neither read into storage again
nor re-indexed, files gone from the directory are removed after a complete listing, a
run that would remove more than half stops until confirmed, and — the safety fact — a
sync never deletes or rewrites a file it did not create.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import text


class RecordingIndexer:
    def __init__(self):
        self.calls = []

    async def index_files(self, *, file_ids, folder_id, token, progress_tracker, **kw):
        self.calls.append(sorted(file_ids))
        progress_tracker.on_started(len(file_ids), False)
        progress_tracker.mark_completed({"total_files": len(file_ids), "successful": len(file_ids),
                                         "failed": 0, "message": "File indexing completed"})
        return SimpleNamespace(failed=0)


@pytest.fixture()
def env(itest_db, tmp_path, monkeypatch):
    from src.adapter import folder_events
    from src.domain.rag.index_job_manager import IndexingJobManager
    from src.storage.file_storage import FileStorage
    monkeypatch.setattr(FileStorage, "STORAGE_ROOT", tmp_path / "storage")
    monkeypatch.setattr(FileStorage, "STORAGE_FILE_ROOT", tmp_path)
    folder_events.set_folder_tool_hooks(register=MagicMock(), unregister=MagicMock())
    root = tmp_path / "srv"
    src_dir = root / "handbook"
    src_dir.mkdir(parents=True)
    manager = IndexingJobManager()
    rag = MagicMock()
    rag.delete_document_index = AsyncMock(return_value=True)
    with patch("src.domain.sources.directory.configured_roots", return_value=[str(root)]), \
         patch.object(IndexingJobManager, "get_instance", return_value=manager), \
         patch("src.adapter.rag.get_rag_adapter", return_value=rag):
        yield SimpleNamespace(root=root, dir=src_dir, tmp=tmp_path, rag=rag, indexer=RecordingIndexer())
    folder_events.clear_folder_tool_hooks()


def _folder():
    from db.folderdb import FolderDB
    return FolderDB.create(name=f"src-{uuid.uuid4().hex[:8]}", description="",
                           user_token="sub:src-owner")


def _source(folder, env, **config):
    from db import source_db
    return source_db.create_source(folder_id=folder.id, kind="directory",
                                   config={"path": str(env.dir), **config}, created_by="admin")


def _write(env, rel, content, mtime=None):
    p = env.dir / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    if mtime is not None:
        os.utime(p, ns=(mtime, mtime))
    return p


async def _sync(folder, source_id, env, confirm=False):
    """Run "Sync now" and wait for the job; returns (job, source row)."""
    from db import source_db
    from src.adapter.source_sync import start_sync
    from src.domain.rag.index_job_manager import IndexingJobManager
    job = await start_sync(source_db.get_source(source_id), folder, confirm_removal=confirm,
                           indexer=env.indexer)
    manager = IndexingJobManager.get_instance()
    for _ in range(500):
        st = await manager.get_status(job["job_id"])
        if st["status"] not in ("pending", "running"):
            break
        await asyncio.sleep(0.02)
    while folder.id in manager._active_folders:
        await asyncio.sleep(0.01)
    return st, source_db.get_source(source_id)


def _files(folder):
    from db.db import get_engine
    with get_engine().connect() as c:
        rows = c.execute(text('SELECT id, file_name, file_path, content_hash, source_id, tags, '
                              'metadata, updated_time FROM "Files" WHERE folder_id = :f'),
                         {"f": folder.id}).mappings().all()
    return {r["file_name"]: dict(r) for r in rows}


def _bytes(env, row):
    return (env.tmp / row["file_path"]).read_bytes()


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


async def test_first_sync_adds_every_file(env):
    """SRC-80"""
    for i in range(4):
        _write(env, f"doc{i}.md", f"document {i}")
    _write(env, "sub/deep.txt", "deep")
    folder = _folder()
    src = _source(folder, env)
    job, after = await _sync(folder, src["id"], env)
    assert job["status"] == "succeeded" and job["kind"] == "sync"
    sync = job["result_summary"]["sync"]
    assert sync["counts"] == {"added": 5, "updated": 0, "unchanged": 0, "removed": 0,
                              "conflicts": 0, "failed": 0}
    files = _files(folder)
    assert sorted(files) == ["doc0.md", "doc1.md", "doc2.md", "doc3.md", "sub/deep.txt"]
    assert all(f["source_id"] == src["id"] for f in files.values())
    assert files["sub/deep.txt"]["content_hash"] == _sha("deep")
    assert _bytes(env, files["doc2.md"]) == b"document 2"
    assert env.indexer.calls == [sorted(str(f["id"]) for f in files.values())]
    assert after["last_status"] == "succeeded" and after["file_count"] == 5
    from db.folderdb import FolderDB
    assert FolderDB.get(id=folder.id)[0].file_count == 5


async def test_changes_at_the_source(env):
    """SRC-81 -- change 1, touch 1 (same bytes), delete 1, add 1, rename 1, keep 2."""
    for name in ("keep1.md", "keep2.md", "change.md", "touch.md", "delete.md", "old-name.md"):
        _write(env, name, f"v1 {name}", mtime=1_700_000_000_000_000_000)
    folder = _folder()
    src = _source(folder, env)
    await _sync(folder, src["id"], env)
    before = _files(folder)
    from db.filedb import FileDB
    FileDB.update(before["change.md"]["id"], tags=["kept"], doc_metadata={"team": "ops"})

    _write(env, "change.md", "v2 changed", mtime=1_800_000_000_000_000_000)
    os.utime(env.dir / "touch.md", ns=(1_800_000_000_000_000_000,) * 2)
    os.unlink(env.dir / "delete.md")
    os.rename(env.dir / "old-name.md", env.dir / "new-name.md")
    _write(env, "added.md", "brand new")
    env.indexer.calls.clear()
    job, after = await _sync(folder, src["id"], env)

    sync = job["result_summary"]["sync"]
    assert sync["counts"] == {"added": 2, "updated": 1, "unchanged": 3, "removed": 2,
                              "conflicts": 0, "failed": 0}
    files = _files(folder)
    assert sorted(files) == ["added.md", "change.md", "keep1.md", "keep2.md", "new-name.md",
                             "touch.md"]
    changed = files["change.md"]
    assert changed["id"] == before["change.md"]["id"]          # same row
    assert changed["file_path"] == before["change.md"]["file_path"]
    assert (changed["tags"], changed["metadata"]) == (["kept"], {"team": "ops"})
    assert _bytes(env, changed) == b"v2 changed" and changed["content_hash"] == _sha("v2 changed")
    assert files["touch.md"]["content_hash"] == before["touch.md"]["content_hash"]
    # Indexed: the changed file and the two added ones, nothing else.
    assert env.indexer.calls == [sorted(str(files[n]["id"]) for n in ("change.md", "added.md",
                                                                      "new-name.md"))]
    assert job["result_summary"]["total_files"] == 3
    for gone in ("delete.md", "old-name.md"):
        assert not (env.tmp / before[gone]["file_path"]).exists()
    assert not list((env.tmp / "storage").rglob("*.sync-new"))


async def test_nothing_changed_indexes_nothing(env):
    """SRC-82"""
    _write(env, "a.md", "a")
    folder = _folder()
    src = _source(folder, env)
    await _sync(folder, src["id"], env)
    env.indexer.calls.clear()
    job, _ = await _sync(folder, src["id"], env)
    assert job["result_summary"]["sync"]["counts"]["unchanged"] == 1
    assert env.indexer.calls == []


async def test_a_sync_never_touches_an_upload_with_the_same_name(env):
    """SRC-83 -- the safety fact: an uploaded file named like a source item is left alone
    through an add, a change and a removal at the source, and reported as a conflict."""
    from src.adapter.file import FileAdapter
    folder = _folder()
    await FileAdapter.upload_file({"file_content": b"my own notes", "file_name": "notes.md"},
                                  folder.id, folder.user_token)
    upload = _files(folder)["notes.md"]
    for name in ("notes.md", "a.md", "b.md"):
        _write(env, name, f"source {name}")
    src = _source(folder, env)

    job, after = await _sync(folder, src["id"], env)
    assert job["result_summary"]["sync"]["counts"]["conflicts"] == 1
    assert after["last_status"] == "partial"
    assert job["result_summary"]["sync"]["conflicts"][0]["key"] == "notes.md"

    _write(env, "notes.md", "source changed", mtime=1_900_000_000_000_000_000)
    await _sync(folder, src["id"], env)
    os.unlink(env.dir / "notes.md")
    await _sync(folder, src["id"], env)

    now = _files(folder)["notes.md"]
    assert now == upload                                     # row, hash, times: unchanged
    assert _bytes(env, now) == b"my own notes"
    assert all(str(upload["id"]) not in call for call in env.indexer.calls)
    assert all(c.kwargs.get("file_id") != upload["id"] for c in env.rag.delete_document_index.call_args_list)


async def test_the_guard_holds_when_bookkeeping_points_at_an_upload(env):
    """SRC-84 -- an item row tampered to map to an upload: the content replace and the
    removal both refuse (they are guarded by Files.source_id, not by the item rows)."""
    from db.db import get_engine
    from src.adapter.file import FileAdapter
    folder = _folder()
    await FileAdapter.upload_file({"file_content": b"upload", "file_name": "up.md"},
                                  folder.id, folder.user_token)
    upload = _files(folder)["up.md"]
    for name in ("x.md", "y.md", "z.md"):
        _write(env, name, name)
    src = _source(folder, env)
    await _sync(folder, src["id"], env)
    with get_engine().begin() as c:
        c.execute(text('UPDATE "SourceItems" SET file_id = :u, version = \'old\' '
                       'WHERE source_id = :s AND item_key = \'x.md\''),
                  {"u": upload["id"], "s": src["id"]})
    job, _ = await _sync(folder, src["id"], env)               # token differs: would re-read
    assert job["result_summary"]["sync"]["counts"]["conflicts"] == 1
    assert _files(folder)["up.md"] == upload and _bytes(env, upload) == b"upload"

    from src.adapter import source_sync
    from src.domain.sources.plan import plan_sync as real_plan

    from src.domain.sources.base import ListedItem

    def plan_rewriting_upload(*a, **kw):
        p = real_plan(*a, **kw)                          # as if the plan had gone wrong
        p.check.append((ListedItem(key="y.md", name="y.md", version="new"), str(upload["id"])))
        return p
    with patch.object(source_sync, "plan_sync", side_effect=plan_rewriting_upload):
        job, _ = await _sync(folder, src["id"], env)
    assert job["result_summary"]["sync"]["counts"]["updated"] == 0
    assert _files(folder)["up.md"] == upload and _bytes(env, upload) == b"upload"

    def plan_removing_upload(*a, **kw):
        p = real_plan(*a, **kw)
        p.remove.append(("x.md", str(upload["id"])))
        return p
    with patch.object(source_sync, "plan_sync", side_effect=plan_removing_upload):
        await _sync(folder, src["id"], env)
    assert _files(folder)["up.md"] == upload and _bytes(env, upload) == b"upload"
    assert all(c.args[0] != upload["id"] for c in env.rag.delete_document_index.call_args_list
               if c.args) and all(c.kwargs.get("file_id") != upload["id"]
                                  for c in env.rag.delete_document_index.call_args_list)


async def test_an_upload_that_takes_the_name_during_the_run_wins(env):
    """SRC-91 -- the name is checked again in the transaction that records the file."""
    from db import source_db
    from src.adapter import source_sync
    from src.adapter.file import FileAdapter
    folder = _folder()
    _write(env, "late.md", "from the source")
    src = _source(folder, env)
    await FileAdapter.upload_file({"file_content": b"uploaded meanwhile", "file_name": "late.md"},
                                  folder.id, folder.user_token)
    real_state = source_db.load_state

    def state_before_the_upload(source_id, folder_id):
        stored, _names = real_state(source_id, folder_id)
        return stored, {}                                # the listing saw no such name
    with patch.object(source_sync.source_db, "load_state", side_effect=state_before_the_upload):
        job, _ = await _sync(folder, src["id"], env)
    assert job["result_summary"]["sync"]["counts"]["conflicts"] == 1
    files = _files(folder)
    assert list(files) == ["late.md"] and files["late.md"]["source_id"] is None
    assert _bytes(env, files["late.md"]) == b"uploaded meanwhile"
    from src.storage.file_storage import FileStorage
    stored = [p for p in FileStorage.folder_dir(folder.user_token, folder.name).iterdir()]
    assert len(stored) == 1                              # the source's copy was deleted again


async def test_removing_more_than_half_waits_for_confirmation(env):
    """SRC-85"""
    for name in ("a.md", "b.md", "c.md", "d.md"):
        _write(env, name, name)
    folder = _folder()
    src = _source(folder, env)
    await _sync(folder, src["id"], env)
    for name in ("b.md", "c.md", "d.md"):
        os.unlink(env.dir / name)
    _write(env, "e.md", "new")

    job, after = await _sync(folder, src["id"], env)
    assert after["last_status"] == "needs_confirmation"
    assert after["last_result"]["pending_removal"] == 3
    assert sorted(_files(folder)) == ["a.md", "b.md", "c.md", "d.md"]   # nothing changed

    job, after = await _sync(folder, src["id"], env)                  # no confirmation: stops again
    assert after["last_status"] == "needs_confirmation"

    os.unlink(env.dir / "a.md")                                        # now 4 would go
    job, after = await _sync(folder, src["id"], env, confirm=True)
    assert after["last_status"] == "needs_confirmation"
    assert after["last_result"]["pending_removal"] == 4

    job, after = await _sync(folder, src["id"], env, confirm=True)
    assert after["last_status"] == "succeeded"
    assert sorted(_files(folder)) == ["e.md"]


async def test_an_incomplete_listing_removes_nothing(env, monkeypatch):
    """SRC-86"""
    _write(env, "top.md", "t")
    _write(env, "sub/inner.md", "i")
    folder = _folder()
    src = _source(folder, env)
    await _sync(folder, src["id"], env)
    real = os.scandir

    def scandir(path):
        if str(path).endswith("/sub"):
            raise PermissionError(13, "Permission denied")
        return real(path)
    monkeypatch.setattr(os, "scandir", scandir)
    job, after = await _sync(folder, src["id"], env)
    assert sorted(_files(folder)) == ["sub/inner.md", "top.md"]
    assert after["last_status"] == "partial" and after["last_result"]["complete"] is False


async def test_removing_the_source_keeps_its_files(env):
    """SRC-87"""
    from db import source_db
    from db.db import get_engine
    _write(env, "a.md", "a")
    folder = _folder()
    src = _source(folder, env)
    await _sync(folder, src["id"], env)
    assert source_db.delete_source(src["id"], folder.id)
    files = _files(folder)
    assert list(files) == ["a.md"] and files["a.md"]["source_id"] is None
    with get_engine().connect() as c:
        assert c.execute(text('SELECT count(*) FROM "SourceItems" WHERE source_id = :s'),
                         {"s": src["id"]}).scalar() == 0


async def test_deleting_a_synced_file_brings_it_back(env):
    """SRC-88 -- the person deleted it in Folio; the source still has it."""
    from src.adapter.file import FileAdapter
    _write(env, "a.md", "a")
    _write(env, "b.md", "b")
    _write(env, "c.md", "c")
    folder = _folder()
    src = _source(folder, env)
    await _sync(folder, src["id"], env)
    await FileAdapter.delete_file(_files(folder)["a.md"]["id"], folder.id, folder.user_token)
    job, _ = await _sync(folder, src["id"], env)
    assert job["result_summary"]["sync"]["counts"]["added"] == 1
    assert sorted(_files(folder)) == ["a.md", "b.md", "c.md"]


async def test_deleting_the_folder_deletes_its_sources(env):
    """SRC-89"""
    from db.db import get_engine
    from src.adapter.folder import FolderAdapter
    _write(env, "a.md", "a")
    folder = _folder()
    src = _source(folder, env)
    await _sync(folder, src["id"], env)
    assert await FolderAdapter.delete_folder(folder_id=folder.id, user_token=folder.user_token)
    with get_engine().connect() as c:
        assert c.execute(text('SELECT count(*) FROM "FolderSources" WHERE id = :s'),
                         {"s": src["id"]}).scalar() == 0


def test_migrated_tables_match_the_orm(itest_db):
    """SRC-90"""
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext
    from db.db import Base, get_engine
    with get_engine().connect() as c:
        diffs = compare_metadata(MigrationContext.configure(c), Base.metadata)

    def about_sources(d):
        flat = repr(d if isinstance(d, tuple) else d[0])
        return "FolderSources" in flat or "SourceItems" in flat or "source_id" in flat
    assert [d for d in diffs if about_sources(d)] == []
