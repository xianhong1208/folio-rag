"""Folder sources over REST (#21): src/api/router/admin_sources.py.

Requirement: only rag:admin may add a server directory source, only at or below a
configured root (none configured = off), and only to a folder they own; anyone owning
the folder lists, syncs and removes its sources; "Sync now" starts a background job
(409 while the folder is busy or the source cannot run); removing a source keeps its
files. The database calls are replaced by stand-ins that record what ran.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.router.admin_settings import router

FOLDERS = {7: SimpleNamespace(id=7, name="docs", user_token="sub:owner-tok"),
           8: SimpleNamespace(id=8, name="theirs", user_token="sub:someone-else"),
           9: SimpleNamespace(id=9, name="notes", user_token="sub:owner-tok")}
BASE = "/api/admin/manage/folders/{f}/sources"
SOURCE = {"id": 3, "folder_id": 7, "kind": "directory", "config": {"path": "/x"},
          "last_status": None, "last_result": None, "file_count": 4}


@pytest.fixture()
def roots(tmp_path):
    root = tmp_path / "root"
    (root / "handbook").mkdir(parents=True)
    with patch("src.domain.sources.directory.configured_roots", return_value=[str(root)]):
        yield root


@pytest.fixture()
def db():
    m = SimpleNamespace(
        list_sources=MagicMock(return_value=[]),
        create_source=MagicMock(side_effect=lambda **kw: {"id": 3, **kw}),
        get_source=MagicMock(side_effect=lambda sid, fid: dict(SOURCE) if (sid, fid) == (3, 7) else None),
        delete_source=MagicMock(return_value=True),
    )
    with patch.multiple("db.source_db", **vars(m)):
        yield m


def _client(as_identity, make_identity, admin):
    app = FastAPI()
    app.include_router(router)
    return TestClient(as_identity(app, make_identity("sub:owner-tok", admin=admin)))


@pytest.fixture()
def admin(as_identity, make_identity):
    with patch("db.cached_folderdb.CachedFolderDB.get_by_id", side_effect=FOLDERS.get):
        yield _client(as_identity, make_identity, True)


@pytest.fixture()
def owner(as_identity, make_identity):
    with patch("db.cached_folderdb.CachedFolderDB.get_by_id", side_effect=FOLDERS.get):
        yield _client(as_identity, make_identity, False)


class TestAdd:
    def test_admin_adds_a_directory_under_a_root(self, admin, db, roots):
        """SRC-50"""
        r = admin.post(BASE.format(f=7), json={"kind": "directory", "path": str(roots / "handbook"),
                                               "include": ["*.md"]})
        assert r.status_code == 201, r.text
        kw = db.create_source.call_args.kwargs
        assert kw["folder_id"] == 7 and kw["kind"] == "directory"
        assert kw["config"] == {"path": str(roots / "handbook"), "include": ["*.md"], "exclude": []}
        assert kw["created_by"] == "owner-tok"

    def test_non_admin_is_refused_and_nothing_is_stored(self, owner, db, roots):
        """SRC-51"""
        r = owner.post(BASE.format(f=7), json={"kind": "directory", "path": str(roots / "handbook")})
        assert r.status_code == 403
        assert r.json()["detail"]["error"] == "admin_required"
        assert not db.create_source.called

    @pytest.mark.parametrize("path", ["{root}/../outside", "/etc", "handbook", "{root}/missing"])
    def test_a_path_outside_the_roots_is_refused(self, admin, db, roots, path):
        """SRC-52"""
        r = admin.post(BASE.format(f=7), json={"kind": "directory",
                                               "path": path.format(root=roots)})
        assert r.status_code == 422 and not db.create_source.called

    def test_no_roots_configured_is_off(self, admin, db, tmp_path):
        """SRC-53"""
        with patch("src.domain.sources.directory.configured_roots", return_value=[]):
            r = admin.post(BASE.format(f=7), json={"kind": "directory", "path": str(tmp_path)})
        assert r.status_code == 422 and "off" in r.json()["detail"]
        assert not db.create_source.called

    def test_another_persons_folder_is_404(self, admin, db, roots):
        """SRC-54 -- rag:admin does not open other people's folders."""
        r = admin.post(BASE.format(f=8), json={"kind": "directory", "path": str(roots / "handbook")})
        assert r.status_code == 404 and not db.create_source.called

    def test_the_same_directory_twice_is_a_conflict(self, admin, db, roots):
        """SRC-55"""
        db.list_sources.return_value = [{"kind": "directory", "config": {"path": str(roots / "handbook")}}]
        r = admin.post(BASE.format(f=7), json={"kind": "directory", "path": str(roots / "handbook")})
        assert r.status_code == 409 and not db.create_source.called

    @pytest.mark.parametrize("body", [{"kind": "s3", "path": "/x"}, {"kind": "directory"},
                                      {"kind": "directory", "path": "/x", "secret": "y"}])
    def test_unknown_kind_or_fields_are_422(self, admin, db, roots, body):
        """SRC-56"""
        assert admin.post(BASE.format(f=7), json=body).status_code == 422

    def test_admin_lists_the_roots_others_cannot(self, admin, owner, roots):
        """SRC-57"""
        assert admin.get("/api/admin/manage/source-roots").json()["data"] == {
            "directory_roots": [str(roots)]}
        assert owner.get("/api/admin/manage/source-roots").status_code == 403


class TestOwnerActions:
    def test_owner_lists_sources(self, owner, db):
        """SRC-58"""
        db.list_sources.return_value = [SOURCE]
        r = owner.get(BASE.format(f=7))
        assert r.status_code == 200 and r.json()["data"] == [SOURCE]

    def test_sync_now_starts_a_job(self, owner, db):
        """SRC-59"""
        with patch("src.adapter.source_sync.start_sync",
                   new=AsyncMock(return_value={"job_id": "j1", "kind": "sync"})) as start:
            r = owner.post(BASE.format(f=7) + "/3/sync", json={"confirm_removal": True})
        assert r.status_code == 202 and r.json()["data"]["job_id"] == "j1"
        args, kwargs = start.await_args
        assert args[0]["id"] == 3 and args[1].id == 7 and kwargs == {"confirm_removal": True}

    def test_sync_while_the_folder_is_busy_is_409(self, owner, db):
        """SRC-60"""
        from src.domain.exceptions import ConflictError
        with patch("src.adapter.source_sync.start_sync",
                   new=AsyncMock(side_effect=ConflictError(message="busy", resource="x"))):
            assert owner.post(BASE.format(f=7) + "/3/sync").status_code == 409

    def test_sync_of_a_source_that_cannot_run_is_409(self, owner, db):
        """SRC-61 -- e.g. its root was removed from config since it was added."""
        with patch("src.domain.sources.directory.configured_roots", return_value=[]):
            r = owner.post(BASE.format(f=7) + "/3/sync")
        assert r.status_code == 409 and "cannot run" in r.json()["detail"]

    def test_a_source_of_another_folder_is_404(self, owner, db):
        """SRC-62 -- source 3 belongs to folder 7; the owner's other folder 9 cannot reach it."""
        assert owner.post(BASE.format(f=9) + "/3/sync").status_code == 404
        assert owner.delete(BASE.format(f=9) + "/3").status_code == 404
        assert owner.post(BASE.format(f=7) + "/4/sync").status_code == 404
        assert not db.delete_source.called

    def test_remove_keeps_the_files(self, owner, db):
        """SRC-63"""
        r = owner.delete(BASE.format(f=7) + "/3")
        assert r.status_code == 200 and r.json()["data"] == {"id": 3, "files_kept": 4}
        db.delete_source.assert_called_once_with(3, 7)
