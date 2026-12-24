"""Answer ratings (#20) against real PostgreSQL: the migration builds the table the ORM
describes, rating an answer twice keeps one row (ON CONFLICT on the unique index), and
deleting a folder through the app deletes its ratings and no others."""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text

from db import answer_feedback_db as fdb


@pytest.fixture()
def env(itest_db, tmp_path, monkeypatch):
    from src.adapter import folder_events
    from src.storage.file_storage import FileStorage
    monkeypatch.setattr(FileStorage, "STORAGE_ROOT", tmp_path / "storage")
    monkeypatch.setattr(FileStorage, "STORAGE_FILE_ROOT", tmp_path)
    folder_events.set_folder_tool_hooks(register=MagicMock(), unregister=MagicMock())
    yield
    folder_events.clear_folder_tool_hooks()


def _folder(owner="sub:fb-owner"):
    from db.folderdb import FolderDB
    return FolderDB.create(name=f"fb-{uuid.uuid4().hex[:8]}", description="", user_token=owner)


def _rate(folder_id, answer_id, rating, **kw):
    return fdb.rate(folder_id=folder_id, answer_id=answer_id, question=kw.pop("question", "q?"),
                    answer="a [1]", citations=[{"n": 1, "node_id": "n1", "file_name": "f.pdf"}],
                    rating=rating, reason=kw.pop("reason", None), comment=kw.pop("comment", None),
                    rated_by="fb-owner")


def _count(where="", **params):
    from db.db import get_engine
    with get_engine().connect() as c:
        return c.execute(text(f'SELECT count(*) FROM "AnswerFeedback" {where}'), params).scalar()


def test_migrated_table_matches_the_orm(itest_db):
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext
    from db.db import Base, get_engine
    with get_engine().connect() as c:
        diffs = compare_metadata(MigrationContext.configure(c), Base.metadata)

    def about_feedback(d):
        flat = d if isinstance(d, tuple) else d[0]
        return "AnswerFeedback" in repr(flat)
    assert [d for d in diffs if about_feedback(d)] == []


def test_rating_twice_updates_one_row(env):
    f = _folder()
    aid = uuid.uuid4()
    first = _rate(f.id, aid, 1)
    second = _rate(f.id, aid, -1, question="changed?", reason="wrong_answer", comment="no")
    assert _count("WHERE folder_id = :f", f=f.id) == 1
    assert (second["rating"], second["reason"], second["comment"]) == (-1, "wrong_answer", "no")
    assert second["created_at"] == first["created_at"]
    from db.db import get_engine
    with get_engine().connect() as c:
        q, cites = c.execute(text('SELECT question, citations FROM "AnswerFeedback" '
                                  'WHERE answer_id = :a'), {"a": aid}).one()
    assert q == "q?" and cites == [{"n": 1, "node_id": "n1", "file_name": "f.pdf"}]


async def test_deleting_a_folder_deletes_its_ratings(env):
    from src.adapter.folder import FolderAdapter
    gone, kept = _folder(), _folder()
    _rate(gone.id, uuid.uuid4(), 1)
    _rate(gone.id, uuid.uuid4(), -1, reason="other")
    _rate(kept.id, uuid.uuid4(), -1)
    assert await FolderAdapter.delete_folder(folder_id=gone.id, user_token=gone.user_token)
    assert _count("WHERE folder_id = :f", f=gone.id) == 0
    assert _count("WHERE folder_id = :f", f=kept.id) == 1
