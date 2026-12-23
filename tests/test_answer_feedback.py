"""Thumbs up / down on console answers (#20): the PUT route, db/answer_feedback_db.py and
the ratings on the analytics route.

Requirement checked: a person rates an answer of their own folder (another person's
folder is 404 and nothing is stored); a thumbs down may carry one of four reasons and
an optional sentence, a thumbs up neither; rating the same answer again changes its one
row; the question, answer and citations are stored as sent; Analytics counts ups and
downs per question and per reason, lists the latest thumbs-down, and only sees the
folders in its scope and window. Runs on an in-memory SQLite database; the PostgreSQL
upsert and the folder-delete cascade are in tests/integration/test_answer_feedback_db.py.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from db import answer_feedback_db as fdb
from db.db import AnswerFeedback, Folder
from src.api.router.admin_settings import router

ANSWER = "a1b2c3d4-0000-4000-8000-000000000001"
URL = "/api/admin/manage/folders/{f}/answers/{a}/feedback"
FOLDERS = {7: SimpleNamespace(id=7, name="docs", user_token="sub:owner-tok"),
           8: SimpleNamespace(id=8, name="theirs", user_token="sub:someone-else")}


@pytest.fixture()
def db():
    # One shared connection: the route runs the query in a worker thread.
    engine = create_engine("sqlite://", poolclass=StaticPool,
                           connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _fk_on(conn, _):  # SQLite enforces foreign keys only when asked
        conn.execute("PRAGMA foreign_keys=ON")

    Folder.__table__.create(engine)
    AnswerFeedback.__table__.create(engine)
    S = sessionmaker(bind=engine)
    with S() as s:
        for fid, f in FOLDERS.items():
            s.add(Folder(id=fid, name=f.name, user_token=f.user_token))
        s.commit()
    with patch("db.answer_feedback_db.Session", S):
        yield S


def _rows(S):
    with S() as s:
        return s.query(AnswerFeedback).order_by(AnswerFeedback.id).all()


@pytest.fixture()
def client(db, as_identity, make_identity):
    app = FastAPI()
    app.include_router(router)
    with patch("db.cached_folderdb.CachedFolderDB.get_by_id", side_effect=FOLDERS.get):
        yield TestClient(as_identity(app, make_identity("sub:owner-tok")))


def _body(**kw):
    body = {"question": "Who runs the backups?", "answer": "Lin does [1].",
            "citations": [{"n": 1, "node_id": "node-1", "file_name": "ops.pdf"}], "rating": 1}
    body.update(kw)
    return body


def _put(client, folder=7, aid=ANSWER, **kw):
    return client.put(URL.format(f=folder, a=aid), json=_body(**kw))


class TestRateRoute:
    def test_thumbs_up_is_stored_as_shown(self, client, db):
        r = _put(client)
        assert r.status_code == 200, r.text
        assert r.json()["data"]["rating"] == 1 and r.json()["data"]["answer_id"] == ANSWER
        (row,) = _rows(db)
        assert (row.folder_id, str(row.answer_id), row.rating) == (7, ANSWER, 1)
        assert row.question == "Who runs the backups?" and row.answer == "Lin does [1]."
        assert row.citations == [{"n": 1, "node_id": "node-1", "file_name": "ops.pdf"}]
        assert row.rated_by == "owner-tok" and row.reason is None and row.comment is None

    def test_changing_the_rating_updates_the_same_row(self, client, db):
        assert _put(client).status_code == 200
        r = _put(client, rating=-1, question="edited?", reason="wrong_citation",
                 comment=" The page is wrong ")
        assert r.status_code == 200
        (row,) = _rows(db)
        assert row.rating == -1 and row.reason == "wrong_citation" and row.comment == "The page is wrong"
        assert row.question == "Who runs the backups?"      # first stored text kept
        assert row.updated_at >= row.created_at

    def test_down_without_reason_then_reason_added(self, client, db):
        # The person may close the reason question; answering it later updates the row.
        assert _put(client, rating=-1).status_code == 200
        assert _rows(db)[0].reason is None
        assert _put(client, rating=-1, reason="missing_info").status_code == 200
        (row,) = _rows(db)
        assert row.reason == "missing_info"

    def test_back_to_thumbs_up_clears_the_reason(self, client, db):
        _put(client, rating=-1, reason="other", comment="meh")
        assert _put(client, rating=1).status_code == 200
        (row,) = _rows(db)
        assert (row.rating, row.reason, row.comment) == (1, None, None)

    def test_another_answer_is_another_row(self, client, db):
        _put(client)
        _put(client, aid=str(uuid.uuid4()), rating=-1)
        assert [r.rating for r in _rows(db)] == [1, -1]

    @pytest.mark.parametrize("folder", [8, 999])
    def test_other_persons_or_missing_folder_is_404(self, client, db, folder):
        r = _put(client, folder=folder)
        assert r.status_code == 404
        assert _rows(db) == [] and "theirs" not in r.text

    @pytest.mark.parametrize("change", [
        {"rating": 0}, {"rating": 2}, {"rating": "up"},
        {"rating": -1, "reason": "too_slow"},
        {"rating": 1, "reason": "other"},
        {"rating": 1, "comment": "nice"},
        {"rating": -1, "comment": "x" * 1001},
        {"answer": "x" * 20001},
        {"answer": ""}, {"question": ""},
        {"citations": [{"n": 0, "node_id": "a"}]},
        {"citations": [{"n": 1, "node_id": "a"}] * 21},
        {"citations": [{"n": 1, "node_id": "a", "text": "extra"}]},
        {"answer_owner": "sub:someone-else"},
    ])
    def test_invalid_rating_is_422_and_nothing_stored(self, client, db, change):
        assert _put(client, **change).status_code == 422
        assert _rows(db) == []

    def test_answer_id_must_be_a_uuid(self, client, db):
        assert _put(client, aid="not-a-uuid").status_code == 422

    def test_blank_comment_is_no_comment(self, client, db):
        assert _put(client, rating=-1, reason="other", comment="   ").status_code == 200
        assert _rows(db)[0].comment is None


def _add(S, question, rating, *, folder=7, reason=None, comment=None, ago_days=0):
    at = datetime.now(timezone.utc) - timedelta(days=ago_days)
    with S() as s:
        s.add(AnswerFeedback(folder_id=folder, answer_id=uuid.uuid4(), question=question,
                             answer="ans", citations=[], rating=rating, reason=reason,
                             comment=comment, created_at=at, updated_at=at))
        s.commit()


class TestAnalytics:
    def test_counts_per_question_and_reason(self, db):
        _add(db, "backups?", 1)
        _add(db, "backups?", -1, reason="wrong_answer")
        _add(db, "backups?", -1)
        _add(db, "leave?", -1, reason="missing_info", comment="no 2024 policy")
        _add(db, "leave?", -1, reason="missing_info")
        out = fdb.analytics(days=30)
        assert (out["up"], out["down"]) == (1, 4)
        assert out["reasons"] == {"wrong_answer": 1, "missing_info": 2, "none": 1}
        qs = {q["query"]: q for q in out["queries"]}
        assert (qs["backups?"]["up"], qs["backups?"]["down"]) == (1, 2)
        assert qs["backups?"]["reasons"] == {"wrong_answer": 1, "none": 1}
        assert qs["leave?"]["reasons"] == {"missing_info": 2}

    def test_recent_thumbs_down_newest_first(self, db):
        _add(db, "old", -1, reason="other", ago_days=3)
        _add(db, "liked", 1)
        _add(db, "new", -1, reason="missing_info", comment="no 2024 policy", ago_days=1)
        out = fdb.analytics(days=30)
        assert [(d["query"], d["reason"], d["comment"]) for d in out["recent_down"]] == [
            ("new", "missing_info", "no 2024 policy"), ("old", "other", None)]

    def test_scope_and_window(self, db):
        _add(db, "mine", -1, folder=7)
        _add(db, "theirs", -1, folder=8)
        _add(db, "too old", -1, folder=7, ago_days=40)
        assert [q["query"] for q in fdb.analytics(days=30, folder_ids={7})["queries"]] == ["mine"]
        assert [q["query"] for q in fdb.analytics(days=30, folder_id=8)["queries"]] == ["theirs"]
        assert fdb.analytics(days=30, folder_ids=set())["down"] == 0
        assert fdb.analytics(days=90, folder_ids={7})["down"] == 2

    def test_empty(self, db):
        assert fdb.analytics(days=30) == {"up": 0, "down": 0, "reasons": {}, "queries": [],
                                          "recent_down": []}

    def test_analytics_route_returns_own_ratings(self, client, db):
        _add(db, "mine", 1, folder=7)
        _add(db, "theirs", -1, folder=8)
        with patch("db.query_log_db.QueryLogDB.analytics", return_value={"total": 0}), \
             patch("db.cached_folderdb.CachedFolderDB.get_by_user_token",
                   side_effect=lambda tok, use_cache=True: [f for f in FOLDERS.values()
                                                            if f.user_token == tok]):
            fb = client.get("/api/admin/analytics").json()["data"]["feedback"]
        assert (fb["up"], fb["down"]) == (1, 0)
        assert [q["query"] for q in fb["queries"]] == ["mine"]
