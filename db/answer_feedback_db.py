"""AnswerFeedback persistence: rate a console answer, and the ratings for Analytics (#20).

``rate`` is an upsert on (folder_id, answer_id): rating the same answer again changes
the rating, reason and comment of its one row (never a second row); the question,
answer and citations keep what was stored first. ``analytics`` aggregates the ratings
of a time window, scoped like the query analytics (one folder, or a set of folders).
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional

from sqlalchemy import case, func

from .db import AnswerFeedback, Session

# Thumbs-down reasons the console offers; NULL = the person closed the question.
REASONS = ("wrong_answer", "missing_info", "wrong_citation", "other")
NO_REASON = "none"


def rate(*, folder_id: int, answer_id: uuid.UUID, question: str, answer: str,
         citations: List[Dict[str, Any]], rating: int, reason: Optional[str],
         comment: Optional[str], rated_by: Optional[str]) -> Dict[str, Any]:
    """Store a rating of one answer; returns the stored row as a dict."""
    now = datetime.now(timezone.utc)
    with Session() as s:
        dialect = s.get_bind().dialect.name
        if dialect == "postgresql":
            from sqlalchemy.dialects.postgresql import insert
        else:
            from sqlalchemy.dialects.sqlite import insert
        stmt = insert(AnswerFeedback).values(
            folder_id=folder_id, answer_id=answer_id, question=question, answer=answer,
            citations=citations, rating=rating, reason=reason, comment=comment,
            rated_by=rated_by, created_at=now, updated_at=now)
        stmt = stmt.on_conflict_do_update(
            index_elements=["folder_id", "answer_id"],
            set_={"rating": rating, "reason": reason, "comment": comment,
                  "rated_by": rated_by, "updated_at": now})
        s.execute(stmt)
        s.commit()
        row = (s.query(AnswerFeedback)
               .filter_by(folder_id=folder_id, answer_id=answer_id).one())
        return _row(row)


def _iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt is not None else None


def _row(r: AnswerFeedback) -> Dict[str, Any]:
    return {"answer_id": str(r.answer_id), "folder_id": r.folder_id, "rating": r.rating,
            "reason": r.reason, "comment": r.comment,
            "created_at": _iso(r.created_at), "updated_at": _iso(r.updated_at)}


def analytics(folder_id: Optional[int] = None, days: int = 30,
              folder_ids: Optional[Iterable[int]] = None, top: int = 10) -> Dict[str, Any]:
    """Ratings of the window: totals, thumbs-down reasons, per-question counts and the
    latest thumbs-down.

    ``folder_id`` limits to one folder; ``folder_ids`` (not None) to a set of folders
    (the console's per-owner scope), like QueryLogDB.analytics. Returns
    {up, down, reasons: {reason: n}, queries: [{query, up, down, reasons}],
    recent_down: [{query, folder_id, reason, comment, answer, at}]}; ``reasons``
    counts thumbs-down only, ``"none"`` for those without a reason.
    """
    since = datetime.now(timezone.utc) - timedelta(days=days)
    scope_ids = list(folder_ids) if folder_ids is not None else None
    F = AnswerFeedback
    with Session() as s:
        def scoped(q):
            q = q.filter(F.created_at >= since)
            if folder_id is not None:
                q = q.filter(F.folder_id == folder_id)
            if scope_ids is not None:
                q = q.filter(F.folder_id.in_(scope_ids))
            return q

        reason_key = func.coalesce(F.reason, NO_REASON)
        up_n = func.sum(case((F.rating > 0, 1), else_=0))
        down_n = func.sum(case((F.rating < 0, 1), else_=0))

        up, down = scoped(s.query(up_n, down_n)).one()
        reasons = dict(scoped(s.query(reason_key, func.count(F.id)).filter(F.rating < 0))
                       .group_by(reason_key).all())

        q_rows = (scoped(s.query(F.question, up_n.label("up"), down_n.label("down")))
                  .group_by(F.question)
                  .order_by(func.count(F.id).desc(), func.max(F.updated_at).desc())
                  .limit(top).all())
        names = [r[0] for r in q_rows]
        per_q: Dict[str, Dict[str, int]] = {n: {} for n in names}
        if names:
            for q, rk, n in (scoped(s.query(F.question, reason_key, func.count(F.id))
                                    .filter(F.rating < 0, F.question.in_(names)))
                             .group_by(F.question, reason_key).all()):
                per_q[q][rk] = int(n)

        recent = (scoped(s.query(F)).filter(F.rating < 0)
                  .order_by(F.updated_at.desc(), F.id.desc()).limit(top).all())

        return {
            "up": int(up or 0), "down": int(down or 0),
            "reasons": {k: int(v) for k, v in reasons.items()},
            "queries": [{"query": r[0], "up": int(r[1] or 0), "down": int(r[2] or 0),
                         "reasons": per_q[r[0]]} for r in q_rows],
            "recent_down": [{"query": r.question, "folder_id": r.folder_id, "reason": r.reason,
                             "comment": r.comment, "answer": r.answer,
                             "at": _iso(r.updated_at)} for r in recent],
        }
