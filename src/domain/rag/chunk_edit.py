"""Edit one stored chunk in place: its text and its context sentence (#86).

The edit is written into the chunk's own row of the folder's vector table, the row
indexing wrote (no separate override store). In one transaction the row gets:

- ``text``: the new text (what every read path shows);
- ``embedding``: the embedding of the new retrieval text (context + breadcrumb + text,
  chunk_identity.compose_retrieval_text), made by the same embedding model as the rest
  of the file — the caller refuses the edit when the configured model differs;
- ``text_search_tsv``: the keyword vector of that same retrieval text, segmented like
  indexing does;
- ``metadata_``: ``context_prefix`` and ``breadcrumb`` as fitted to the embedding window,
  ``edited_at`` / ``edited_by``, and no ``chunk_hash``. Without a content hash a later
  re-index never reuses this row's prefix or vector for the original text
  (chunk_store.fetch_reusable matches on it).

The parent that auto-merging may return instead of the leaf is the ordered join of its
leaves' texts (hierarchy.build_hierarchy), so its text is rebuilt from the current
leaves in the same transaction: a merged result shows the edited text too.

Re-indexing the file replaces every row, edits included (chunk_store reports how many).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from sqlalchemy import text as sql

from src.domain.rag.chunk_identity import LEAF_ONLY_SQL
from src.domain.rag.chunk_store import EDITED_SQL, TSV_COLUMN, _vector_literal, detach_generated_tsv

EDITED_AT = "edited_at"
EDITED_BY = "edited_by"


class ChunkEditError(Exception):
    """An edit that cannot be made; ``code`` is the API error code, ``status`` its HTTP status."""

    def __init__(self, code: str, message: str, status: int = 409):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def read_leaf(engine, table: str, file_id: str, node_id: str) -> Optional[Tuple[str, Dict[str, Any], int]]:
    """(text, metadata, vector dimension) of one leaf of the file, or None."""
    with engine.connect() as conn:
        row = conn.execute(sql(
            f'SELECT text, metadata_, vector_dims(embedding) FROM "{table}" '
            f"WHERE node_id = :nid AND metadata_->>'file_id' = :fid AND {LEAF_ONLY_SQL}"),
            {"nid": node_id, "fid": str(file_id)}).first()
    if row is None:
        return None
    meta = row[1] if isinstance(row[1], dict) else json.loads(row[1] or "{}")
    return row[0] or "", meta, int(row[2] or 0)


def edited_metadata(meta: Mapping[str, Any], *, prefix: str, crumb: str, emb_key: str,
                    editor: Optional[str], flat: bool = False,
                    now: Optional[datetime] = None) -> Dict[str, Any]:
    """The row's metadata after the edit, serialized the way indexing writes it
    (the node in ``_node_content`` and the top-level keys stay in step)."""
    from llama_index.core.vector_stores.utils import metadata_dict_to_node, node_to_metadata_dict

    node = metadata_dict_to_node(dict(meta))
    m = node.metadata
    if prefix:
        m["context_prefix"] = prefix
    else:
        m.pop("context_prefix", None)
    if crumb:
        m["breadcrumb"] = crumb
    else:
        m.pop("breadcrumb", None)
    m.pop("chunk_hash", None)  # never reused by a re-index (see the module docstring)
    m["emb_key"] = emb_key
    m[EDITED_AT] = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    if editor:
        m[EDITED_BY] = editor
    else:
        m.pop(EDITED_BY, None)
    return node_to_metadata_dict(node, remove_text=True, flat_metadata=flat)


def _joined_children(conn, table: str, child_ids: Sequence[str]) -> Optional[str]:
    rows = conn.execute(sql(f'SELECT node_id, text FROM "{table}" WHERE node_id = ANY(:ids)'),
                        {"ids": list(child_ids)}).fetchall()
    texts = dict(rows)
    parts: List[str] = [texts[c] or "" for c in child_ids if c in texts]
    return "\n\n".join(parts) if parts else None


def write_edit(engine, table: str, *, file_id: str, node_id: str, text: str,
               meta: Mapping[str, Any], embedding: Sequence[float], search_text: str,
               text_search_config: str = "simple", use_jsonb: bool = False) -> bool:
    """Write the edited leaf and rebuild its parent's text, in one transaction.

    ``search_text`` is what goes into the keyword vector (already segmented in
    segmented mode). Returns False when the leaf is gone (the file was re-indexed or
    deleted meanwhile); nothing is written then."""
    with engine.connect() as conn:
        if detach_generated_tsv(conn, table):
            conn.commit()
    meta_type = "jsonb" if use_jsonb else "json"
    with engine.begin() as conn:
        n = conn.execute(sql(
            f'UPDATE "{table}" SET text = :text, metadata_ = CAST(:meta AS {meta_type}), '
            f"embedding = CAST(:emb AS vector), "
            f"{TSV_COLUMN} = to_tsvector(CAST(:cfg AS regconfig), CAST(:tsv AS text)) "
            f"WHERE node_id = :nid AND metadata_->>'file_id' = :fid AND {LEAF_ONLY_SQL}"),
            {"text": text, "meta": json.dumps(meta), "emb": _vector_literal(embedding),
             "cfg": text_search_config, "tsv": search_text, "nid": node_id,
             "fid": str(file_id)}).rowcount
        if not n:
            return False
        parent_id = meta.get("parent_node_id")
        if parent_id:
            row = conn.execute(sql(
                f"SELECT metadata_->'children_node_ids' FROM \"{table}\" "
                f"WHERE node_id = :pid AND metadata_->>'node_role' = 'parent'"),
                {"pid": parent_id}).first()
            children = row[0] if row else None
            if isinstance(children, str):
                children = json.loads(children)
            joined = _joined_children(conn, table, children) if children else None
            if joined is not None:
                conn.execute(sql(f'UPDATE "{table}" SET text = :t WHERE node_id = :pid'),
                             {"t": joined, "pid": parent_id})
    return True


def edited_counts(engine, table: str) -> Dict[str, int]:
    """``{file_id: number of edited chunks}`` for a folder's table ({} when it has none
    or the table does not exist yet)."""
    with engine.connect() as conn:
        exists = conn.execute(sql("SELECT to_regclass(:t) IS NOT NULL"),
                              {"t": '"' + table.replace('"', '""') + '"'}).scalar()
        if not exists:
            return {}
        rows = conn.execute(sql(
            f"SELECT metadata_->>'file_id', count(*) FROM \"{table}\" "
            f"WHERE {EDITED_SQL} GROUP BY 1")).fetchall()
    return {fid: int(n) for fid, n in rows if fid}
