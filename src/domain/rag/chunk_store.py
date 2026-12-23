"""Write one file's chunks into a folder's pgvector table in a single transaction.

The previous write path was three separate steps: delete the file's old rows,
``PGVectorStore.add`` the new ones, then re-segment them with CKIP to fill the
full-text column. Between the first two the file had no chunks at all, and
between the last two its new rows had a NULL search vector (and stayed that way
if CKIP failed, which was only logged). Re-indexing a file therefore made it
briefly — or permanently — invisible to search.

``replace_file_chunks`` computes everything first (embeddings are passed in,
segmentation runs before the transaction) and then, in ONE transaction, deletes
the file's old rows and inserts the new ones with their ``text_search_tsv``
already set. Readers see either the old version or the new one.

The search vector of a leaf is built from its retrieval text (prefix +
breadcrumb + original text, see chunk_identity), not from the displayed text.
Parents get no search vector: they exist only so auto-merge can fetch them, and
a parent's text is a superset of its leaves, so keyword hits on it would only
crowd out the leaves.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional, Sequence

from sqlalchemy import text

from src.log import get_api_logger

logger = get_api_logger()

TSV_COLUMN = "text_search_tsv"

# A chunk a person edited in the console carries ``edited_at`` in its metadata (chunk_edit).
EDITED_SQL = "(metadata_->>'edited_at') IS NOT NULL"


def detach_generated_tsv(conn, table: str) -> bool:
    """Turn llama-index's GENERATED ``text_search_tsv`` into a plain column we write.

    Postgres forbids writing a STORED GENERATED column, and its expression only sees
    the displayed text. ``DROP EXPRESSION`` takes an exclusive lock, so it runs only
    when the column is still generated (checked first). Returns True when it detached.
    """
    generated = conn.execute(
        text(
            "SELECT a.attgenerated FROM pg_attribute a "
            "JOIN pg_class c ON c.oid = a.attrelid "
            "WHERE c.relname = :t AND a.attname = :col AND NOT a.attisdropped"
        ),
        {"t": table, "col": TSV_COLUMN},
    ).scalar()
    if generated in ("s", b"s"):
        conn.execute(text(f'ALTER TABLE "{table}" ALTER COLUMN {TSV_COLUMN} DROP EXPRESSION IF EXISTS'))
        return True
    return False


def fetch_reusable(vector_store: Any, file_id: str, engine: Any = None,
                   table: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Existing leaves of a file keyed by chunk_hash, with what can be reused on re-index:
    ``{hash: {"context_prefix", "ctx_key", "emb_key", "embedding"}}``.

    Rows indexed before chunk hashes existed are ignored (nothing to match). A missing
    table (first index) or any read error returns {} — reuse is an optimisation only.
    """
    from src.domain.rag.chunk_lookup import ChunkLookup

    try:
        engine = engine or ChunkLookup._get_engine(vector_store)
        table = table or ChunkLookup._get_table_name(vector_store)
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT metadata_->>'chunk_hash', metadata_->>'context_prefix', "
                    "metadata_->>'ctx_key', metadata_->>'emb_key', embedding::text "
                    f'FROM "{table}" WHERE metadata_->>\'file_id\' = :fid '
                    "AND metadata_->>'node_role' = 'leaf' "
                    "AND metadata_->>'chunk_hash' IS NOT NULL"
                ),
                {"fid": str(file_id)},
            ).fetchall()
    except Exception as e:
        logger.debug(f"[CHUNK_STORE] nothing reusable for file {file_id}: {e}")
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for chash, prefix, ctx_key, emb_key, emb_text in rows:
        try:
            embedding = json.loads(emb_text) if emb_text else None
        except ValueError:
            embedding = None
        out[chash] = {"context_prefix": prefix or "", "ctx_key": ctx_key,
                      "emb_key": emb_key, "embedding": embedding}
    return out


def _vector_literal(embedding: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in embedding) + "]"


def build_rows(
    vector_store: Any,
    nodes: Sequence[Any],
    search_texts: Dict[str, str],
) -> List[Dict[str, Any]]:
    """Rows for INSERT. Metadata is serialized exactly like PGVectorStore.add does, so the
    query side rebuilds the nodes unchanged. ``search_texts`` maps leaf node_id ->
    text for the search vector (already segmented when CKIP is on); others get NULL."""
    from llama_index.core.schema import MetadataMode
    from llama_index.core.vector_stores.utils import node_to_metadata_dict

    flat = getattr(vector_store, "flat_metadata", False)
    rows = []
    for node in nodes:
        emb = node.get_embedding()
        rows.append({
            "node_id": node.node_id,
            "text": node.get_content(metadata_mode=MetadataMode.NONE),
            "meta": json.dumps(node_to_metadata_dict(node, remove_text=True, flat_metadata=flat)),
            "emb": _vector_literal(emb),
            "tsv": search_texts.get(node.node_id),
        })
    return rows


def replace_file_chunks(
    vector_store: Any,
    file_id: str,
    nodes: Sequence[Any],
    search_texts: Dict[str, str],
    text_search_config: str = "simple",
    segment: Optional[Callable[[List[str]], List[str]]] = None,
    engine: Any = None,
    table: Optional[str] = None,
    segmenter_name: Optional[str] = None,
    report: Optional[Dict[str, Any]] = None,
) -> int:
    """Atomically replace every row of ``file_id`` with ``nodes``. Returns rows written.

    ``report`` (optional) receives ``edited_replaced``: how many of the removed rows
    were chunks a person had edited in the console (chunk_edit), so the caller can say
    that their edits are gone.

    ``segment`` (segmented mode, ``text_search_config == 'simple'``) is the configured
    segmenter's ``segment_batch`` (``text_segmenter.get_segmenter()``: CKIP, jieba or
    bigram — the same one Rebuild FTS uses); it maps search texts to space-joined
    tokens before the transaction, and Postgres then tokenizes them with
    ``text_search_config``. ``segmenter_name`` is recorded on a new folder's table
    (see ``vector_store_manager.stamp_new_table``) so the console can tell which
    segmenter built its keyword index. Blocking: run it off the event loop.
    """
    from src.domain.rag.chunk_lookup import ChunkLookup

    init = getattr(vector_store, "_initialize", None)
    if callable(init):
        init()  # creates the table (and extension) on a folder's first write
    engine = engine or ChunkLookup._get_engine(vector_store)
    table = table or ChunkLookup._get_table_name(vector_store)

    if segment is not None and search_texts:
        ids = list(search_texts)
        segmented = segment([search_texts[i] for i in ids])
        search_texts = dict(zip(ids, segmented))
    rows = build_rows(vector_store, nodes, search_texts)

    meta_type = "jsonb" if getattr(vector_store, "use_jsonb", False) else "json"
    insert_sql = text(
        f'INSERT INTO "{table}" (text, metadata_, node_id, embedding, {TSV_COLUMN}) '
        f"VALUES (:text, CAST(:meta AS {meta_type}), :node_id, CAST(:emb AS vector), "
        f"to_tsvector(CAST(:cfg AS regconfig), CAST(:tsv AS text)))"
    )
    for r in rows:
        r["cfg"] = text_search_config

    with engine.connect() as conn:
        if detach_generated_tsv(conn, table):
            conn.commit()
            logger.info(f"[CHUNK_STORE] {table}.{TSV_COLUMN} is now written by the indexer")
    with engine.begin() as conn:  # one transaction: old rows out, new rows in
        gone = conn.execute(
            text(f"DELETE FROM \"{table}\" WHERE metadata_->>'file_id' = :fid "
                 f"RETURNING {EDITED_SQL}"),
            {"fid": str(file_id)},
        ).fetchall()
        removed = len(gone)
        if report is not None:
            report["edited_replaced"] = sum(1 for (edited,) in gone if edited)
        if rows:
            conn.execute(insert_sql, rows)
        if segment is not None and segmenter_name:
            from src.domain.rag.vector_store_manager import stamp_new_table
            stamp_new_table(conn, table, segmenter_name, file_id)
    logger.info(
        f"[CHUNK_STORE] file {file_id}: replaced {removed} row(s) with {len(rows)} in {table}"
    )
    return len(rows)
