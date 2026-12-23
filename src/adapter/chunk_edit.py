"""Edit one chunk from the console (#86): new text and context sentence, re-embedded and
re-keyworded on the spot, so search finds the new text right away.

The new vector must live in the same space as the file's other vectors: the edit is
refused when the embedding model configured now is not the one the file was indexed
with (``FileIndices.embedding_model``), when the row was embedded under another
embedding key (model + passage prefix), or when the new vector's length differs from
the stored one. The write itself is src/domain/rag/chunk_edit.py.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional, TYPE_CHECKING

from src.adapter.db_offload import run_db
from src.domain.rag.chunk_edit import ChunkEditError, edited_metadata, read_leaf, write_edit
from src.domain.rag.chunk_identity import compose_retrieval_text, embedding_key
from src.domain.rag.text_clean import clean_text
from src.log import get_adapter_logger, log_op

if TYPE_CHECKING:
    from src.adapter.rag_context import RAGContext

logger = get_adapter_logger()


def _model_changed(recorded: Optional[str], configured: Optional[str]) -> ChunkEditError:
    return ChunkEditError(
        "embedding_model_changed",
        f"This file was indexed with the embedding model {recorded or '(not recorded)'}, "
        f"but {configured or '(none)'} is configured now. Re-index the file before editing "
        "its chunks.")


class ChunkEditService:
    """Edits one leaf of an indexed file (see the module docstring)."""

    def __init__(self, ctx: "RAGContext"):
        self._ctx = ctx

    async def edit_chunk(self, *, folder: Any, file_id: str, node_id: str, text: str,
                         context: str, editor: Optional[str]) -> Dict[str, Any]:
        ctx = self._ctx
        text = clean_text(text or "")
        context = clean_text(context or "").strip()
        if not text.strip():
            raise ChunkEditError("empty_text", "A chunk's text cannot be empty.", 422)

        record = await run_db(ctx.indexing_service.get_index_for_file, file_id)
        if record is None or getattr(record, "folder_id", None) != folder.id:
            raise ChunkEditError("chunk_not_found", f"Chunk {node_id} not found", 404)
        if getattr(record, "status", None) != "indexed":
            raise ChunkEditError("file_not_indexed", "The file is not indexed right now.")
        if record.embedding_model != ctx.model_name or (
                record.embedding_dimension and int(record.embedding_dimension) != int(ctx.embed_dim)):
            raise _model_changed(record.embedding_model, ctx.model_name)

        from src.domain.rag.chunk_lookup import ChunkLookup

        store = ctx.get_vector_store(folder.id, folder.user_token, folder=folder)
        engine, table = ChunkLookup._get_engine(store), ChunkLookup._get_table_name(store)
        found = await asyncio.to_thread(read_leaf, engine, table, str(file_id), node_id)
        if found is None:
            raise ChunkEditError("chunk_not_found", f"Chunk {node_id} not found", 404)
        _old_text, meta, dims = found

        indexer = ctx.indexer
        embed_model = indexer.embed_model()
        key = embedding_key(embed_model)
        if meta.get("emb_key") and meta["emb_key"] != key:
            raise _model_changed(record.embedding_model, ctx.model_name)

        # What indexing would embed for this text: the breadcrumb rebuilt from the file
        # name and headings, then breadcrumb and context shortened to fit the window.
        file_name = meta.get("file_name") or ""
        crumb = await asyncio.to_thread(indexer.leaf_breadcrumb, file_name, meta.get("headings"))
        prefix, crumb = await asyncio.to_thread(indexer.fit_leaf, context, crumb, text)
        search_text = compose_retrieval_text(prefix, crumb, text)

        from src.domain.rag.embedding.batch_exec import _embed_batch_with_retry

        [vector] = await _embed_batch_with_retry(embed_model, [search_text], file_name, 0, 1, 1)
        if len(vector) != dims or len(vector) != int(ctx.embed_dim):
            raise ChunkEditError(
                "embedding_dimension_mismatch",
                f"The embedding model returned {len(vector)} dimensions; this file's vectors "
                f"have {dims}. Re-index the file before editing its chunks.")

        from src.domain.rag.hybrid_search import configured_text_search_config

        cfg = configured_text_search_config()
        keyword_text = search_text
        if cfg == "simple":  # segmented mode: the same segmenter as indexing and Rebuild FTS
            from src.domain.rag.text_segmenter import get_segmenter
            [keyword_text] = await asyncio.to_thread(get_segmenter().segment_batch, [search_text])

        new_meta = edited_metadata(meta, prefix=prefix, crumb=crumb, emb_key=key, editor=editor,
                                   flat=getattr(store, "flat_metadata", False))
        written = await asyncio.to_thread(
            lambda: write_edit(engine, table, file_id=str(file_id), node_id=node_id, text=text,
                               meta=new_meta, embedding=vector, search_text=keyword_text,
                               text_search_config=cfg,
                               use_jsonb=getattr(store, "use_jsonb", False)))
        if not written:
            raise ChunkEditError("chunk_not_found",
                                 f"Chunk {node_id} not found (the file was re-indexed)", 404)

        # Cached search results may hold the old text; the query engine is rebuilt too.
        await run_db(ctx.indexing_service.invalidate_folder_caches, folder.id)
        ctx.invalidate_query_engine_cache(folder.id)
        log_op(logger, "CHUNK_EDIT", folder_id=folder.id, file_id=file_id,
               msg=f"chunk {node_id} edited ({len(text)} chars, context {len(prefix)} chars)")
        return {
            "node_id": node_id,
            "text": text,
            "context": prefix or None,
            "context_shortened": prefix != context,
            "edited_at": new_meta.get("edited_at"),
            "edited_by": new_meta.get("edited_by"),
        }
