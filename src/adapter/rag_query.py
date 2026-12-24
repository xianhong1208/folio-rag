
"""RAG query service — flat hybrid (REST) and agentic (MCP) query interfaces.

Shares RAGContext's reranker / vector_store_manager / query_engines cache.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, Optional, TYPE_CHECKING

from src.adapter.model import RAGQueryResult
from src.config.config_manager import Config
from src.domain.exceptions import (
    DomainException,
    QueryExecutionError,
)
from src.domain.rag.auto_merging import AutoMergingRetriever
from src.domain.rag.doc_filter import DocumentFilter, resolve_file_ids
from src.domain.rag.hybrid_search import SearchSettings, cache_fingerprint
from src.domain.rag.merge_plan import MERGE_DISABLED
from src.domain.rag.query_engine import QueryEngine
from src.infrastructure.cache.cache_service import CacheKeys, CacheService, CacheTTL
from src.log import get_adapter_logger, log_err, log_op

if TYPE_CHECKING:
    from src.adapter.rag_context import RAGContext

logger = get_adapter_logger()


def _merge_threshold(ctx: "RAGContext", auto_merge: Optional[bool]) -> float:
    """Merge threshold for this request: the configured one, or "never" when
    auto-merge is off (per request via ``auto_merge``, else per config)."""
    enabled = ctx.auto_merging_enabled if auto_merge is None else bool(auto_merge)
    return ctx.merge_threshold if enabled else MERGE_DISABLED


# Global query concurrency gate (REST + MCP), capped at
# rag.retrieval.max_concurrent_queries; excess queries queue rather than drop.
# Lazily created because it must be built inside the event loop.
_query_semaphore: Optional[asyncio.Semaphore] = None


def _get_query_semaphore() -> asyncio.Semaphore:
    global _query_semaphore
    if _query_semaphore is None:
        try:
            limit = Config.get_config_model().rag.retrieval.max_concurrent_queries
        except Exception:
            limit = 8
        _query_semaphore = asyncio.Semaphore(limit)
        logger.info(f"Query concurrency gate initialized (max_concurrent_queries={limit})")
    return _query_semaphore


async def _log_query(*, query: str, folder_id: int, token: Optional[str], result_count: int,
                     latency_ms: int, top_score: Optional[float]) -> None:
    """Record an MCP search in QueryLog (analytics / knowledge gaps), off the event
    loop and best-effort: a telemetry failure never affects the search."""
    try:
        from db.query_log_db import QueryLogDB
        from src.log import mask_token

        await asyncio.to_thread(
            QueryLogDB.record, query=query, folder_id=folder_id, result_count=result_count,
            latency_ms=latency_ms, token_prefix=mask_token(token) if token else None,
            top_score=top_score)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"query log skipped: {e}")


# QueryLog writes still in flight. The MCP search answers without waiting for its
# log row (a thread-pool DB insert); the set keeps each task referenced until done.
_pending_logs: "set[asyncio.Task]" = set()


def _log_query_later(**kw) -> None:
    """Schedule _log_query without awaiting it (keeps the insert off the response)."""
    task = asyncio.ensure_future(_log_query(**kw))
    _pending_logs.add(task)
    task.add_done_callback(_pending_logs.discard)


async def flush_query_logs() -> None:
    """Wait for every scheduled QueryLog write (tests; graceful shutdown)."""
    while _pending_logs:
        await asyncio.gather(*list(_pending_logs), return_exceptions=True)


class RAGQueryService:
    """Service handling REST flat hybrid query and agentic MCP query."""

    def __init__(self, ctx: "RAGContext"):
        self._ctx = ctx

    def _engine_for(self, folder_id: int, vector_store) -> QueryEngine:
        """The folder's cached QueryEngine (built on first use).

        Safe to share between concurrent requests: it holds only the store, its
        index and the reranker — per-request settings are passed to each call.
        The cache is cleared when the reranker or embedding changes.
        """
        key = f"{folder_id}"
        engine = self._ctx.query_engines.get(key)
        if engine is None:
            engine = QueryEngine(vector_store=vector_store, reranker=self._ctx.reranker)
            self._ctx.query_engines[key] = engine
        return engine

    async def query_rag(
        self,
        query: str,
        folder_id: int,
        token: str,
        top_k: int = 5,
        similarity_cutoff: float = 0.7,
        use_cache: bool = True,
        sparse_top_k: Optional[int] = None,
        hybrid_alpha: Optional[float] = None,
        auto_merge: Optional[bool] = None,
        filters: Optional[DocumentFilter] = None,
    ) -> RAGQueryResult:
        """Hybrid retrieval (vector + BM25) with optional rerank and result cache.

        Performance: cache hit < 1ms; cache miss 100-800ms (depending on index
        size); cache TTL 5 minutes.

        Args:
            query: Query string.
            folder_id: Folder to search.
            token: User token (access control).
            top_k: Return the top K results (post-rerank top when the reranker is enabled).
            similarity_cutoff: Similarity threshold; ignored when the reranker is enabled.
            use_cache: Whether to use the result cache (False = force retrieval).
            sparse_top_k: Number of BM25 candidates; None = config default.
            hybrid_alpha: Deprecated and ignored (fusion is rank-based); kept for
                API compatibility.
            auto_merge: Merge hit leaves into their section for this request;
                None = follow ``rag.retrieval.auto_merging.enabled``.
            filters: A document filter (tags, metadata, type, dates…): only chunks
                of this folder's matching files are searched. No match = no results.

        Returns:
            RAGQueryResult (query / results / total_results / retrieval_time_ms).
        """
        ctx = self._ctx

        try:
            folder = ctx.indexing_service.get_folder(folder_id, token)
            # The folder is the caller's (get_folder checked it), and the filter is
            # scoped to it and to the caller: it can only narrow the search.
            file_ids = await asyncio.to_thread(
                resolve_file_ids, filters, owner=token, folder_id=folder_id)
            if file_ids is not None and not file_ids:
                return RAGQueryResult(query=query, results=[], total_results=0)
            settings = SearchSettings.from_config(
                top_k=top_k, similarity_cutoff=similarity_cutoff, sparse_top_k=sparse_top_k,
                file_ids=file_ids)
            merge_threshold = _merge_threshold(ctx, auto_merge)

            cache_key = None
            cache = CacheService.get_instance()

            if use_cache:
                query_fingerprint = cache_fingerprint(
                    query, settings, reranker=ctx.reranker, merge_threshold=merge_threshold,
                    filter_key=filters.fingerprint() if file_ids is not None else None)
                cache_key = CacheKeys.rag_query(folder_id, query_fingerprint)
                cached_result = cache.get(cache_key)

                if cached_result is not None:
                    logger.debug(f"RAG query cache HIT: {cache_key}")
                    return cached_result

                logger.debug(f"RAG query cache MISS: {cache_key}")

            vector_store = ctx.get_vector_store(folder_id, token)

            query_engine = self._engine_for(folder_id, vector_store)
            async with _get_query_semaphore():
                search_results, outcome = await query_engine.asearch(
                    query, settings, merge_threshold=merge_threshold)

            # Backfill folder_name if missing (backward compat)
            for res in search_results:
                if res.metadata.folder_name is None:
                    res.metadata.folder_name = folder.name

            log_op(
                logger, "QUERY_DONE",
                folder_id=folder_id, token=token,
                msg=f"{len(search_results)} results above threshold={similarity_cutoff}",
            )

            result = RAGQueryResult(
                query=query,
                results=search_results,
                total_results=len(search_results),
                top_score=outcome.top_score,
                not_indexed=outcome.not_indexed is True,
            )

            # A degraded result (reranker down) must not be served from cache once
            # the reranker is back; nor an empty one from a folder not indexed yet.
            if use_cache and cache_key and not outcome.rerank_failed and not result.not_indexed:
                cache.set(cache_key, result, ttl=CacheTTL.QUERY_RESULT)
                logger.debug(f"Cached query result: {cache_key}")

            return result

        except DomainException:
            raise
        except Exception as e:
            log_err(logger, "QUERY_FAIL", e, folder_id=folder_id, token=token)
            raise QueryExecutionError(
                query=query, reason=str(e), folder_id=folder_id
            )

    async def search_across(self, req, *, owner) -> Dict[str, Any]:
        """Search several of the caller's folders at once, as passages or documents
        (src/domain/rag/doc_search.py; POST /api/search). ``owner`` is the caller's
        owner key, or doc_filter.ALL_FOLDERS in open mode. Only wiring lives here."""
        from src.domain.rag import doc_search as DS
        from src.domain.rag.chunk_identity import configured_embedding

        ctx = self._ctx
        passages = req.group_by != DS.GROUP_DOCUMENT
        settings = SearchSettings.from_config(top_k=req.top_k if passages else None)
        try:
            max_folders = int(Config.get_config_model().rag.retrieval.max_search_folders)
        except Exception:  # noqa: BLE001
            max_folders = DS.DEFAULT_MAX_FOLDERS

        def _searcher(folder):
            store = ctx.vector_store_manager.get_or_create(
                folder_id=folder.id, vector_table_uuid=folder.vector_table_uuid)
            return self._engine_for(folder.id, store).searcher

        async def _one(folder, top_k):
            return await self.query_rag(
                query=req.query, folder_id=folder.id, token=folder.owner, top_k=top_k,
                similarity_cutoff=settings.similarity_cutoff,
                sparse_top_k=settings.sparse_top_k, auto_merge=req.auto_merge,
                filters=req.filters)

        def _connect():
            from db.db import get_engine
            return get_engine().connect()

        deps = DS.SearchDeps(
            connect=_connect, searcher_for=_searcher, query_one=_one, settings=settings,
            reranker=ctx.reranker, gate=_get_query_semaphore(),
            cache=DS.CrossFolderCache(CacheService.get_instance(), CacheTTL.QUERY_RESULT),
            merge_threshold=_merge_threshold(ctx, req.auto_merge), max_folders=max_folders,
            current_embedding=configured_embedding())
        return await DS.search_across(req, owner=owner, deps=deps)

    async def query_trace(
        self,
        query: str,
        folder_id: int,
        token: str,
        top_k: int = 5,
        similarity_cutoff: float = 0.7,
        sparse_top_k: Optional[int] = None,
        hybrid_alpha: Optional[float] = None,
        filters: Optional[DocumentFilter] = None,
    ) -> dict:
        """Retrieval trace (diagnostic) — bypasses the cache and breaks down the
        vector / BM25 / hybrid / rerank rankings.

        Powers the "retrieval trace" view in the Control Center query test bench,
        letting users see where each hit ranks across the three retrieval paths and
        how rerank reorders them. Returns a dict (see QueryEngine.atrace).
        """
        ctx = self._ctx
        folder = ctx.indexing_service.get_folder(folder_id, token)
        file_ids = await asyncio.to_thread(
            resolve_file_ids, filters, owner=token, folder_id=folder_id)
        vector_store = ctx.get_vector_store(folder_id, token)
        settings = SearchSettings.from_config(
            top_k=top_k, similarity_cutoff=similarity_cutoff, sparse_top_k=sparse_top_k,
            file_ids=file_ids)
        engine = self._engine_for(folder_id, vector_store)
        async with _get_query_semaphore():
            trace = await engine.atrace(query, settings)
        for r in trace["results"]:
            if not r["metadata"].get("file_name"):
                r["metadata"]["file_name"] = None
            r["metadata"]["folder_name"] = folder.name
        return trace

    async def query_agentic(
        self,
        *,
        folder_name: str,
        mode: str,
        query: str,
        file_id: Optional[str],
        top_k: int,
        similarity_cutoff: Optional[float],
        expand_context: bool,
        token: str,
        offset: Optional[int] = None,
        file_ids: Optional[list] = None,
        filters: Optional[dict] = None,
        rewrite: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """MCP query entry point — unified interface for three modes (search / list / read).

        ``similarity_cutoff`` is accepted for backward compatibility and ignored
        (see handle_search); ``offset`` pages mode='read'. ``file_ids`` / ``filters``
        limit mode='search' to some of the folder's documents
        (src/domain/rag/doc_find.py::search_scope); the other modes ignore them.
        ``rewrite`` (mode='search'): rewrite the question when the first search is
        weak; None = the setting (src/domain/rag/query_rewrite.py).

        Returns:
            JSON-serializable dict — wrapped into an MCP content block by agentic_tools.
        """
        # Orchestration and folder ACL live in the domain layer so the adapter
        # need not import back into the fastmcp delivery layer.
        from src.domain.rag import agentic_handlers as handlers
        from src.domain.rag.folder_acl import averify_folder_access

        ctx = self._ctx
        # Sync DB lookups run in worker threads: they must not stall the event loop.
        folder = await averify_folder_access(token=token, folder_name=folder_name)

        if mode == "list":
            return await asyncio.to_thread(handlers.handle_list, folder=folder)

        vector_store = ctx.vector_store_manager.get_or_create(
            folder_id=folder.id,
            vector_table_uuid=str(folder.vector_table_uuid),
        )

        if mode == "read":
            async with _get_query_semaphore():
                return await handlers.handle_read(
                    file_id=file_id,
                    folder=folder,
                    vector_store=vector_store,
                    offset=offset,
                )

        if mode == "search":
            scope = None
            if file_ids is not None or filters is not None:
                from src.domain.rag import doc_find

                def _scope():
                    from db.db import get_engine
                    with get_engine().connect() as conn:
                        return doc_find.search_scope(conn, folder_id=folder.id, owner=token,
                                                     file_ids=file_ids, filters=filters)
                try:
                    scope = await asyncio.to_thread(_scope)
                except doc_find.FindError as e:
                    return {"mode": "search", "error": e.detail, "error_code": e.code,
                            "results": []}
            # One retriever per request (it records that request's outcome); it
            # shares the folder's searcher, so the path is the REST one.
            retriever = AutoMergingRetriever(
                vector_store=vector_store,
                merge_threshold=_merge_threshold(ctx, None),
                expand_context_neighbors=ctx.expand_neighbors,
                searcher=self._engine_for(folder.id, vector_store).searcher,
            )
            started = time.perf_counter()
            async with _get_query_semaphore():
                response = await handlers.handle_search(
                    query=query,
                    folder=folder,
                    retriever=retriever,
                    top_k=top_k,
                    similarity_cutoff=similarity_cutoff,
                    expand_context=expand_context,
                    scope=scope,
                    rewrite=rewrite,
                )
            # A rejected query (too long, invalid parameters) is not a search that found
            # nothing: logging it put it in analytics as a zero-result query and a knowledge gap.
            # Nor is a search of a folder that has nothing indexed yet (no knowledge gap).
            not_indexed = getattr(getattr(retriever, "last_outcome", None), "not_indexed", False) is True
            if not response.get("error") and not not_indexed:
                _log_query_later(
                    query=query, folder_id=folder.id, token=token,
                    result_count=int(response.get("total_results", len(response.get("results") or []))),
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    top_score=getattr(getattr(retriever, "last_outcome", None), "top_score", None),
                )
            return response

        return {"error": f"Unknown mode: {mode}. Use search / list / read."}
