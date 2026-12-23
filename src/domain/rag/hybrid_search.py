"""Hybrid search — the single retrieval path behind every entry point.

REST ``/api/rag/query``, the MCP ``search`` mode, the console search playground
(and its trace view) and the evaluation harness all retrieve through
:class:`HybridSearcher`. Before this module each of them carried its own copy of
"dense + BM25 + fusion + rerank", and the copies drifted: the MCP path sent the raw
query to llama-index's native hybrid mode (no Chinese segmentation, no RRF), the
eval harness skipped segmentation for its BM25 mode, and ``concat`` fusion was the
native hybrid mode, which for Chinese behaved as vector-only.

Per-request knobs travel in an immutable :class:`SearchSettings` passed to every
call. The searcher keeps no per-request state, so one cached instance can serve
concurrent requests that ask for different ``top_k`` / cutoff / fusion values.
"""

from __future__ import annotations

import asyncio
import contextvars
import re
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from src import metrics
from src.log import get_api_logger

logger = get_api_logger()

FUSION_RRF = "rrf"
FUSION_CONCAT = "concat"
FUSIONS = (FUSION_RRF, FUSION_CONCAT)

# When a reranker is present we retrieve this many times top_k as candidates and
# let the cross-encoder pick the final top_k — but never fewer than
# rag.retrieval.rerank_candidates: a cross-lingual or paraphrased hit often sits at
# fused rank 30-60, and a pool tied to top_k (30 for the MCP default of 10) never
# lets the reranker see it.
RERANK_CANDIDATE_FACTOR = 3
DEFAULT_RERANK_CANDIDATES = 60

# Which candidates the cross-encoder scores (rag.retrieval.rerank_pool):
# - "per_list": the dense top rerank_dense_candidates (at least 3 x top_k) plus the
#   BM25 top rerank_sparse_candidates. The hits a deep pool exists for (cross-lingual,
#   paraphrased) are dense-only, and RRF ranks them below every passage both lists
#   found, so a fused cut has to go to 60 to reach dense rank ~30. Cutting each list
#   on its own reaches them with about half the pairs, and rerank time grows with the
#   number of pairs, not their length (a vLLM score call costs ~6 ms per pair).
# - "fused": the top max(3 x top_k, rerank_candidates) of the fused list (the previous
#   default).
RERANK_POOL_PER_LIST = "per_list"
RERANK_POOL_FUSED = "fused"
RERANK_POOLS = (RERANK_POOL_PER_LIST, RERANK_POOL_FUSED)
DEFAULT_RERANK_DENSE_CANDIDATES = 30
DEFAULT_RERANK_SPARSE_CANDIDATES = 10

# pgvector's default hnsw.ef_search. An HNSW scan returns at most ef_search rows,
# so a dense query deeper than this would be silently cut short; the dense query
# raises it (transaction-local) to max(DEFAULT_EF_SEARCH, k).
DEFAULT_EF_SEARCH = 40

# How long a folder's segmenter stamp is trusted before it is read again (a
# Rebuild FTS re-stamps the table; queries follow within this many seconds).
SEGMENTER_STAMP_TTL_S = 60.0

# Query segmentation runs on one dedicated thread. CKIP is a torch model, and on the
# CPU every OS thread that calls torch gets its own OpenMP team (one worker per core,
# spinning between calls); spreading queries over the shared to_thread pool built a
# team per pool thread, and the teams fought over the cores - segmentation went from
# ~40 ms to 140 ms p50, and to seconds when the host was busy. One thread = one team.
_SEGMENT_EXECUTOR = None
_SEGMENT_EXECUTOR_LOCK = threading.Lock()


def _segment_executor():
    global _SEGMENT_EXECUTOR
    if _SEGMENT_EXECUTOR is None:
        with _SEGMENT_EXECUTOR_LOCK:
            if _SEGMENT_EXECUTOR is None:
                from concurrent.futures import ThreadPoolExecutor

                _SEGMENT_EXECUTOR = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="folio-query-segment")
    return _SEGMENT_EXECUTOR


# Per-request stage timings (ms). Set by HybridSearcher.search for the duration of
# one call; the concurrent dense / BM25 tasks inherit the same dict through the
# context, so each records its own stage without shared searcher state.
_STAGE_TIMINGS: contextvars.ContextVar[Optional[Dict[str, float]]] = contextvars.ContextVar(
    "folio_stage_timings", default=None)


# Per-request memo of query segmentations ({(segmenter, query): task}). A search over
# several folders segments the query once per segmenter instead of once per folder
# (segmentation runs on one thread, so N folders would otherwise queue N copies of
# the same CKIP call). Unset (None) outside :func:`shared_query_work`.
_SEGMENT_MEMO: contextvars.ContextVar[Optional[Dict[Any, "asyncio.Future"]]] = contextvars.ContextVar(
    "folio_segment_memo", default=None)


class shared_query_work:
    """Context manager: inside it, searches of the same query share their query
    segmentation (one per segmenter). Used by the search across folders."""

    def __enter__(self):
        self._token = _SEGMENT_MEMO.set({})
        return self

    def __exit__(self, *exc):
        _SEGMENT_MEMO.reset(self._token)
        return False


def record_stage(stage: str, started: float) -> None:
    """Add the time since ``started`` (perf_counter) to ``stage`` of the current
    request's timings; a no-op outside a timed search."""
    timings = _STAGE_TIMINGS.get()
    if timings is not None:
        timings[stage] = round(timings.get(stage, 0.0) + (time.perf_counter() - started) * 1000, 1)


@dataclass(frozen=True)
class SearchSettings:
    """Everything one search needs to know, fixed for the lifetime of the call."""

    top_k: int = 5
    similarity_cutoff: float = 0.0
    sparse_top_k: int = 12
    fusion: str = FUSION_RRF
    rrf_k: int = 60
    text_search_config: str = "simple"
    rerank_candidates: int = DEFAULT_RERANK_CANDIDATES
    rerank_pool: str = RERANK_POOL_PER_LIST
    rerank_dense_candidates: int = DEFAULT_RERANK_DENSE_CANDIDATES
    rerank_sparse_candidates: int = DEFAULT_RERANK_SPARSE_CANDIDATES
    # Only chunks of these files (a document filter, resolved to file ids by the
    # caller); None = the whole folder. An empty tuple matches nothing. Part of
    # cache_fingerprint (it hashes every field), so a filtered search never shares a
    # cache entry with an unfiltered one or with another filter's.
    file_ids: Optional[Tuple[str, ...]] = None
    # Query rewriting when the first search is weak (#17, query_rewrite.py): the
    # technique, or "off". Part of cache_fingerprint like every field.
    rewrite: str = "off"
    rewrite_threshold: float = 0.9
    rewrite_timeout: float = 10.0

    def __post_init__(self):
        if self.file_ids is not None and not isinstance(self.file_ids, tuple):
            object.__setattr__(self, "file_ids", tuple(sorted(str(x) for x in self.file_ids)))
        if self.fusion not in FUSIONS:
            object.__setattr__(self, "fusion", FUSION_RRF)
        if self.rerank_pool not in RERANK_POOLS:
            object.__setattr__(self, "rerank_pool", RERANK_POOL_PER_LIST)

    def with_overrides(self, **overrides: Any) -> "SearchSettings":
        """Copy with every non-None override applied (None means "keep")."""
        return replace(self, **{k: v for k, v in overrides.items() if v is not None})

    @classmethod
    def from_config(cls, **overrides: Any) -> "SearchSettings":
        """Settings from ``rag.retrieval`` (read live, so runtime edits apply to the
        next request), with per-request overrides on top. A missing or unreadable
        config falls back to the dataclass defaults rather than failing the query."""
        base = cls()
        try:
            from src.config.config_manager import Config

            retrieval_cfg = getattr(getattr(Config.get_config_model(), "rag", None), "retrieval", None)
        except Exception:  # noqa: BLE001
            retrieval_cfg = None
        if retrieval_cfg is not None:
            def _get(name, default):
                v = getattr(retrieval_cfg, name, None)
                return default if v is None else v

            base = cls(
                top_k=int(_get("default_top_k", base.top_k)),
                similarity_cutoff=float(_get("default_similarity_cutoff", base.similarity_cutoff)),
                sparse_top_k=int(_get("default_sparse_top_k", base.sparse_top_k)),
                fusion=str(_get("hybrid_fusion", base.fusion)),
                rrf_k=int(_get("rrf_k", base.rrf_k)),
                text_search_config=str(_get("text_search_config", base.text_search_config)),
                rerank_candidates=int(_get("rerank_candidates", base.rerank_candidates)),
                rerank_pool=str(_get("rerank_pool", base.rerank_pool)),
                rerank_dense_candidates=int(_get("rerank_dense_candidates",
                                                 base.rerank_dense_candidates)),
                rerank_sparse_candidates=int(_get("rerank_sparse_candidates",
                                                  base.rerank_sparse_candidates)),
            )
            qr = getattr(retrieval_cfg, "query_rewrite", None)
            if qr is not None:
                base = replace(
                    base, rewrite=str(qr.technique) if getattr(qr, "enabled", False) else "off",
                    rewrite_threshold=float(qr.threshold), rewrite_timeout=float(qr.timeout))
        return base.with_overrides(**overrides)


def configured_text_search_config() -> str:
    """``rag.retrieval.text_search_config`` from the live config; 'simple' when it is
    unset or the config is unavailable."""
    try:
        from src.config.config_manager import Config

        retrieval_cfg = getattr(getattr(Config.get_config_model(), "rag", None), "retrieval", None)
        return getattr(retrieval_cfg, "text_search_config", "simple") or "simple"
    except Exception:  # noqa: BLE001
        return "simple"


def cache_fingerprint(query_text: str, settings: SearchSettings, *, reranker=None,
                      merge_threshold: Optional[float] = None,
                      filter_key: Optional[str] = None) -> str:
    """Hash of everything that changes a search's results, for the result cache.

    Covers the query, every SearchSettings field, the segmenter (simple config
    only), the reranker's model / threshold / prompt templates and the merge
    threshold, so a changed setting can never be answered from a stale entry.
    ``filter_key`` is the document filter's canonical form (the file ids it matched
    are in ``settings.file_ids``).
    """
    import hashlib

    parts = [query_text, repr(sorted(settings.__dict__.items()))]
    if settings.text_search_config == "simple":
        from src.domain.rag.text_segmenter import configured_segmenter_name

        parts.append(f"seg:{configured_segmenter_name()}")
    if reranker is not None:
        parts.append("rerank:" + "|".join(str(getattr(reranker, a, None)) for a in (
            "_model", "_score_threshold", "_query_template", "_document_template")))
    else:
        parts.append("no_rerank")
    parts.append(f"merge:{merge_threshold}")
    parts.append(f"filter:{filter_key or ''}")
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


@dataclass
class SearchOutcome:
    """Result of one :meth:`HybridSearcher.search` call."""

    nodes: List[Any]                     # final leaf NodeWithScore list, best first
    candidates: int = 0                  # fused candidates handed to rerank / cutoff
    reranked: bool = False               # the reranker scored these nodes
    rerank_failed: bool = False          # a reranker was configured but its call failed
    top_score: Optional[float] = None    # best rerank score before score_threshold
    dense: List[Any] = field(default_factory=list)
    sparse: List[Any] = field(default_factory=list)
    fused: List[Any] = field(default_factory=list)
    fusion: str = FUSION_RRF             # how candidates were fused (see score_type)
    # Per-stage wall time in ms: embed, dense, segment, bm25, fuse, rerank (the
    # MCP retriever adds merge / expand, and prefetch, which runs during rerank).
    # dense and bm25 run concurrently.
    timings: Dict[str, float] = field(default_factory=dict)
    # What search(prefetch=...) returned for the rerank pool, if it ran and succeeded.
    prefetched: Any = None
    # The folder's vector table does not exist yet: nothing was ever indexed into it
    # (or its index was cleared). The search found nothing rather than failing.
    not_indexed: bool = False
    # Query rewriting (#17): None when off for this search; otherwise what was decided
    # (see query_rewrite.maybe_rewrite).
    rewrite: Optional[Dict[str, Any]] = None

    @property
    def score_type(self) -> str:
        """What ``score`` means on the final nodes: ``rerank`` (cross-encoder
        relevance, 0..1), ``rrf`` (reciprocal-rank fusion, ~0.01-0.03, only the
        order is meaningful) or ``vector`` (legacy concat fusion: cosine for dense
        hits, ts_rank for keyword-only hits)."""
        if self.reranked:
            return "rerank"
        return "vector" if self.fusion == FUSION_CONCAT else "rrf"


def is_leaf(node_with_score) -> bool:
    """Parents share the table with leaves; legacy rows without node_role count as leaves."""
    return node_with_score.node.metadata.get("node_role", "leaf") == "leaf"


def _node_id(n) -> str:
    return n.node.node_id


def rrf_fuse(ranked_lists: Sequence[Sequence[Any]], k: int, rrf_k: int = 60) -> List[Any]:
    """Reciprocal Rank Fusion: each list contributes 1/(rrf_k + rank).

    Only ranks matter, so cosine similarity and ts_rank (different scales) can be
    combined. The returned nodes carry the RRF score; the input lists' score
    values are left alone on copies the caller already captured.
    """
    scores: dict = {}
    node_map: dict = {}
    for lst in ranked_lists:
        for rank, n in enumerate(lst):
            nid = _node_id(n)
            scores[nid] = scores.get(nid, 0.0) + 1.0 / (rrf_k + rank + 1)
            node_map.setdefault(nid, n)
    ranked = sorted(node_map.values(), key=lambda n: scores[_node_id(n)], reverse=True)
    for n in ranked:
        n.score = scores[_node_id(n)]
    return ranked[:k]


def concat_fuse(dense: Sequence[Any], sparse: Sequence[Any],
                cutoff: Optional[float] = None) -> List[Any]:
    """Dense hits first (optionally above ``cutoff``), then BM25-only hits.

    Not truncated and not re-scored: cosine and ts_rank live on different scales,
    so the order is "dense rank, then keyword rank" and the reranker (when
    enabled) picks from the union. ``cutoff`` filters only the dense half — it is
    a similarity threshold and means nothing for ts_rank.
    """
    if cutoff is not None:
        dense = [n for n in dense if n.score is not None and n.score >= cutoff]
    seen = {_node_id(n) for n in dense}
    return list(dense) + [n for n in sparse if _node_id(n) not in seen]


def _snapshot(nodes: Sequence[Any]) -> List[Tuple[str, Optional[float]]]:
    return [(_node_id(n), float(n.score) if n.score is not None else None) for n in nodes]


# Words that carry no search intent. In an AND query they over-constrain; in an
# OR query they match almost every row. Deliberately small: question words,
# particles and English function words only, never content words.
_ZH_STOPWORDS = frozenset({
    "什麼", "甚麼", "什么", "怎麼", "怎么", "怎樣", "怎样", "如何", "為什麼", "为什么",
    "為何", "为何", "哪裡", "哪里", "哪些", "哪個", "哪个", "哪", "多少", "幾", "几",
    "嗎", "吗", "呢", "吧", "啊", "呀", "是否", "請問", "请问", "一下", "的", "了",
    "是", "有", "在", "要", "會", "会", "能", "可以", "我", "你", "我們", "我们",
    "這", "这", "那", "這個", "这个", "那個", "那个", "嗎?", "呢?",
})
_EN_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am", "do", "does",
    "did", "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "of", "to", "in", "on", "at", "for", "by", "with", "from", "about", "as",
    "and", "or", "it", "its", "this", "that", "these", "those", "there", "can",
    "could", "should", "would", "will", "i", "me", "my", "we", "our", "you",
    "your", "please", "tell",
})
QUERY_STOPWORDS = _ZH_STOPWORDS | _EN_STOPWORDS

# A term must contain at least one letter, digit or CJK character.
_WORDLIKE = re.compile(r"[^\W_]")

# Leaves only. IS DISTINCT FROM keeps legacy rows that have no node_role.
from src.domain.rag.chunk_identity import LEAF_ONLY_SQL as _LEAF_ONLY_SQL  # noqa: E402


def query_lexemes(segmented: str) -> List[str]:
    """Search terms from a space-separated query: lowercased, de-duplicated,
    punctuation and stop words dropped (all kept if nothing else is left)."""
    terms: List[str] = []
    for tok in (segmented or "").split():
        t = tok.lower()
        if _WORDLIKE.search(t) and t not in terms:
            terms.append(t)
    kept = [t for t in terms if t not in QUERY_STOPWORDS]
    return kept or terms


def to_tsquery_text(lexemes: Sequence[str], op: str) -> str:
    """Quoted terms joined by ``&`` or ``|`` — quoting keeps tsquery operators
    inside a term literal, and to_tsquery still normalises each term the way
    to_tsvector did (lowercase; stemming for language configs)."""
    quoted = ["'" + t.replace("\\", "\\\\").replace("'", "''") + "'" for t in lexemes]
    return f" {op} ".join(quoted)


# Restricts a chunk query to the files of a document filter (bound :file_ids).
_FILE_FILTER_SQL = "(metadata_->>'file_id') = ANY(CAST(:file_ids AS text[]))"


def _bm25_statement(table: str, filtered: bool = False):
    """One statement for both keyword passes: rows matching ANY term, rows that
    match ALL terms first, then by ts_rank. (It used to be an AND query plus an
    OR query to fill up to k — two round trips whenever AND came up short.)
    ``filtered``: only chunks of the files bound as ``:file_ids``."""
    from sqlalchemy import text as _sql

    # table is server-generated (folder id + uuid), never user input.
    file_filter = f"AND {_FILE_FILTER_SQL} " if filtered else ""
    return _sql(
        f'SELECT node_id, text, metadata_, ts_rank(text_search_tsv, q_any) AS rank '
        f'FROM "{table}", to_tsquery(CAST(:cfg AS regconfig), :q_any) AS q_any, '
        f'to_tsquery(CAST(:cfg AS regconfig), :q_all) AS q_all '
        f'WHERE text_search_tsv @@ q_any AND {_LEAF_ONLY_SQL} {file_filter}'
        f'ORDER BY (text_search_tsv @@ q_all) DESC, rank DESC LIMIT :k')


def _dense_statement(table: str, filtered: bool = False):
    """Cosine top-k over the folder table (parents are dropped in Python, as before:
    a WHERE filter would make the HNSW scan return fewer than k rows).

    ``filtered``: only chunks of the files bound as ``:file_ids``. HNSW applies a
    WHERE after its scan, so a selective filter would come back short; the caller
    turns on pgvector's iterative scan (hnsw.iterative_scan) for these queries."""
    from sqlalchemy import text as _sql

    where = f"WHERE {_FILE_FILTER_SQL} " if filtered else ""
    return _sql(
        f'SELECT node_id, text, metadata_, '
        f'1 - (embedding <=> CAST(:emb AS vector)) AS similarity '
        f'FROM "{table}" {where}ORDER BY embedding <=> CAST(:emb AS vector) LIMIT :k')


# pgvector >= 0.8: keep scanning the HNSW graph until enough rows pass the WHERE
# filter. relaxed_order may return rows slightly out of distance order, so a
# filtered dense list is re-sorted by similarity in Python.
ITERATIVE_SCAN_SQL = "SET LOCAL hnsw.iterative_scan = relaxed_order"


def _vector_literal(embedding: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in embedding) + "]"


# ---------------------------------------------------- bigram query terms
#
# The bigram segmenter pairs every two adjacent CJK characters, so a question
# such as 請問公司的年假規定是什麼 also yields pairs that straddle particles and
# question words (問公, 司的, 的年, 定是, 是什 …). Those pairs are noise in an AND
# query. On the query side we drop every pair that touches a particle — unless
# that would leave a content character with no pair at all (現在 keeps 現在, so
# 現 is still searchable). The index keeps all pairs, so a pruned query is always
# a subset of what was indexed and matches the same rows.
_PARTICLE_WORDS = tuple(sorted({
    "請問", "请问", "什麼", "甚麼", "什么", "為什麼", "为什么", "怎麼", "怎么", "如何",
    "是否", "哪些", "哪裡", "哪里", "一下",
}, key=len, reverse=True))
_PARTICLE_CHARS = frozenset("的了是在和與与及或嗎吗呢吧啊呀")
_CJK_CLASS = "㐀-䶿一-鿿豈-﫿぀-ヿ가-힯"
_QUERY_RUN = re.compile(rf"([{_CJK_CLASS}]+)|([^\W_{_CJK_CLASS}]+)")


def _particle_mask(run: str) -> List[bool]:
    mask = [False] * len(run)
    i = 0
    while i < len(run):
        word = next((w for w in _PARTICLE_WORDS if run.startswith(w, i)), None)
        if word:
            for j in range(i, i + len(word)):
                mask[j] = True
            i += len(word)
            continue
        mask[i] = run[i] in _PARTICLE_CHARS
        i += 1
    return mask


def _run_bigrams(run: str) -> List[str]:
    if len(run) == 1:
        return [run]
    plain = [run[i:i + 2] for i in range(len(run) - 1)]
    mask = _particle_mask(run)
    if not any(mask) or all(mask):
        return plain
    starts = [i for i in range(len(run) - 1) if not mask[i] and not mask[i + 1]]
    covered = {j for i in starts for j in (i, i + 1)}
    for j, is_particle in enumerate(mask):
        if is_particle or j in covered:
            continue
        # A content character with no clean pair keeps the pair it forms with a
        # neighbour: the preceding one (和平與 → 和平, 的確 → 的確), or the
        # following one at the start of the run (現在 → 現在).
        starts.append(j - 1 if j > 0 else j)
        covered.update((starts[-1], starts[-1] + 1))
    return [run[i:i + 2] for i in sorted(set(starts))]


def bigram_query_terms(text: str) -> List[str]:
    """Query-side bigrams: like the bigram segmenter, minus particle-straddling pairs."""
    out: List[str] = []
    for cjk, word in _QUERY_RUN.findall(text or ""):
        out.extend(_run_bigrams(cjk) if cjk else [word])
    return out


def _row_to_node(row):
    """(node_id, text, metadata_, rank) → NodeWithScore, as llama-index builds it."""
    from llama_index.core.schema import NodeWithScore, TextNode
    from llama_index.core.vector_stores.utils import metadata_dict_to_node

    node_id, text, meta, rank = row
    try:
        node = metadata_dict_to_node(meta)
        node.set_content(str(text))
    except Exception:  # noqa: BLE001 — legacy rows without _node_content
        node = TextNode(id_=node_id, text=text or "", metadata=meta or {})
    return NodeWithScore(node=node, score=float(rank) if rank is not None else 0.0)


# PostgreSQL SQLSTATE for "relation does not exist" (undefined_table).
_UNDEFINED_TABLE = "42P01"


def _exception_chain(exc: BaseException):
    seen = set()
    stack = [exc]
    while stack:
        e = stack.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        yield e
        stack.extend([getattr(e, "orig", None), e.__cause__, e.__context__])


def is_missing_table_error(exc: BaseException, table: Optional[str] = None) -> bool:
    """True when ``exc`` is PostgreSQL's "relation does not exist" (42P01).

    With ``table``, only when that table is the one missing: a search on a folder
    that was never indexed must come back empty, but a missing core table (a broken
    install) must still fail loudly. Recognised through the driver's SQLSTATE
    (asyncpg ``sqlstate``, psycopg2 ``pgcode``) anywhere in the exception chain.
    """
    undefined = any(
        getattr(e, "sqlstate", None) == _UNDEFINED_TABLE
        or getattr(e, "pgcode", None) == _UNDEFINED_TABLE
        or type(e).__name__ in ("UndefinedTableError", "UndefinedTable")
        for e in _exception_chain(exc))
    if not undefined:
        return False
    return table is None or table in str(exc)


class HybridSearcher:
    """Dense + BM25 candidate retrieval, fusion and optional rerank for one folder.

    Holds only the vector store, its index and the reranker; everything that can
    vary per request arrives in :class:`SearchSettings`.
    """

    def __init__(self, vector_store, reranker=None, index=None):
        self._vector_store = vector_store
        self._reranker = reranker
        if index is None:
            from llama_index.core import VectorStoreIndex

            index = VectorStoreIndex.from_vector_store(vector_store)
        self._index = index
        # table name -> (segmenter stamp or None, monotonic expiry)
        self._stamp_cache: Dict[str, Tuple[Optional[str], float]] = {}

    @property
    def vector_store(self):
        return self._vector_store

    def _table_name(self) -> Optional[str]:
        from src.domain.rag.chunk_lookup import ChunkLookup
        try:
            return ChunkLookup._get_table_name(self._vector_store)
        except Exception:  # noqa: BLE001 - only used to recognise its own missing table
            return None

    @property
    def reranker(self):
        return self._reranker

    # ------------------------------------------------------------------ dense
    async def embed_query(self, query_text: str) -> List[float]:
        """The query embedding, from the index's embedding model."""
        t0 = time.perf_counter()
        try:
            return await self._index._embed_model.aget_query_embedding(query_text)
        finally:
            record_stage("embed", t0)

    async def dense(self, query_text: str, k: int,
                    file_ids: Optional[Sequence[str]] = None,
                    query_embedding: Optional[Sequence[float]] = None) -> List[Any]:
        """Vector search, leaves only (parents carry a zero vector, but be explicit).

        Runs its own cosine query rather than llama-index's: llama-index never
        raises ``hnsw.ef_search`` (and would do it with a session-wide ``SET`` that
        leaks to the next user of the pooled connection), and an HNSW scan returns
        at most ef_search (default 40) rows — a deeper k was silently truncated.
        Here ``SET LOCAL`` scopes the raise to this query's transaction.

        ``file_ids`` (a document filter) limits the scan to those files' chunks, with
        pgvector's iterative index scan on so a selective filter still fills k.
        ``query_embedding``: the query's embedding when the caller already has it (a
        search across folders embeds the query once).
        """
        from src.domain.rag.chunk_lookup import ChunkLookup

        if file_ids is not None and not file_ids:
            return []
        embedding = (list(query_embedding) if query_embedding is not None
                     else await self.embed_query(query_text))
        table = ChunkLookup._get_table_name(self._vector_store)
        ef = max(DEFAULT_EF_SEARCH, int(k))
        filtered = file_ids is not None
        params = {"emb": _vector_literal(embedding), "k": int(k)}
        if filtered:
            params["file_ids"] = list(file_ids)
        t0 = time.perf_counter()
        async with self._dense_engine().begin() as conn:
            await conn.execute(_sql_text(f"SET LOCAL hnsw.ef_search = {ef}"))
            if filtered:
                await _enable_iterative_scan(conn)
            rows = (await conn.execute(_dense_statement(table, filtered), params)).fetchall()
        record_stage("dense", t0)
        nodes = [_row_to_node(r) for r in rows]
        if filtered:
            nodes.sort(key=lambda n: n.score, reverse=True)
        return [n for n in nodes if is_leaf(n)]

    # ----------------------------------------------------------------- sparse
    def _dense_engine(self):
        """llama-index's own async engine for this store when it has built one (the
        dense query has always run on that pool), else the shared async engine."""
        try:
            from sqlalchemy.ext.asyncio import AsyncEngine

            eng = getattr(self._vector_store, "_async_engine", None)
            if isinstance(eng, AsyncEngine):
                return eng
        except Exception:  # noqa: BLE001  # pragma: no cover - import guard
            pass
        from db.db import get_async_engine

        return get_async_engine()

    async def segment_query(self, query_text: str, settings: SearchSettings,
                            segmenter_name: Optional[str] = None) -> str:
        """Space-separated query terms, tokenised the way the index was.

        With ``text_search_config == "simple"`` the stored tsvector holds
        Python-segmented tokens, so the query goes through the segmenter that
        built the folder's index (``segmenter_name``, from the table's stamp) or,
        when the folder has no stamp, the configured one (ckip / jieba / bigram).
        Bigram queries drop particle-straddling pairs (see bigram_query_terms).
        Any other config keeps Postgres's own tsvector, whose parser splits on
        whitespace and punctuation — the raw words are what it needs.
        """
        if settings.text_search_config != "simple":
            return query_text
        memo = _SEGMENT_MEMO.get()
        if memo is None:
            return await self._segment(query_text, segmenter_name)
        key = (segmenter_name, query_text)
        task = memo.get(key)
        if task is None:
            task = asyncio.ensure_future(self._segment(query_text, segmenter_name))
            memo[key] = task
        # shield: one cancelled caller must not cancel the segmentation the others await.
        return await asyncio.shield(task)

    async def _segment(self, query_text: str, segmenter_name: Optional[str]) -> str:
        t0 = time.perf_counter()
        try:
            from src.domain.rag.text_segmenter import get_segmenter

            seg = get_segmenter(segmenter_name)
            if getattr(seg, "name", None) == "bigram":
                return " ".join(bigram_query_terms(query_text)) or query_text
            out = await asyncio.get_running_loop().run_in_executor(
                _segment_executor(), seg.segment, query_text)
            return out or query_text
        except Exception as e:  # noqa: BLE001
            logger.debug(f"query segmentation failed, using raw text: {e}")
            return query_text
        finally:
            record_stage("segment", t0)

    async def folder_segmenter(self, engine, table: str) -> Optional[str]:
        """The segmenter to tokenise this folder's queries with: the one stamped on
        its keyword index, else None (= the configured one). A CKIP stamp under
        ``profile: cloud`` (where the CKIP model may not be loaded) also falls back
        to the configured segmenter. Cached per table for SEGMENTER_STAMP_TTL_S."""
        now = time.monotonic()
        cached = self._stamp_cache.get(table)
        if cached is not None and cached[1] > now:
            stamp = cached[0]
        else:
            try:
                from src.domain.rag.vector_store_manager import read_tsv_segmenter

                async with engine.connect() as conn:
                    stamp = await conn.run_sync(lambda c: read_tsv_segmenter(c, table))
            except Exception as e:  # noqa: BLE001
                logger.debug(f"segmenter stamp unreadable for {table}: {e}")
                stamp = None
            self._stamp_cache[table] = (stamp, now + SEGMENTER_STAMP_TTL_S)
        return _usable_segmenter(stamp)

    async def sparse(self, query_text: str, k: int, settings: SearchSettings,
                     file_ids: Optional[Sequence[str]] = None) -> List[Any]:
        """BM25 over leaf chunks in one statement: rows matching every term first,
        then rows matching any term, each by ts_rank.

        Parents are excluded in SQL: their long concatenated text otherwise wins
        ``ts_rank`` and fills the LIMIT. Failure degrades to "no BM25 hits"
        (dense results still return). ``file_ids``: only those files' chunks.
        """
        if file_ids is not None and not file_ids:
            return []
        try:
            from src.domain.rag.chunk_lookup import ChunkLookup
            from db.db import get_async_engine

            table = ChunkLookup._get_table_name(self._vector_store)
            engine = get_async_engine()
            seg_name = (await self.folder_segmenter(engine, table)
                        if settings.text_search_config == "simple" else None)
            lexemes = query_lexemes(await self.segment_query(query_text, settings, seg_name))
            if not lexemes:
                return []
            params = {
                "cfg": settings.text_search_config,
                "q_any": to_tsquery_text(lexemes, "|"),
                "q_all": to_tsquery_text(lexemes, "&"),
                "k": k}
            if file_ids is not None:
                params["file_ids"] = list(file_ids)
            t0 = time.perf_counter()
            async with engine.connect() as conn:
                rows = list((await conn.execute(
                    _bm25_statement(table, file_ids is not None), params)).fetchall())
                record_stage("bm25", t0)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"BM25 search skipped ({type(e).__name__}: {e}); dense results only")
            return []
        return [_row_to_node(r) for r in rows[:k]]

    # ----------------------------------------------------------------- fusion
    def candidate_depth(self, settings: SearchSettings) -> int:
        """How many fused candidates to produce for this request (also the depth of
        the dense and BM25 queries)."""
        top_k = max(1, settings.top_k)
        if not self._reranker:
            return top_k
        depth = max(top_k * RERANK_CANDIDATE_FACTOR, int(settings.rerank_candidates or 0))
        if settings.rerank_pool == RERANK_POOL_PER_LIST:
            depth = max(depth, *per_list_depths(settings))
        return depth

    async def _retrieve(self, query_text: str, settings: SearchSettings, k: int,
                        query_embedding: Optional[Sequence[float]] = None):
        """(fused, dense, sparse, dense scores, sparse scores): the per-path lists
        hold the same node objects as ``fused``; their raw cosine / ts_rank scores are
        snapshotted before RRF rewrites ``node.score``."""
        # Independent paths: run them concurrently (latency = the slower one).
        # file_ids only when filtered: an unfiltered search calls both exactly as before.
        only = {"file_ids": settings.file_ids} if settings.file_ids is not None else {}
        emb = {"query_embedding": query_embedding} if query_embedding is not None else {}
        dense, sparse = await asyncio.gather(
            self.dense(query_text, k, **only, **emb),
            self.sparse(query_text, max(k, int(settings.sparse_top_k or 0)), settings, **only))
        dense_raw, sparse_raw = _snapshot(dense), _snapshot(sparse)
        t0 = time.perf_counter()
        if settings.fusion == FUSION_CONCAT:
            fused = concat_fuse(dense, sparse, settings.similarity_cutoff)
        else:
            fused = rrf_fuse([dense, sparse], k, settings.rrf_k)
        record_stage("fuse", t0)
        return fused, dense, sparse, dense_raw, sparse_raw

    async def candidates(self, query_text: str, settings: SearchSettings,
                         k: Optional[int] = None) -> Tuple[List[Any], List[Any], List[Any]]:
        """Return (fused, dense, sparse) for the query.

        ``dense`` / ``sparse`` are the per-path lists before fusion (their scores are
        the raw cosine / ts_rank values, snapshotted before RRF rewrites them).
        """
        k = k or self.candidate_depth(settings)
        fused, dense, sparse, dense_raw, sparse_raw = await self._retrieve(query_text, settings, k)
        # Expose the raw per-path scores even though RRF overwrote node.score.
        return fused, _with_scores(dense, dense_raw), _with_scores(sparse, sparse_raw)

    def rerank_pool(self, fused: Sequence[Any], dense: Sequence[Any], sparse: Sequence[Any],
                    settings: SearchSettings) -> List[Any]:
        """The candidates the cross-encoder scores (see RERANK_POOLS).

        ``per_list``: the dense top N plus the BM25 top M, de-duplicated, in fused
        order first and then in dense / BM25 order (fused order only breaks score
        ties). ``fused``: the fused list as it is. Concat fusion is never cut: its
        "fused" list is already the whole union.
        """
        if settings.rerank_pool != RERANK_POOL_PER_LIST or settings.fusion == FUSION_CONCAT:
            return list(fused)
        dense_k, sparse_k = per_list_depths(settings)
        chosen = {_node_id(n) for n in list(dense)[:dense_k]}
        chosen.update(_node_id(n) for n in list(sparse)[:sparse_k])
        pool: List[Any] = []
        seen: set = set()
        for n in (*fused, *dense, *sparse):
            nid = _node_id(n)
            if nid in chosen and nid not in seen:
                seen.add(nid)
                pool.append(n)
        return pool

    async def folder_pool(self, query_text: str, settings: SearchSettings, *, dense_k: int,
                          sparse_k: int, query_embedding: Optional[Sequence[float]] = None
                          ) -> Optional[List[Any]]:
        """This folder's share of a search across folders: its candidates, best first,
        not reranked (the caller reranks the pool of every folder at once).

        With a reranker: the ``per_list`` pool with these depths (the dense top
        ``dense_k`` plus the BM25 top ``sparse_k``; the whole fused list for the
        ``fused`` pool or concat fusion), in fused order first. Without one: the fused
        top ``max(dense_k, sparse_k)``. None when the folder has no index table yet.
        """
        k = max(1, int(dense_k), int(sparse_k))
        depths = replace(settings, top_k=1, rerank_dense_candidates=int(dense_k),
                         rerank_sparse_candidates=int(sparse_k), rerank_candidates=k)
        try:
            fused, dense, sparse, _, _ = await self._retrieve(
                query_text, depths, k, query_embedding=query_embedding)
        except Exception as e:  # noqa: BLE001 - re-raised unless it is the missing table
            if not is_missing_table_error(e, self._table_name()):
                raise
            return None
        if self._reranker:
            return self.rerank_pool(fused, dense, sparse, depths)
        return list(fused)[:k]

    # ----------------------------------------------------------------- search
    async def search(self, query_text: str, settings: SearchSettings,
                     prefetch: Optional[Callable[[List[Any]], Awaitable[Any]]] = None
                     ) -> SearchOutcome:
        """One search (:meth:`search_once`); when ``settings.rewrite`` names a technique
        and that search is weak, LLM-written queries are searched too and combined with
        it (query_rewrite.py). ``outcome.rewrite`` then says what happened."""
        outcome = await self.search_once(query_text, settings, prefetch=prefetch)
        if settings.rewrite == "off":
            return outcome
        from src.domain.rag import query_rewrite

        return await query_rewrite.maybe_rewrite(self, query_text, settings, outcome)

    async def search_once(self, query_text: str, settings: SearchSettings,
                          prefetch: Optional[Callable[[List[Any]], Awaitable[Any]]] = None,
                          *, rerank_query: Optional[str] = None) -> SearchOutcome:
        """Candidates → rerank (if configured) → top_k leaves.

        ``rerank_query``: score the candidates against this text instead of
        ``query_text`` (HyDE retrieves with a written passage but ranks against the
        question).

        ``outcome.timings`` holds this call's per-stage milliseconds. ``prefetch``
        (optional) is started with the rerank pool and runs while the reranker
        scores it. Its result lands in ``outcome.prefetched`` - None when it failed,
        when nothing was reranked or when the rerank failed - and whenever it is set,
        the final nodes are a subset of the pool it was given.
        """
        timings: Dict[str, float] = {}
        token = _STAGE_TIMINGS.set(timings)
        started = time.perf_counter()
        try:
            try:
                fused, dense, sparse, dense_raw, sparse_raw = await self._retrieve(
                    query_text, settings, self.candidate_depth(settings))
            except Exception as e:  # noqa: BLE001 - re-raised unless it is the missing table
                if not is_missing_table_error(e, self._table_name()):
                    raise
                # Nothing was ever indexed into this folder: its vector table does
                # not exist yet. That is an empty folder, not a failed search.
                logger.info(f"Search on a folder with no index table yet: {self._table_name()}")
                return SearchOutcome(nodes=[], fusion=settings.fusion, timings=timings,
                                     not_indexed=True)
            pool = self.rerank_pool(fused, dense, sparse, settings) if self._reranker else fused
            # Snapshot the fused order and scores: rerank rewrites node.score in place.
            outcome = SearchOutcome(nodes=[], candidates=len(pool),
                                    dense=_with_scores(dense, dense_raw),
                                    sparse=_with_scores(sparse, sparse_raw),
                                    fused=_with_scores(fused, _snapshot(fused)),
                                    fusion=settings.fusion, timings=timings)
            if self._reranker and pool:
                from src.domain.rag.rerank_policy import rerank

                # Work that only needs the candidates (e.g. the merge / neighbour
                # lookups of AutoMergingRetriever) overlaps the rerank HTTP call.
                side = _start_prefetch(prefetch, pool)
                try:
                    t0 = time.perf_counter()
                    rr = await rerank(self._reranker, rerank_query or query_text, list(pool),
                                      settings.top_k)
                    record_stage("rerank", t0)
                except BaseException:  # cancelled request: do not leave the task behind
                    if side is not None:
                        side.cancel()
                    raise
                prefetched = await _finish_prefetch(side)
                if rr.failed:
                    # Retrieval order instead: the fused top_k, which need not lie in
                    # the pool, so the prefetch does not cover it.
                    outcome.nodes = list(fused)[: settings.top_k]
                else:
                    outcome.nodes = rr.nodes
                    outcome.prefetched = prefetched
                outcome.top_score = rr.top_score
                outcome.reranked = not rr.failed
                outcome.rerank_failed = rr.failed
                return outcome
            # No reranker: RRF scores are rank-based (≈0.03), so the similarity cutoff
            # does not apply; concat already applied it to its dense half.
            outcome.nodes = list(fused)[: settings.top_k]
            return outcome
        finally:
            _STAGE_TIMINGS.reset(token)
            # A snapshot: auto-merge adds its merge / expand stages to the same dict later
            # and reports them itself (auto_merging._timing).
            metrics.observe_search(dict(timings), time.perf_counter() - started)


class _ScoredView:
    """A read-only (node, score) pair, so trace code can show raw per-path scores."""

    __slots__ = ("node", "score")

    def __init__(self, node, score):
        self.node = node
        self.score = score

    @property
    def metadata(self):
        return self.node.metadata

    @property
    def text(self):
        return self.node.text


def per_list_depths(settings: SearchSettings) -> Tuple[int, int]:
    """(dense, BM25) depth of a ``per_list`` rerank pool: the dense depth is never
    below 3 x top_k, so a deep top_k still gets a deep pool."""
    top_k = max(1, settings.top_k)
    dense_k = max(int(settings.rerank_dense_candidates or 0), top_k * RERANK_CANDIDATE_FACTOR)
    return dense_k, max(int(settings.rerank_sparse_candidates or 0), 0)


def _start_prefetch(prefetch, pool) -> Optional["asyncio.Task"]:
    if prefetch is None:
        return None
    return asyncio.ensure_future(prefetch(list(pool)))


async def _finish_prefetch(task) -> Any:
    """The prefetch result; None when there was none or it failed (callers then
    do the work themselves — a prefetch is an optimisation, never a dependency)."""
    if task is None:
        return None
    try:
        return await task
    except Exception as e:  # noqa: BLE001
        logger.debug(f"search prefetch failed, falling back: {e}")
        return None


def _usable_segmenter(stamp: Optional[str]) -> Optional[str]:
    """``stamp`` when queries can use it, else None (the configured segmenter)."""
    from src.domain.rag.text_segmenter import SEGMENTERS, configured_segmenter_name

    if not stamp or stamp not in SEGMENTERS:
        return None
    if stamp == "ckip" and configured_segmenter_name() != "ckip":
        try:
            from src.config.config_manager import Config

            profile = getattr(getattr(Config.get_config_model(), "rag", None), "profile", "local")
        except Exception:  # noqa: BLE001
            profile = "local"
        if profile == "cloud":
            return None
    return stamp


_ITERATIVE_SCAN_WARNED = False


async def _enable_iterative_scan(conn) -> None:
    """Turn on hnsw.iterative_scan for this transaction. pgvector before 0.8 does not
    know the setting: the filtered query then runs without it (it may return fewer
    than k rows), and that is logged once. A savepoint keeps the failed SET from
    aborting the transaction."""
    global _ITERATIVE_SCAN_WARNED
    try:
        async with conn.begin_nested():
            await conn.execute(_sql_text(ITERATIVE_SCAN_SQL))
    except Exception as e:  # noqa: BLE001
        if not _ITERATIVE_SCAN_WARNED:
            _ITERATIVE_SCAN_WARNED = True
            logger.warning(f"hnsw.iterative_scan unavailable (pgvector < 0.8?): filtered "
                           f"searches may return fewer results ({type(e).__name__}: {e})")


def _sql_text(sql: str):
    from sqlalchemy import text as _sql

    return _sql(sql)


def _with_scores(nodes: Sequence[Any], snapshot) -> List[Any]:
    return [_ScoredView(n.node, s) for n, (_, s) in zip(nodes, snapshot)]
