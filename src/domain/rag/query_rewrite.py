"""Query rewriting when the first search is weak (#17).

Every search runs once as asked. Only when ``SearchSettings.rewrite`` names a technique
and the reranker's best score for that search is below ``rewrite_threshold`` does one
LLM call (``rag.llm``) write a second query; it is searched and combined with the first
results. A well-asked question therefore costs nothing extra.

Techniques (``rag.retrieval.query_rewrite.technique``):

- ``translate``  the question in the other language (Chinese <-> English); both result
                 lists are merged, each passage with its best score;
- ``rewrite``    one corrected question in the same language (typos, abbreviations,
                 the documents' own terms); the list with the better best score is kept.

Multi-query (three rewrites, RRF) and HyDE (a hypothetical answer passage as the query)
were measured too and dropped: neither beat ``rewrite`` on the hard set
(evals/baselines/rag-2026-12-23-query-rewrite.md).

When the LLM call fails or times out the first search's results are returned: they
are a complete answer on their own, so this is a fallback by design. The failure is
logged as a warning and recorded in ``outcome.rewrite["error"]``.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional

from src.log import get_api_logger

logger = get_api_logger()

_RULES = ("You help a search engine over a company's documents (Traditional Chinese and "
          "English: laws, policies, manuals, meeting notes). ")
PROMPTS = {
    "translate": _RULES + (
        "Translate the user's search question: Chinese into English, any other language into "
        "Traditional Chinese (Taiwan). Expand abbreviations. Reply with the translation only, "
        "on one line."),
    "rewrite": _RULES + (
        "Rewrite the user's search question so it finds the passage that answers it: fix "
        "typos and wrong characters, spell out abbreviations and nicknames, and use the formal "
        "terms such a document would use. Keep the question's language and meaning; add no "
        "facts. Reply with the rewritten question only, on one line."),
}


def parse_query(text: str, original: str) -> Optional[str]:
    """The query in an LLM reply: its first non-empty line without quotes, at most
    MAX_QUERY_CHARS; None when there is none or it equals the original."""
    from src.domain.rag.query_limits import MAX_QUERY_CHARS

    for line in (text or "").splitlines():
        q = line.strip().strip('"“”「」\'').strip()[:MAX_QUERY_CHARS]
        if len(q) >= 2:
            return None if q == original.strip() else q
    return None


def _llm_call(technique: str, query: str, timeout: float) -> str:
    """One chat completion with the ``rag.llm`` role (no retries: the timeout bounds the
    added latency)."""
    from src.domain.rag.llm_client import create_openai_client, model_name, role_llm

    cfg = role_llm("llm")
    try:
        cfg = cfg.model_copy(update={"timeout": timeout, "max_retries": 0})
    except AttributeError:  # plain stand-ins in tests
        pass
    client = create_openai_client(cfg, metrics_role="llm")
    r = client.chat.completions.create(
        model=model_name(cfg), temperature=0, max_tokens=1024,
        messages=[{"role": "system", "content": PROMPTS[technique]},
                  {"role": "user", "content": query}])
    return r.choices[0].message.content or ""


async def generate(technique: str, query: str, timeout: float) -> Optional[str]:
    """The technique's query for ``query`` (raises on an LLM failure or timeout)."""
    text = await asyncio.wait_for(asyncio.to_thread(_llm_call, technique, query, timeout),
                                  timeout=timeout)
    return parse_query(text, query)


def _nid(n) -> str:
    return n.node.node_id


def merge_by_score(lists: List[List[Any]], top_k: int) -> List[Any]:
    """One list from several reranked lists: each passage once, with its best score,
    best first."""
    best: Dict[str, Any] = {}
    for lst in lists:
        for n in lst:
            cur = best.get(_nid(n))
            if cur is None or (n.score or 0.0) > (cur.score or 0.0):
                best[_nid(n)] = n
    return sorted(best.values(), key=lambda n: n.score or 0.0, reverse=True)[:top_k]


def is_weak(outcome, threshold: float) -> bool:
    """The first search is weak: it was reranked and its best score is below the
    threshold (no reranker = rank-based scores, never weak)."""
    return bool(outcome.reranked) and outcome.top_score is not None and \
        float(outcome.top_score) < threshold


async def maybe_rewrite(searcher, query: str, settings, first):
    """Return ``first``, or a combined outcome when it is weak (see the module doc).
    Sets ``outcome.rewrite`` either way."""
    technique = settings.rewrite
    info: Dict[str, Any] = {"technique": technique, "threshold": settings.rewrite_threshold,
                            "first_top_score": first.top_score, "fired": False}
    first.rewrite = info
    if technique not in PROMPTS or not is_weak(first, settings.rewrite_threshold):
        return first
    info["fired"] = True
    t0 = time.perf_counter()
    try:
        second = await generate(technique, query, settings.rewrite_timeout)
    except Exception as e:  # noqa: BLE001 - fallback by design: the first search stands
        info["error"] = (f"{type(e).__name__}: {e}" if str(e) else type(e).__name__)[:300]
        info["llm_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        logger.warning(f"[QUERY_REWRITE] {technique} LLM call failed, returning the first "
                       f"search's results: {info['error']}")
        return first
    info["llm_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    if second is None:
        info["error"] = "the LLM returned no usable query"
        logger.warning(f"[QUERY_REWRITE] {technique}: no usable query in the LLM reply")
        return first
    info["queries"] = [second]
    t1 = time.perf_counter()
    other = await searcher.search_once(second, replace(settings, rewrite="off"))
    info["search_ms"] = round((time.perf_counter() - t1) * 1000, 1)
    if not (other.reranked and other.nodes):
        info["kept"] = "first"
        return first
    if technique == "rewrite":
        if (other.top_score or 0.0) <= (first.top_score or 0.0):
            info["kept"] = "first"
            return first
        nodes = list(other.nodes)
        info["kept"] = "rewrite"
    else:
        nodes = merge_by_score([first.nodes, other.nodes], settings.top_k)
        info["kept"] = "merged"
    top = max(first.top_score or 0.0, other.top_score or 0.0)
    info["top_score"] = top
    timings = dict(first.timings)
    timings["rewrite_llm"] = info["llm_ms"]
    timings["rewrite_search"] = info["search_ms"]
    # The per-path lists (dense / BM25 / fused) stay the first search's: the trace
    # shows where each final hit ranked for the question as asked.
    return replace(first, nodes=nodes, top_score=top,
                   candidates=first.candidates + other.candidates,
                   timings=timings, prefetched=None, rewrite=info)


def rewrite_for_request(override: Optional[bool]) -> Optional[str]:
    """``SearchSettings.rewrite`` for a request that sets the rewrite switch itself:
    None = keep the setting; False = "off"; True = the configured technique, even
    when the setting is off."""
    if override is None:
        return None
    if not override:
        return "off"
    try:
        from src.config.config_manager import Config

        return str(Config.get_config_model().rag.retrieval.query_rewrite.technique)
    except Exception:  # noqa: BLE001
        return "translate"
