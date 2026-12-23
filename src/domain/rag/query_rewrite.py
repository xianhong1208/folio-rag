"""Query rewriting when the first search is weak (#17).

Every search runs once as asked. Only when ``SearchSettings.rewrite`` names a technique
and the reranker's best score for that search is below ``rewrite_threshold`` does one
LLM call (``rag.llm``) write other queries; they are searched and combined with the
first results. A well-asked question therefore costs nothing extra.

Techniques (``rag.retrieval.query_rewrite.technique``):

- ``rewrite``      one rewritten question, searched; the list with the better best
                   score is kept;
- ``rewrite_fuse`` the same, but both lists are merged (each passage keeps its best
                   score);
- ``multi_query``  three rewritten questions searched in parallel, fused with the
                   first list by reciprocal rank;
- ``hyde``         a short hypothetical answer passage is the retrieval query; its
                   candidates are ranked against the original question and merged;
- ``translate``    the question in the other language (zh <-> en), searched and merged.

When the LLM call fails or times out the first search's results are returned: they
are a complete answer on their own, so this is a fallback by design. The failure is
logged as a warning and recorded in ``outcome.rewrite["error"]``.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional

from src.log import get_api_logger

logger = get_api_logger()

# How many queries multi_query asks for.
MULTI_QUERY_N = 3
# Combine rule per technique: keep the better list, merge by best score, or RRF.
_BEST, _MERGE, _RRF = "best", "merge", "rrf"
COMBINE = {"rewrite": _BEST, "rewrite_fuse": _MERGE, "multi_query": _RRF,
           "hyde": _MERGE, "translate": _MERGE}
RRF_K = 60

_RULES = ("You help a search engine over a company's documents (Traditional Chinese and "
          "English: laws, policies, manuals, meeting notes). ")
PROMPTS = {
    "rewrite": _RULES + (
        "Rewrite the user's search question so it finds the passage that answers it: fix "
        "typos and wrong characters, spell out abbreviations and nicknames, and use the formal "
        "terms such a document would use. Keep the question's language and meaning; add no "
        "facts. Reply with the rewritten question only, on one line."),
    "multi_query": _RULES + (
        f"Write {MULTI_QUERY_N} different search queries for the user's question: fix typos, "
        "spell out abbreviations, use the formal terms such a document would use, and vary "
        "the wording. Keep the question's language and meaning. Reply with the queries only, "
        "one per line, no numbering."),
    "hyde": _RULES + (
        "Write a short passage (two or three sentences) as it would appear in a document "
        "that answers the user's question, in the question's language. Invent plausible "
        "details if you must; it is only used to search. Reply with the passage only."),
    "translate": _RULES + (
        "Translate the user's search question: Chinese into English, any other language into "
        "Traditional Chinese (Taiwan). Expand abbreviations. Reply with the translation only, "
        "on one line."),
}
PROMPTS["rewrite_fuse"] = PROMPTS["rewrite"]

_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)、]|[(（]?\d+[)）])\s*")


def parse_queries(text: str, technique: str, original: str) -> List[str]:
    """The queries in an LLM reply: one per line (HyDE: the whole passage), bullets and
    quotes stripped, each at most MAX_QUERY_CHARS, none equal to the original."""
    from src.domain.rag.query_limits import MAX_QUERY_CHARS

    text = (text or "").strip()
    if not text:
        return []
    if technique == "hyde":
        lines = [" ".join(text.split())]
    else:
        lines = [_BULLET.sub("", ln).strip().strip('"“”「」\'') for ln in text.splitlines()]
    want = MULTI_QUERY_N if technique == "multi_query" else 1
    out: List[str] = []
    for ln in lines:
        ln = ln[:MAX_QUERY_CHARS].strip()
        if len(ln) >= 2 and ln != original.strip() and ln not in out:
            out.append(ln)
        if len(out) >= want:
            break
    return out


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


async def generate(technique: str, query: str, timeout: float) -> List[str]:
    """The technique's queries for ``query`` (raises on an LLM failure or timeout)."""
    text = await asyncio.wait_for(asyncio.to_thread(_llm_call, technique, query, timeout),
                                  timeout=timeout)
    return parse_queries(text, technique, query)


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


def fuse_rrf(lists: List[List[Any]], top_k: int) -> List[Any]:
    """Reciprocal rank fusion of reranked lists; each passage keeps its best rerank score
    as ``score`` (the order is the fused one)."""
    fused: Dict[str, float] = {}
    best: Dict[str, Any] = {}
    for lst in lists:
        for rank, n in enumerate(lst):
            fused[_nid(n)] = fused.get(_nid(n), 0.0) + 1.0 / (RRF_K + rank + 1)
            cur = best.get(_nid(n))
            if cur is None or (n.score or 0.0) > (cur.score or 0.0):
                best[_nid(n)] = n
    order = sorted(best, key=lambda i: fused[i], reverse=True)[:top_k]
    return [best[i] for i in order]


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
    if technique not in COMBINE or not is_weak(first, settings.rewrite_threshold):
        return first
    info["fired"] = True
    t0 = time.perf_counter()
    try:
        queries = await generate(technique, query, settings.rewrite_timeout)
    except Exception as e:  # noqa: BLE001 - fallback by design: the first search stands
        info["error"] = f"{type(e).__name__}: {e}"[:300] or type(e).__name__
        info["llm_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        logger.warning(f"[QUERY_REWRITE] {technique} LLM call failed, returning the first "
                       f"search's results: {info['error']}")
        return first
    info["llm_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    info["queries"] = queries
    if not queries:
        info["error"] = "the LLM returned no usable query"
        logger.warning(f"[QUERY_REWRITE] {technique}: no usable query in the LLM reply")
        return first
    once = replace(settings, rewrite="off")
    rerank_query = query if technique == "hyde" else None
    t1 = time.perf_counter()
    others = await asyncio.gather(*(searcher.search_once(q, once, rerank_query=rerank_query)
                                    for q in queries))
    info["search_ms"] = round((time.perf_counter() - t1) * 1000, 1)
    usable = [o for o in others if o.reranked and o.nodes]
    if not usable:
        info["kept"] = "first"
        return first
    combine = COMBINE[technique]
    if combine == _BEST:
        best = max(usable, key=lambda o: o.top_score or 0.0)
        if (best.top_score or 0.0) <= (first.top_score or 0.0):
            info["kept"] = "first"
            return first
        nodes = list(best.nodes)
        info["kept"] = "rewrite"
    elif combine == _MERGE:
        nodes = merge_by_score([first.nodes] + [o.nodes for o in usable], settings.top_k)
        info["kept"] = "merged"
    else:
        nodes = fuse_rrf([first.nodes] + [o.nodes for o in usable], settings.top_k)
        info["kept"] = "fused"
    top = max([first.top_score or 0.0] + [o.top_score or 0.0 for o in usable])
    info["top_score"] = top
    timings = dict(first.timings)
    timings["rewrite_llm"] = info["llm_ms"]
    timings["rewrite_search"] = info["search_ms"]
    # The per-path lists (dense / BM25 / fused) stay the first search's: the trace
    # shows where each final hit ranked for the question as asked.
    return replace(first, nodes=nodes, top_score=top,
                   candidates=first.candidates + sum(o.candidates for o in usable),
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
        return "rewrite"
