"""Query rewriting when the first search is weak (#17, src/domain/rag/query_rewrite.py).

Requirements (issue #17, Tony 2026-12-23):
- rewrite only when the first search is weak (best rerank score below the threshold):
  a well-asked question makes no LLM call;
- the setting is off by default; off = no LLM call;
- the MCP search tool takes an optional ``rewrite`` argument that overrides the setting
  both ways, and a call without it reaches the backend exactly as before;
- an LLM failure or timeout returns the first search's results, records the error in
  the trace and logs a warning;
- the trace and the MCP response show whether the weak branch fired and the queries.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from src.config import runtime_overrides as ro
from src.config.model import QueryRewriteConfig
from src.domain.rag import query_rewrite as qr
from src.domain.rag.hybrid_search import HybridSearcher, SearchSettings, cache_fingerprint

LLM = "src.domain.rag.query_rewrite._llm_call"


def nws(nid, text=None):
    return NodeWithScore(node=TextNode(id_=nid, text=text or f"text {nid}",
                                       metadata={"file_id": "f", "file_name": "a.md",
                                                 "node_role": "leaf"}), score=0.0)


class TableReranker:
    """Scores each (query, node) pair from a table; records the queries it saw."""

    def __init__(self, table):
        self.table = table          # {(query, node_id): score}; default 0.1
        self.queries = []

    async def arerank(self, query, nodes, top_n=None):
        self.queries.append(query)
        for n in nodes:
            n.score = self.table.get((query, n.node.node_id), 0.1)
        ranked = sorted(nodes, key=lambda n: n.score, reverse=True)
        return ranked[:top_n] if top_n else ranked


def searcher(corpus_by_query, reranker):
    """A HybridSearcher whose dense path returns ``corpus_by_query[query]`` (BM25 empty)."""
    s = HybridSearcher(MagicMock(), reranker=reranker, index=MagicMock())
    s.dense = AsyncMock(side_effect=lambda q, k: [nws(i) for i in corpus_by_query.get(q, [])][:k])
    s.sparse = AsyncMock(side_effect=lambda q, k, st: [])
    return s


def settings(technique="rewrite", threshold=0.95, timeout=5.0, top_k=3):
    return SearchSettings(top_k=top_k, rewrite=technique, rewrite_threshold=threshold,
                          rewrite_timeout=timeout)


def ids(outcome):
    return [n.node.node_id for n in outcome.nodes]


Q = "how fast should a sev3 get looked at"
RQ = "What is the response target for severity level SEV-3?"


def weak_then_strong():
    """The question as asked finds only weak passages; the rewritten one finds the answer."""
    rr = TableReranker({(Q, "a"): 0.40, (Q, "b"): 0.30, (RQ, "gold"): 0.99, (RQ, "a"): 0.20})
    return searcher({Q: ["a", "b"], RQ: ["gold", "a"]}, rr), rr


# ------------------------------------------------------------- weak-only trigger


async def test_strong_first_search_makes_no_llm_call():
    rr = TableReranker({(Q, "a"): 0.99})
    s = searcher({Q: ["a", "b"]}, rr)
    with patch(LLM) as llm:
        out = await s.search(Q, settings(threshold=0.95))
    llm.assert_not_called()
    assert ids(out)[0] == "a"
    assert out.rewrite == {"technique": "rewrite", "threshold": 0.95,
                           "first_top_score": 0.99, "fired": False}


async def test_weak_first_search_rewrites_and_keeps_the_better_list():
    s, rr = weak_then_strong()
    with patch(LLM, return_value=RQ) as llm:
        out = await s.search(Q, settings())
    llm.assert_called_once()
    assert ids(out)[0] == "gold"
    assert out.top_score == pytest.approx(0.99)
    assert out.rewrite["fired"] is True and out.rewrite["queries"] == [RQ]
    assert out.rewrite["kept"] == "rewrite"
    assert "rewrite_llm" in out.timings and "rewrite_search" in out.timings


async def test_rewrite_that_scores_no_better_keeps_the_first_list():
    rr = TableReranker({(Q, "a"): 0.50, (RQ, "x"): 0.30})
    s = searcher({Q: ["a"], RQ: ["x"]}, rr)
    with patch(LLM, return_value=RQ):
        out = await s.search(Q, settings())
    assert ids(out) == ["a"] and out.rewrite["kept"] == "first"


async def test_score_at_the_threshold_is_not_weak():
    rr = TableReranker({(Q, "a"): 0.95})
    s = searcher({Q: ["a"]}, rr)
    with patch(LLM) as llm:
        out = await s.search(Q, settings(threshold=0.95))
    llm.assert_not_called()
    assert out.rewrite["fired"] is False


async def test_without_a_reranker_nothing_is_weak():
    s = HybridSearcher(MagicMock(), reranker=None, index=MagicMock())
    s.dense = AsyncMock(side_effect=lambda q, k: [nws("a")])
    s.sparse = AsyncMock(side_effect=lambda q, k, st: [])
    with patch(LLM) as llm:
        out = await s.search(Q, settings(threshold=1.0))
    llm.assert_not_called()
    assert out.rewrite["fired"] is False


# ------------------------------------------------------------------- setting off


async def test_setting_off_makes_no_llm_call_and_no_rewrite_record():
    s, _ = weak_then_strong()
    with patch(LLM) as llm:
        out = await s.search(Q, settings(technique="off"))
    llm.assert_not_called()
    assert out.rewrite is None and ids(out)[0] == "a"


def test_off_by_default():
    assert QueryRewriteConfig().enabled is False
    st = SearchSettings()
    assert st.rewrite == "off"


def test_settings_follow_the_config():
    retrieval = SimpleNamespace(default_top_k=5, query_rewrite=QueryRewriteConfig(
        enabled=True, technique="multi_query", threshold=0.8, timeout=3))
    with patch("src.config.config_manager.Config.get_config_model",
               return_value=SimpleNamespace(rag=SimpleNamespace(retrieval=retrieval))):
        st = SearchSettings.from_config()
        off = SearchSettings.from_config(rewrite="off")
    assert (st.rewrite, st.rewrite_threshold, st.rewrite_timeout) == ("multi_query", 0.8, 3.0)
    assert off.rewrite == "off"


def test_a_cached_result_never_crosses_the_switch():
    a = cache_fingerprint("q", SearchSettings(rewrite="off"))
    b = cache_fingerprint("q", SearchSettings(rewrite="rewrite"))
    c = cache_fingerprint("q", SearchSettings(rewrite="rewrite", rewrite_threshold=0.5))
    assert len({a, b, c}) == 3


def test_runtime_settings_are_live_and_checked():
    for leaf in ("enabled", "technique", "threshold", "timeout"):
        assert ro.EDITABLE[f"rag.retrieval.query_rewrite.{leaf}"] == "live"
    assert ro._check_constraints("rag.retrieval.query_rewrite.technique", "rewrite") == "rewrite"
    with pytest.raises(ValueError, match="must be one of"):
        ro._check_constraints("rag.retrieval.query_rewrite.technique", "magic")
    with pytest.raises(ValueError, match="between 0 and 1"):
        ro._check_constraints("rag.retrieval.query_rewrite.threshold", 1.5)


# ----------------------------------------------------------- LLM failure fallback


async def test_llm_error_returns_the_first_results_and_records_it(caplog):
    s, rr = weak_then_strong()
    warnings = []
    with patch(LLM, side_effect=RuntimeError("502 Bad Gateway")), \
         patch.object(qr.logger, "warning", side_effect=warnings.append):
        out = await s.search(Q, settings())
    assert ids(out)[0] == "a" and out.top_score == pytest.approx(0.40)
    assert out.rewrite["fired"] is True and "502 Bad Gateway" in out.rewrite["error"]
    assert rr.queries == [Q]          # no second search
    assert warnings and "first search" in warnings[0]


async def test_llm_timeout_returns_the_first_results_within_the_timeout():
    s, _ = weak_then_strong()

    def slow(*_a, **_k):
        time.sleep(1.0)
        return RQ

    t0 = time.perf_counter()
    with patch(LLM, side_effect=slow):
        out = await s.search(Q, settings(timeout=0.2))
    assert time.perf_counter() - t0 < 0.9  # timing: the 0.2 s timeout, far below the 1 s call
    assert ids(out)[0] == "a" and "Timeout" in out.rewrite["error"]


async def test_empty_llm_reply_returns_the_first_results():
    s, _ = weak_then_strong()
    with patch(LLM, return_value="   "):
        out = await s.search(Q, settings())
    assert ids(out)[0] == "a" and out.rewrite["error"]


# -------------------------------------------------------------------- techniques


async def test_hyde_retrieves_with_the_passage_but_ranks_against_the_question():
    passage = "SEV-3 incidents: ticket triaged within 1 working day."
    rr = TableReranker({(Q, "a"): 0.40, (Q, "gold"): 0.97})
    s = searcher({Q: ["a"], passage: ["gold"]}, rr)
    with patch(LLM, return_value=passage):
        out = await s.search(Q, settings(technique="hyde"))
    assert rr.queries == [Q, Q]       # the passage is never sent to the reranker
    assert ids(out) == ["gold", "a"] and out.rewrite["kept"] == "merged"


async def test_multi_query_searches_each_query_and_fuses():
    qs = ["SEV-3 response target", "severity 3 triage time", "SEV-3 ticket deadline"]
    rr = TableReranker({(Q, "a"): 0.40, (qs[0], "gold"): 0.9, (qs[1], "gold"): 0.9,
                        (qs[2], "c"): 0.8})
    s = searcher({Q: ["a"], qs[0]: ["gold"], qs[1]: ["gold"], qs[2]: ["c"]}, rr)
    with patch(LLM, return_value="1. " + qs[0] + "\n- " + qs[1] + "\n" + qs[2]):
        out = await s.search(Q, settings(technique="multi_query"))
    assert sorted(rr.queries) == sorted([Q] + qs)
    assert ids(out)[0] == "gold" and out.rewrite["queries"] == qs


def test_parse_queries_strips_bullets_and_drops_the_original():
    assert qr.parse_queries('1. "alpha"\n2) beta\n- alpha\nQ', "multi_query", "Q") == \
        ["alpha", "beta"]
    assert qr.parse_queries("line one\nline two", "rewrite", "Q") == ["line one"]
    assert qr.parse_queries("a b\nc d", "hyde", "Q") == ["a b c d"]


# ------------------------------------------------------------ MCP argument + trace


def test_request_override():
    assert qr.rewrite_for_request(None) is None
    assert qr.rewrite_for_request(False) == "off"
    cfg = SimpleNamespace(rag=SimpleNamespace(retrieval=SimpleNamespace(
        query_rewrite=QueryRewriteConfig(enabled=False, technique="hyde"))))
    with patch("src.config.config_manager.Config.get_config_model", return_value=cfg):
        assert qr.rewrite_for_request(True) == "hyde"


async def test_mcp_tool_passes_rewrite_only_when_given():
    from src.fastmcp_tools.dynamic_tool_manager import _make_tool_func

    backend = AsyncMock(return_value=[])
    tool = _make_tool_func("docs", backend)
    await tool(query="q")
    assert "rewrite" not in backend.await_args.kwargs      # older backends keep working
    await tool(query="q", rewrite=False)
    assert backend.await_args.kwargs["rewrite"] is False


def _retriever(outcome_rewrite):
    r = MagicMock()
    r.aquery = AsyncMock(return_value=[])
    r.last_outcome = SimpleNamespace(score_type="rerank", top_score=0.4, timings={},
                                     not_indexed=False, rewrite=outcome_rewrite)
    return r


@pytest.mark.parametrize("arg,setting_on,expected", [
    (False, True, "off"), (True, False, "rewrite"), (None, True, None)])
async def test_mcp_argument_overrides_the_setting(arg, setting_on, expected):
    from src.domain.rag.agentic_handlers import handle_search

    cfg = SimpleNamespace(rag=SimpleNamespace(retrieval=SimpleNamespace(
        default_top_k=5, query_rewrite=QueryRewriteConfig(enabled=setting_on))))
    r = _retriever(None)
    with patch("src.config.config_manager.Config.get_config_model", return_value=cfg):
        await handle_search(query="tea time", folder=SimpleNamespace(id=1, name="docs"),
                            retriever=r, top_k=5, expand_context=False, rewrite=arg)
    st = r.aquery.await_args.kwargs["settings"]
    if expected is None:      # no override: the retriever reads the live setting itself
        assert st is None
    else:
        assert st.rewrite == expected


async def test_mcp_response_adds_rewrite_and_keeps_old_fields():
    from src.domain.rag.agentic_handlers import handle_search

    info = {"technique": "rewrite", "fired": True, "queries": [RQ], "kept": "rewrite"}
    with patch("src.config.config_manager.Config.get_config_model",
               return_value=SimpleNamespace(rag=SimpleNamespace(retrieval=SimpleNamespace()))):
        out = await handle_search(query="tea time", folder=SimpleNamespace(id=1, name="docs"),
                                  retriever=_retriever(info), top_k=5, expand_context=False)
        plain = await handle_search(query="tea time", folder=SimpleNamespace(id=1, name="docs"),
                                    retriever=_retriever(None), top_k=5, expand_context=False)
    assert out["rewrite"] == info
    assert "rewrite" not in plain
    assert set(plain) <= set(out)


async def test_trace_shows_the_rewrite():
    from src.domain.rag.query_engine import QueryEngine

    s, _ = weak_then_strong()
    engine = QueryEngine(vector_store=MagicMock(), searcher=s)
    with patch(LLM, return_value=RQ):
        tr = await engine.atrace(Q, settings())
    assert tr["rewrite"]["fired"] is True and tr["rewrite"]["queries"] == [RQ]
    assert tr["results"][0]["metadata"]["node_id"] == "gold"
    with patch(LLM) as llm:
        off = await engine.atrace(Q, settings(technique="off"))
    llm.assert_not_called()
    assert off["rewrite"] is None


async def test_llm_call_uses_the_llm_role_without_retries():
    cfg = MagicMock()
    cfg.model_copy.return_value = cfg
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=RQ))])
    with patch("src.domain.rag.llm_client.role_llm", return_value=cfg), \
         patch("src.domain.rag.llm_client.create_openai_client", return_value=client), \
         patch("src.domain.rag.llm_client.model_name", return_value="m"):
        out = await qr.generate("rewrite", Q, 4.0)
    assert out == [RQ]
    cfg.model_copy.assert_called_once_with(update={"timeout": 4.0, "max_retries": 0})
    kw = client.chat.completions.create.call_args.kwargs
    assert kw["model"] == "m" and kw["messages"][-1]["content"] == Q


def test_every_technique_has_a_prompt_and_a_combine_rule():
    from src.config.model import QUERY_REWRITE_TECHNIQUES

    assert set(QUERY_REWRITE_TECHNIQUES) == set(qr.COMBINE) == set(qr.PROMPTS)


async def test_concurrent_searches_do_not_share_rewrite_state():
    s, _ = weak_then_strong()
    strong = TableReranker({(Q, "a"): 0.99})
    s2 = searcher({Q: ["a"]}, strong)
    with patch(LLM, return_value=RQ):
        a, b = await asyncio.gather(s.search(Q, settings()), s2.search(Q, settings()))
    assert a.rewrite["fired"] is True and b.rewrite["fired"] is False
