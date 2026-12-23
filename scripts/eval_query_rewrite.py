"""Query-rewriting eval (#17) against a running Folio server — HTTP only.

    python scripts/eval_query_rewrite.py --token-file <json> [--runs 3] [--threshold 0.9]

For each configuration (rewriting off, then each technique of
``rag.retrieval.query_rewrite``) it sets the runtime settings through
PUT /api/admin/settings (rag:admin needed), asks every question of the golden set
(evals/rag/golden_qa.yaml) and the hard set (evals/rag/golden_qa_hard.yaml) through the
MCP search tool with its defaults, and scores Recall@5/10, MRR@10 and nDCG@10 exactly
like scripts/eval_retrieval.py (same gold localisation). Runs are interleaved
(run 1 of every configuration, then run 2, ...) so drift on the shared models hits every
configuration alike. Per configuration and set it reports the mean and the min-max
spread over the runs, latency p50/p95 (all questions, and the questions whose weak
branch fired), and how often the weak branch fired or its LLM call failed.

The settings are reset to the server's configured values at the end. Writes
evals/baselines/rag-<date>-<label>.{json,md}.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import httpx

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import eval_retrieval as er  # noqa: E402
from evals import retrieval_metrics as rm  # noqa: E402

# The techniques rag.retrieval.query_rewrite offers. The 2026-12-23 report also measured
# rewrite_fuse, multi_query and hyde (commit efadaeb); they were dropped.
TECHNIQUES = ("rewrite", "translate")
METRICS = ("recall@5", "recall@10", "mrr@10", "ndcg@10")
PREFIX = "rag.retrieval.query_rewrite."


def put_settings(api: er.Folio, values: dict) -> None:
    api.http.put("/api/admin/settings", json={"settings": values},
                 headers={"X-RAG-Console": "1", "Origin": api.base}).raise_for_status()


def reset_settings(api: er.Folio, paths) -> None:
    for p in paths:
        r = api.http.delete(f"/api/admin/settings/{p}",
                            headers={"X-RAG-Console": "1", "Origin": api.base})
        if r.status_code not in (200, 404):
            r.raise_for_status()


async def ask_all(api: er.Folio, questions: List[dict], loc: dict,
                  tool: str = "") -> List[dict]:
    rows = []
    async with api.mcp_client() as client:
        tool = tool or await er.mcp_tool_name(client)
        for q in questions:
            m = await er.mcp_search(client, tool, q["question"])
            res = er.mcp_results(m["data"])
            row = {"id": q["id"], "type": q["type"], "lang": q["lang"],
                   "answerable": bool(q.get("evidence")), "ms": round(m["ms"], 1),
                   "top_relevance": m["data"].get("top_relevance")}
            row.update(er.score_results(res, q, loc["gold"].get(q["id"], {}), ks=(5, 10)))
            rw = m["data"].get("rewrite") or {}
            row["fired"] = bool(rw.get("fired"))
            if rw.get("fired"):
                row["rewrite"] = {k: rw.get(k) for k in
                                  ("queries", "kept", "error", "llm_ms", "search_ms", "top_score")}
            rows.append(row)
    return rows


def summarise(rows: List[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    fired = [r for r in rows if r["fired"]]
    out = {m: round(rm.mean(r[m] for r in ans if m in r), 4) for m in METRICS}
    out.update({
        "n": len(rows), "n_answerable": len(ans),
        "fired": len(fired), "fired_answerable": sum(1 for r in fired if r["answerable"]),
        "llm_errors": sum(1 for r in fired if (r.get("rewrite") or {}).get("error")),
        "latency_ms_p50": round(rm.percentile([r["ms"] for r in rows], 50), 1),
        "latency_ms_p95": round(rm.percentile([r["ms"] for r in rows], 95), 1),
        "fired_latency_ms_p50": (round(rm.percentile([r["ms"] for r in fired], 50), 1)
                                 if fired else None),
        "fired_latency_ms_p95": (round(rm.percentile([r["ms"] for r in fired], 95), 1)
                                 if fired else None),
    })
    return out


def aggregate(per_run: List[dict]) -> dict:
    """Mean and min/max of every number over the runs."""
    out = {}
    for k in per_run[0]:
        vals = [s[k] for s in per_run if s.get(k) is not None]
        if not vals:
            out[k] = None
            continue
        out[k] = {"mean": round(sum(vals) / len(vals), 4), "min": min(vals), "max": max(vals)}
    return out


def changed_questions(base_rows: List[dict], rows: List[dict]) -> Dict[str, List[str]]:
    """Answerable questions whose first-hit rank got better / worse than with rewriting off
    (run 1 of each)."""
    base = {r["id"]: r for r in base_rows}
    better, worse = [], []
    for r in rows:
        b = base.get(r["id"])
        if not r["answerable"] or b is None:
            continue
        x, y = b.get("first_rank") or 99, r.get("first_rank") or 99
        if y < x:
            better.append(f"{r['id']} ({x if x < 99 else '-'}→{y})")
        elif y > x:
            worse.append(f"{r['id']} ({x}→{y if y < 99 else '-'})")
    return {"better": better, "worse": worse}


def fmt_range(a) -> str:
    if a is None:
        return "—"
    if a["min"] == a["max"]:
        return f"{a['mean']:.3f}"
    return f"{a['mean']:.3f} ({a['min']:.3f}–{a['max']:.3f})"


def fmt_ms(a) -> str:
    return "—" if a is None else f"{a['mean']:.0f} ({a['min']:.0f}–{a['max']:.0f})"


def markdown(rep: dict) -> str:
    L = [f"# Query rewriting (#17) — {rep['date']} — `{rep['label']}`", "",
         f"Folio at {rep['server']} (code `{rep['code_ref']}`), folder `{rep['folder']}`; "
         f"{rep['runs']} runs per configuration, interleaved; weak = best rerank score below "
         f"{rep['threshold']}. MCP search with its defaults (top_k "
         f"{rep['config'].get('rag.retrieval.default_top_k')}). Scores: mean over the runs, "
         "min–max in brackets when the runs differ. Models: "
         + ", ".join(f"{k} `{v}`" for k, v in rep["models"].items()) + ".", ""]
    for set_name in rep["sets"]:
        L += [f"## {set_name} set", "",
              "| configuration | R@5 | R@10 | MRR@10 | nDCG@10 | fired (answerable) | LLM errors "
              "| latency p50 ms | p95 ms | fired p50 ms | fired p95 ms |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for cfg in rep["configs"]:
            a = rep["results"][cfg][set_name]["summary"]
            L.append(f"| {cfg} | {fmt_range(a['recall@5'])} | {fmt_range(a['recall@10'])} | "
                     f"{fmt_range(a['mrr@10'])} | {fmt_range(a['ndcg@10'])} | "
                     f"{a['fired']['mean']:.0f}/{a['n']['mean']:.0f} "
                     f"({a['fired_answerable']['mean']:.0f}) | {a['llm_errors']['mean']:.0f} | "
                     f"{fmt_ms(a['latency_ms_p50'])} | {fmt_ms(a['latency_ms_p95'])} | "
                     f"{fmt_ms(a['fired_latency_ms_p50'])} | {fmt_ms(a['fired_latency_ms_p95'])} |")
        L.append("")
        for cfg in rep["configs"][1:]:
            ch = rep["results"][cfg][set_name]["changed_vs_off"]
            if ch["better"] or ch["worse"]:
                L.append(f"- {cfg}: first hit better on {', '.join(ch['better']) or 'none'}; "
                         f"worse on {', '.join(ch['worse']) or 'none'} (run 1, rank off→on)")
        L.append("")
    L += ["## Weak-branch rewrites (hard set, run 1)", ""]
    for cfg in rep["configs"][1:]:
        rows = rep["results"][cfg].get("hard", {}).get("per_question_run1") or []
        fired = [r for r in rows if r["fired"]]
        L.append(f"<details><summary>{cfg}: {len(fired)} fired</summary>\n")
        for r in fired:
            rw = r.get("rewrite") or {}
            L.append(f"- {r['id']}: kept {rw.get('kept')}, rank {r.get('first_rank') or '-'}; "
                     + (f"error {rw['error']}" if rw.get("error") else
                        " / ".join(q[:120] for q in rw.get("queries") or [])))
        L += ["", "</details>", ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--server", default="http://127.0.0.1:5039")
    ap.add_argument("--token-file", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--configs", default="off," + ",".join(TECHNIQUES),
                    help="comma-separated: off and/or techniques")
    ap.add_argument("--sets", default="golden,hard")
    ap.add_argument("--label", default="query-rewrite")
    ap.add_argument("--out", default=str(er.OUT_DIR))
    ap.add_argument("--tool", default="",
                    help="MCP tool name of the eval folder (default: found with tools/list; "
                         "needed when auth is off, which hides per-folder tools from the list)")
    args = ap.parse_args()

    token = json.loads(Path(args.token_file).read_text())["token"]
    api = er.Folio(args.server, token)
    folder = er.ensure_indexed(api)
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    sets = {s: er.load_questions(er.QA_SETS[s]) for s in args.sets.split(",")}
    locs = {s: er.localise_gold(api, folder, qs) for s, qs in sets.items()}
    config = er.settings_snapshot(api)
    paths = [PREFIX + k for k in ("enabled", "technique", "threshold")]
    rows: Dict[str, Dict[str, List[List[dict]]]] = {c: {s: [] for s in sets} for c in configs}
    started = time.time()
    try:
        for run in range(1, args.runs + 1):
            for cfg in configs:
                if cfg == "off":
                    put_settings(api, {PREFIX + "enabled": False})
                else:
                    put_settings(api, {PREFIX + "enabled": True, PREFIX + "technique": cfg,
                                       PREFIX + "threshold": args.threshold})
                for s, qs in sets.items():
                    r = asyncio.run(ask_all(api, qs, locs[s], args.tool))
                    rows[cfg][s].append(r)
                    sm = summarise(r)
                    er.log(f"run {run} {cfg:12s} {s:6s} R@5 {sm['recall@5']:.3f} "
                           f"MRR {sm['mrr@10']:.3f} fired {sm['fired']} errors {sm['llm_errors']} "
                           f"p50 {sm['latency_ms_p50']} ms ({time.time() - started:.0f}s)")
    finally:
        try:
            reset_settings(api, paths)
        except httpx.HTTPError as e:
            er.log(f"could not reset the query_rewrite settings: {e}")

    results = {}
    for cfg in configs:
        results[cfg] = {}
        for s in sets:
            per_run = [summarise(r) for r in rows[cfg][s]]
            results[cfg][s] = {
                "summary": aggregate(per_run), "per_run": per_run,
                "changed_vs_off": (changed_questions(rows["off"][s][0], rows[cfg][s][0])
                                   if "off" in rows and cfg != "off" else None),
                "per_question_run1": rows[cfg][s][0]}
    date = datetime.date.today().isoformat()
    models = {k.split(".")[1]: config.get(k) for k in
              ("rag.embedding.model", "rag.rerank.model", "rag.llm.model") if config.get(k)}
    rep = {"date": date, "label": args.label, "code_ref": er.git_short_sha(),
           "server": args.server, "runs": args.runs, "threshold": args.threshold,
           "folder": folder["name"], "configs": configs, "sets": list(sets),
           "question_sets": {s: {"file": str(er.QA_SETS[s].relative_to(REPO)), "n": len(qs),
                                 "sha256": er.sha256_file(er.QA_SETS[s])}
                             for s, qs in sets.items()},
           "models": models, "config": config, "results": results}
    stem = Path(args.out) / f"rag-{date}-{args.label}"
    stem.with_suffix(".json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n",
                                         encoding="utf-8")
    stem.with_suffix(".md").write_text(markdown(rep), encoding="utf-8")
    er.log(f"wrote {stem}.json and .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
