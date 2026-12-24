"""Figure eval (#18) against a running Folio server — HTTP only.

    python scripts/eval_figures.py --token-file <json> --folder <name> [--runs 3] [--out <json>]

Indexes evals/rag/figures/documents/ into ``--folder`` through the console API (the same
reconcile-and-wait as scripts/eval_retrieval.py), then asks every question of
evals/rag/figures/figure_qa.yaml through POST /api/search (passages, top 10, no auto-merge)
``--runs`` times. A question is answered at k when one of the top-k passages comes from the
question's file and contains every one of its ``terms`` (case-insensitive). The answers are
drawn only inside images, so without figure descriptions recall is expected to be about 0.

Index the folder once per configuration (figures off: no vision model; figures on) under
different folder names, and compare the two result files. The token file is the same JSON as
for eval_retrieval.py ({"token": ...}); the token is never printed.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.eval_retrieval import Folio, ensure_indexed, log  # noqa: E402

DOCS = REPO / "evals" / "rag" / "figures" / "documents"
QA = REPO / "evals" / "rag" / "figures" / "figure_qa.yaml"
KS = (1, 5, 10)


def answered(results: list, q: dict, k: int) -> bool:
    terms = [t.lower() for t in q["terms"]]
    for r in results[:k]:
        md = r.get("metadata") or {}
        text = (r.get("text") or "").lower()
        if md.get("file_name") == q["file"] and all(t in text for t in terms):
            return True
    return False


def run(api: Folio, folder: str, questions: list) -> dict:
    hits = {k: 0 for k in KS}
    ms = []
    misses = []
    for q in questions:
        t0 = time.perf_counter()
        data = api.search({"query": q["question"], "folders": [folder], "group_by": "passage",
                           "top_k": max(KS), "auto_merge": False})
        ms.append((time.perf_counter() - t0) * 1000)
        res = data.get("results") or []
        for k in KS:
            hits[k] += answered(res, q, k)
        if not answered(res, q, 5):
            misses.append(q["id"])
    n = len(questions)
    return {**{f"recall@{k}": hits[k] / n for k in KS}, "median_ms": statistics.median(ms),
            "missed@5": misses}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:5039")
    ap.add_argument("--token-file", required=True)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out")
    args = ap.parse_args()
    token = json.loads(Path(args.token_file).read_text())["token"]
    api = Folio(args.server, token)
    corpus = sorted(p for p in DOCS.iterdir() if p.is_file())
    t0 = time.time()
    ensure_indexed(api, name=args.folder, corpus=corpus)
    index_s = time.time() - t0
    fid = api.folder_by_name(args.folder)["id"]
    files = []
    for f in api.files(fid):
        chunks = api.chunks(fid, f["id"])
        files.append({"name": f["name"], "chunks": len(chunks),
                      "figures": sum(1 for c in chunks if (c.get("metadata") or {}).get("content_type") == "picture"
                                     or c.get("content_type") == "picture"),
                      "warning": f.get("warning") or f.get("parse_warning")})
    questions = yaml.safe_load(QA.read_text())
    runs = [run(api, args.folder, questions) for _ in range(args.runs)]
    out = {"folder": args.folder, "questions": len(questions), "index_seconds": round(index_s, 1),
           "files": files, "runs": runs}
    for k in KS:
        vals = [r[f"recall@{k}"] for r in runs]
        out[f"recall@{k}"] = {"mean": statistics.mean(vals), "min": min(vals), "max": max(vals)}
    text = json.dumps(out, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text)
    log(text)


if __name__ == "__main__":
    main()
