"""Calibrate the sufficiency thresholds on a SEPARATE dev set (never on questions.jsonl).

Create data/dev_questions.jsonl with lines like
  {"id": "D01", "question": "...", "answerable": true}
(~8 answerable + ~8 unanswerable, none of them in questions.jsonl), then:  python dev_calibrate.py
Prints the sufficiency score of each question and the thresholds that best separate the two groups.
No LLM is needed.
"""
from __future__ import annotations

import json
import sys

from rag.config import load_config
from rag.retrieval.embeddings import make_embedder
from rag.retrieval.retriever import Retriever
from rag.retrieval.store import IndexStore
from rag.workflow.grading import heuristic_grade


def main() -> int:
    cfg = load_config()
    path = cfg.path("data/dev_questions.jsonl")
    if not path.exists():
        print(f"Create {path} first (see this file's docstring).", file=sys.stderr)
        return 1
    dev = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    store = IndexStore(cfg.index_dir)
    ret = Retriever(store, make_embedder(cfg), cfg.retrieval)
    rows = []
    for q in dev:
        hits = ret.search(q["question"], ret.default_params(), boost_text=q["question"])
        hg = heuristic_grade(q["question"], hits, store, cfg.grading)
        rows.append((hg.score, q["answerable"], q["id"], hg.coverage, hg.dense, q["question"][:60]))
    rows.sort()
    for score, ans, qid, cov, dense, text in rows:
        print(f"{score:.3f}  cov={cov:.2f} dense={dense:.2f}  {'ANSWERABLE  ' if ans else 'unanswerable'}  {qid}  {text}")
    ans_scores = sorted(r[0] for r in rows if r[1])
    un_scores = sorted(r[0] for r in rows if not r[1])
    if ans_scores and un_scores:
        print(f"\nlowest answerable score : {ans_scores[0]:.3f}")
        print(f"highest unanswerable    : {un_scores[-1]:.3f}")
        print("Suggestion: insufficient_below just under the lowest answerable score (or the LLM-judge band edge), "
              "sufficient_above just above the highest unanswerable score. Scores inside the band cost one LLM call.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
