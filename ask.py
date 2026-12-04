"""Debug helper: run one question and print the retrieval, grading and verification details.

  python ask.py "What does ndarray.itemsize measure?"
  python ask.py --retrieval-only "numpy datetime64 units"
"""
from __future__ import annotations

import argparse
import json

from rag.config import load_config
from rag.retrieval.text import query_terms
from rag.workflow.grading import heuristic_grade
from rag.workflow.service import RagService


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--full", action="store_true", help="with --retrieval-only: print the full chunk text (useful to copy gold quotes)")
    ap.add_argument("--retrieval-only", action="store_true", help="no LLM calls: show hits + sufficiency score")
    args = ap.parse_args()
    cfg = load_config()
    svc = RagService(cfg)
    if args.retrieval_only:
        hits = svc.workflow.retriever.search(args.question, svc.workflow.retriever.default_params(), boost_text=args.question)
        hg = heuristic_grade(args.question, hits, svc.store, cfg.grading)
        print(f"terms={query_terms(args.question)}\nscore={hg.score:.3f} coverage={hg.coverage:.3f} dense={hg.dense:.3f} "
              f"missing={hg.missing_terms}")
        for h in hits:
            c = svc.store.get(h.chunk_id)
            print(f"{h.chunk_id}  fused={h.score:.4f} dense={h.dense_sim:.3f} bm25={h.bm25:.1f} [{c.chunk_type}] {c.location}")
            print("    " + (c.text if args.full else c.text[:160].replace("\n", " ")))
        return
    print(json.dumps(svc.ask(args.question), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
