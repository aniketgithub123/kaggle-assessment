"""Regenerates results.jsonl by sending the 20 questions to the actual FastAPI app.

  python evaluate.py                      # in-process app (same code path as the server, real HTTP semantics)
  python evaluate.py --base-url http://127.0.0.1:8000   # against a running server

Requires the local LLM server (llama-server) to be running. Writes:
  results.jsonl                     (assessment schema)
  evaluation/summary.json           (computed metrics)
  evaluation/manual_review.csv      (template for the MANUAL groundedness / correctness pass)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import httpx

from rag.config import load_config
from rag.evaluation.metrics import summarize
from rag.evaluation.questions import load_questions, validate_schema
from rag.retrieval.store import IndexStore

RESULT_FIELDS = ["answer", "refused", "citations", "retrieved", "retained", "verified", "retries",
                 "termination", "latency_s"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--allow-unfrozen", action="store_true",
                    help="run even if questions.jsonl fails validation (metrics will be incomplete)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    store = IndexStore(cfg.index_dir)
    questions = load_questions(cfg.path(cfg.paths.questions))
    problems = validate_schema(questions, {d.name for d in cfg.documents})
    if problems:
        print("questions.jsonl is not final:\n  - " + "\n  - ".join(problems), file=sys.stderr)
        if not args.allow_unfrozen:
            print("Fix the questions (see README, step 7) or pass --allow-unfrozen.", file=sys.stderr)
            return 2

    if args.base_url:
        client = httpx.Client(base_url=args.base_url, timeout=cfg.api.request_timeout_s + 10)
        closer = client.close
    else:
        from fastapi.testclient import TestClient
        from rag.api.app import create_app
        tc = TestClient(create_app(cfg))
        tc.__enter__()                      # runs lifespan (loads index/models)
        client, closer = tc, lambda: tc.__exit__(None, None, None)

    results: dict[str, dict] = {}
    out_path = cfg.path(cfg.paths.results)
    with open(out_path, "w", encoding="utf-8") as fh:
        for q in questions:
            resp = client.post("/query", json={"question": q["question"]})
            if resp.status_code != 200:
                print(f"{q['id']}: HTTP {resp.status_code} {resp.text}", file=sys.stderr)
                closer()
                return 3
            body = resp.json()
            row = {"id": q["id"], **{k: body[k] for k in RESULT_FIELDS}}
            results[q["id"]] = row
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"{q['id']:>4} [{q['category']:<17}] {row['termination']:<20} refused={row['refused']!s:<5} "
                  f"verified={row['verified']!s:<5} {row['latency_s']:>6.1f}s")
    closer()

    summary = summarize([q for q in questions if "gold_passages" in q], results, store, cfg.retrieval.top_k)
    ev_dir = cfg.path(cfg.paths.evaluation_dir)
    ev_dir.mkdir(parents=True, exist_ok=True)
    (ev_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(ev_dir / "manual_review.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "category", "question", "gold_answer", "system_answer", "cited_chunk_ids",
                    "answer_correct (Y/N/partial)", "every_claim_supported_by_cited_passage (Y/N)", "notes"])
        for q in questions:
            r = results[q["id"]]
            w.writerow([q["id"], q["category"], q["question"], q.get("gold_answer", ""), r["answer"],
                        " ".join(c["chunk_id"] for c in r["citations"]), "", "", ""])
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {out_path}, {ev_dir/'summary.json'}, {ev_dir/'manual_review.csv'}")
    print("Groundedness and correctness must be judged MANUALLY: fill manual_review.csv.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
