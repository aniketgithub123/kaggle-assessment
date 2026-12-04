"""Metrics for the evaluation report. Nothing here invents numbers: every value is computed
from results.jsonl + questions.jsonl + the index."""
from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from typing import Any

from rag.retrieval.store import IndexStore
from rag.retrieval.text import normalize

MATCH_THRESHOLD = 0.75   # fraction of gold-quote tokens that must occur in the chunk (when no exact substring)


def chunk_matches_gold(chunk_doc: str, chunk_text: str, passage: dict, threshold: float = MATCH_THRESHOLD) -> bool:
    """A chunk matches a gold passage if it is from the same document AND contains the normalised quote
    verbatim, or (because chunk boundaries differ from quote spans) at least `threshold` of the quote's tokens."""
    if chunk_doc != passage["doc"]:
        return False
    quote = normalize(passage.get("quote", ""))
    if not quote:
        return False
    text = normalize(chunk_text)
    if quote in text:
        return True
    q_tokens = quote.split()
    t_tokens = set(text.split())
    return sum(1 for t in q_tokens if t in t_tokens) / len(q_tokens) >= threshold


def gold_hit(ids: list[str], passages: list[dict], store: IndexStore) -> tuple[bool, int]:
    """(at least one gold passage found, number of distinct gold passages found)"""
    found = 0
    for p in passages:
        if any(cid in store.by_id and chunk_matches_gold(store.get(cid).document, store.get(cid).text, p)
               for cid in ids):
            found += 1
    return found > 0, found


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * pct / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(questions: list[dict], results: dict[str, dict], store: IndexStore, k: int) -> dict[str, Any]:
    per_cat: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "hit_retrieved": 0, "hit_retained": 0,
                                                              "all_gold_retrieved": 0, "wrongly_refused": 0})
    answerable = [q for q in questions if q["category"] != "unanswerable"]
    unanswerable = [q for q in questions if q["category"] == "unanswerable"]
    for q in answerable:
        r = results.get(q["id"])
        c = per_cat[q["category"]]
        c["n"] += 1
        if r is None:
            continue
        hit_r, n_r = gold_hit(r["retrieved"][:k], q["gold_passages"], store)
        hit_t, _ = gold_hit(r["retained"], q["gold_passages"], store)
        c["hit_retrieved"] += hit_r
        c["hit_retained"] += hit_t
        c["all_gold_retrieved"] += n_r == len(q["gold_passages"])
        c["wrongly_refused"] += bool(r["refused"])
    lat = [r["latency_s"] for r in results.values()]
    return {
        "k": k,
        "per_category": dict(per_cat),
        "unanswerable_refused": sum(bool(results[q["id"]]["refused"]) for q in unanswerable if q["id"] in results),
        "unanswerable_total": len(unanswerable),
        "answerable_wrongly_refused": sum(bool(results[q["id"]]["refused"]) for q in answerable if q["id"] in results),
        "answerable_total": len(answerable),
        "latency_median_s": round(statistics.median(lat), 2) if lat else None,
        "latency_p95_s": round(percentile(lat, 95), 2) if lat else None,
        "termination_counts": dict(Counter(r["termination"] for r in results.values())),
        "verified_counts": dict(Counter(str(r["verified"]) for r in results.values())),
        "mean_retries": round(statistics.mean(r["retries"] for r in results.values()), 2) if results else None,
    }
