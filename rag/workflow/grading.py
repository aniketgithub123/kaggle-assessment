"""Sufficiency grading: an explicit, inspectable decision stored in state.

Stage 1 (free, no LLM): idf-weighted coverage of the question's terms by each
candidate chunk, blended with the dense similarity of the best candidates.
Stage 2 (only if the score falls in the uncertain band): one LLM judgement.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from rag.config import GradingCfg
from rag.retrieval.store import IndexStore
from rag.retrieval.text import atoms, query_terms, stem
from rag.types import Hit


@dataclass
class HeuristicGrade:
    score: float
    coverage: float
    dense: float
    per_chunk: dict[str, float]      # chunk_id -> coverage
    missing_terms: list[str]


def _chunk_vocab(store: IndexStore, chunk_id: str, cache: dict[str, set[str]]) -> set[str]:
    if chunk_id not in cache:
        c = store.get(chunk_id)
        words = set(atoms(f"{c.section} {c.anchor} {c.text}"))
        words |= {stem(w) for w in words}
        cache[chunk_id] = words
    return cache[chunk_id]


def heuristic_grade(question: str, hits: list[Hit], store: IndexStore, cfg: GradingCfg,
                    cache: dict[str, set[str]] | None = None) -> HeuristicGrade:
    cache = cache if cache is not None else {}
    terms = query_terms(question)
    top = hits[: cfg.top_n]
    if not terms or not top:
        return HeuristicGrade(0.0, 0.0, 0.0, {}, terms)
    idf = {t: store.bm25.idf(t) for t in terms}
    total = sum(idf.values()) or 1.0

    def covered(t: str, vocab: set[str]) -> bool:
        return t in vocab or stem(t) in vocab

    per_chunk: dict[str, float] = {}
    union: set[str] = set()
    best = 0.0
    for h in top:
        vocab = _chunk_vocab(store, h.chunk_id, cache)
        hit_terms = {t for t in terms if covered(t, vocab)}
        cov = sum(idf[t] for t in hit_terms) / total
        per_chunk[h.chunk_id] = cov
        best = max(best, cov)
        if len(per_chunk) <= 3:
            union |= hit_terms
    union_cov = 0.85 * sum(idf[t] for t in union) / total
    coverage = max(best, union_cov)
    top_sim = max(h.dense_sim for h in top)
    dense = min(1.0, max(0.0, (top_sim - cfg.dense_low) / max(cfg.dense_high - cfg.dense_low, 1e-9)))
    score = cfg.coverage_weight * coverage + cfg.dense_weight * dense
    missing = [t for t in terms if not any(covered(t, _chunk_vocab(store, h.chunk_id, cache)) for h in top)]
    return HeuristicGrade(score, coverage, dense, per_chunk, missing)


def parse_judge(reply: str, n_passages: int) -> tuple[bool | None, list[int]]:
    """Parse the LLM judge reply. Returns (sufficient or None if unparseable, relevant indices)."""
    m = re.search(r"\{.*?\}", reply, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            rel = [int(x) for x in data.get("relevant", []) if str(x).isdigit() and 1 <= int(x) <= n_passages]
            return bool(data.get("sufficient")), rel
        except (ValueError, TypeError):
            pass
    low = reply.lower()
    if "sufficient\": true" in low or "sufficient: true" in low:
        return True, []
    if "sufficient\": false" in low or "sufficient: false" in low:
        return False, []
    return None, []
