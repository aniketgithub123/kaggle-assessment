"""Small, dependency-free BM25 with a picklable inverted index."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from rag.retrieval.text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.doc_len = np.zeros(0, dtype=np.float32)
        self.avg_len = 0.0
        self.n_docs = 0
        self._idf_cache: dict[str, float] = {}

    @classmethod
    def build(cls, texts: list[str]) -> "BM25Index":
        idx = cls()
        raw: dict[str, tuple[list[int], list[int]]] = {}
        lens = []
        for i, text in enumerate(texts):
            toks = tokenize(text)
            lens.append(len(toks))
            for term, tf in Counter(toks).items():
                ids, tfs = raw.setdefault(term, ([], []))
                ids.append(i)
                tfs.append(tf)
        idx.postings = {t: (np.asarray(a, dtype=np.int32), np.asarray(b, dtype=np.float32)) for t, (a, b) in raw.items()}
        idx.doc_len = np.asarray(lens, dtype=np.float32)
        idx.n_docs = len(texts)
        idx.avg_len = float(idx.doc_len.mean()) if texts else 0.0
        return idx

    def df(self, term: str) -> int:
        p = self.postings.get(term)
        return 0 if p is None else len(p[0])

    def idf(self, term: str) -> float:
        if term not in self._idf_cache:
            df = self.df(term)
            self._idf_cache[term] = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
        return self._idf_cache[term]

    def scores(self, query: str, mask: np.ndarray | None = None) -> np.ndarray:
        out = np.zeros(self.n_docs, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avg_len, 1e-9))
        for term in set(tokenize(query)):
            p = self.postings.get(term)
            if p is None:
                continue
            ids, tfs = p
            out[ids] += self.idf(term) * (tfs * (self.k1 + 1)) / (tfs + norm[ids])
        if mask is not None:
            out = np.where(mask, out, 0.0)
        return out
