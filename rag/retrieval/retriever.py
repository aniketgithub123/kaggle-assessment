"""Hybrid retriever: dense cosine + BM25 fused with weighted Reciprocal Rank Fusion."""
from __future__ import annotations

import re

import numpy as np

from rag.config import RetrievalCfg
from rag.retrieval.embeddings import Embedder
from rag.retrieval.store import IndexStore
from rag.types import Hit, SearchParams


class Retriever:
    def __init__(self, store: IndexStore, embedder: Embedder, cfg: RetrievalCfg) -> None:
        self.store, self.embedder, self.cfg = store, embedder, cfg
        self._doc_names = sorted({d["name"] for d in store.documents})

    def default_params(self) -> SearchParams:
        c = self.cfg
        return SearchParams(top_k=c.top_k, dense_weight=c.dense_weight, bm25_weight=c.bm25_weight)

    def mentioned_docs(self, text: str) -> list[str]:
        low = text.lower()
        return [d for d in self._doc_names if re.search(rf"\b{re.escape(d.lower())}\b", low)]

    def search(self, query: str, params: SearchParams, *, boost_text: str | None = None) -> list[Hit]:
        """Return hits in rank order. `boost_text` (the original question) decides doc-mention boosts."""
        st, c = self.store, self.cfg
        mask = None
        if params.doc_filter:
            mask = np.isin(st.doc_names, params.doc_filter)

        q_vec = self.embedder.embed_query(query)
        bm = st.bm25.scores(query, mask)
        dense = st.dense_search(q_vec, c.dense_candidates, params.doc_filter or None)

        def top(arr: np.ndarray, n: int) -> np.ndarray:
            n = min(n, len(arr))
            idx = np.argpartition(-arr, n - 1)[:n]
            return idx[np.argsort(-arr[idx])]

        fused: dict[int, float] = {}
        for rank, i in enumerate(dense):                       # dict preserves best-first order
            fused[i] = fused.get(i, 0.0) + params.dense_weight / (c.rrf_k + rank + 1)
        for rank, i in enumerate(top(bm, c.bm25_candidates)):
            if bm[i] > 0:
                fused[int(i)] = fused.get(int(i), 0.0) + params.bm25_weight / (c.rrf_k + rank + 1)

        boosted = set(self.mentioned_docs(boost_text if boost_text is not None else query))
        if boosted and c.doc_mention_boost > 0:
            for i in fused:
                if st.chunks[i].document in boosted:
                    fused[i] *= 1.0 + c.doc_mention_boost

        ranked = sorted(fused.items(), key=lambda kv: -kv[1])
        if params.per_doc_k > 0:  # balanced: best `per_doc_k` of every document first
            taken: dict[str, int] = {}
            balanced, rest = [], []
            for i, s in ranked:
                d = st.chunks[i].document
                if taken.get(d, 0) < params.per_doc_k:
                    balanced.append((i, s))
                    taken[d] = taken.get(d, 0) + 1
                else:
                    rest.append((i, s))
            ranked = sorted(balanced, key=lambda kv: -kv[1]) + rest

        final = ranked[: params.top_k]
        sims = dict(dense)                                     # similarity of chunks found only by BM25:
        sims.update(st.similarities(q_vec, [i for i, _ in final if i not in dense]))
        return [Hit(st.chunks[i].chunk_id, float(s), float(sims.get(i, 0.0)), float(bm[i])) for i, s in final]
