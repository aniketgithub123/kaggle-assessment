"""Persistent local index.

* ChromaDB (PersistentClient, folder `<index_dir>/chroma`) holds the dense vectors, chunk text and metadata.
* The BM25 keyword index is pickled next to it (`bm25.pkl`) - Chroma has no keyword index.
* `documents.json` / `manifest.json` hold per-document info and build settings.

Offline safety: we ALWAYS pass our own embeddings and `embedding_function=None`, so Chroma never tries to
download its default ONNX model; anonymous telemetry is disabled.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings

from rag.retrieval.bm25 import BM25Index
from rag.types import Chunk

COLLECTION = "doc_chunks"
META_COLS = ["document", "version", "source_file", "section", "anchor", "location",
             "chunk_index", "chunk_type", "has_version_note"]


class IndexNotFoundError(RuntimeError):
    """The persisted index is missing or incomplete (run ingest.py)."""


def chroma_client(index_dir: Path) -> "chromadb.api.ClientAPI":
    return chromadb.PersistentClient(path=str(index_dir / "chroma"), settings=Settings(anonymized_telemetry=False))


def write_index(index_dir: Path, chunks: list[Chunk], vectors: np.ndarray, bm25: BM25Index,
                documents: list[dict], manifest: dict) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    client = chroma_client(index_dir)
    try:
        client.delete_collection(COLLECTION)
    except Exception:       # collection did not exist yet
        pass
    col = client.create_collection(COLLECTION, embedding_function=None, metadata={"hnsw:space": "cosine"})
    batch = min(client.get_max_batch_size(), 4000)
    for start in range(0, len(chunks), batch):
        part = chunks[start: start + batch]
        col.add(
            ids=[c.chunk_id for c in part],
            embeddings=vectors[start: start + batch].astype(np.float32),
            documents=[c.text for c in part],
            metadatas=[{"ord": start + i, **{k: getattr(c, k) for k in META_COLS}} for i, c in enumerate(part)],
        )
    with open(index_dir / "bm25.pkl", "wb") as fh:
        pickle.dump(bm25, fh, protocol=pickle.HIGHEST_PROTOCOL)
    (index_dir / "documents.json").write_text(json.dumps(documents, indent=2), encoding="utf-8")
    (index_dir / "manifest.json").write_text(
        json.dumps({**manifest, "vector_store": "chromadb", "chroma_version": chromadb.__version__}, indent=2),
        encoding="utf-8")


class IndexStore:
    """Read-only view of the persisted index (chunk metadata in memory, vectors in Chroma)."""

    def __init__(self, index_dir: Path) -> None:
        needed = [index_dir / "chroma", index_dir / "bm25.pkl", index_dir / "documents.json",
                  index_dir / "manifest.json"]
        for p in needed:
            if not p.exists():
                raise IndexNotFoundError(f"Index file missing: {p}. Run `python ingest.py` first.")
        self.client = chroma_client(index_dir)
        try:
            self.collection = self.client.get_collection(COLLECTION, embedding_function=None)
        except Exception as exc:
            raise IndexNotFoundError(f"Chroma collection '{COLLECTION}' not found: {exc}. Run `python ingest.py`.") from exc

        rows: list[tuple[int, Chunk]] = []
        total = self.collection.count()
        for offset in range(0, total, 2000):
            got = self.collection.get(include=["documents", "metadatas"], limit=2000, offset=offset)
            for cid, text, meta in zip(got["ids"], got["documents"], got["metadatas"]):
                rows.append((int(meta["ord"]), Chunk(
                    chunk_id=cid, text=text, **{k: meta[k] for k in META_COLS})))
        rows.sort(key=lambda r: r[0])                 # restore ingestion order (= BM25 row order)
        self.chunks: list[Chunk] = [c for _, c in rows]
        for c in self.chunks:
            c.has_version_note = bool(c.has_version_note)
        self.by_id: dict[str, int] = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        self.documents: list[dict] = json.loads((index_dir / "documents.json").read_text(encoding="utf-8"))
        with open(index_dir / "bm25.pkl", "rb") as fh:
            self.bm25: BM25Index = pickle.load(fh)
        self.manifest: dict = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
        if len(self.chunks) != total or len(self.chunks) != self.bm25.n_docs:
            raise IndexNotFoundError("Index is inconsistent (Chroma/BM25 chunk counts differ). Re-run ingest.py.")
        self.doc_names = np.array([c.document for c in self.chunks])

    def get(self, chunk_id: str) -> Chunk:
        return self.chunks[self.by_id[chunk_id]]

    def dense_search(self, q_vec: np.ndarray, n: int, docs: list[str] | None = None) -> dict[int, float]:
        """Top-n by cosine similarity -> {chunk row index: similarity}, best first."""
        n = min(n, len(self.chunks))
        where = {"document": {"$in": docs}} if docs else None
        res = self.collection.query(query_embeddings=[q_vec.astype(np.float32)], n_results=n, where=where,
                                    include=["distances"])
        return {self.by_id[cid]: 1.0 - float(d) for cid, d in zip(res["ids"][0], res["distances"][0])}

    def similarities(self, q_vec: np.ndarray, indices: list[int]) -> dict[int, float]:
        """Exact cosine similarity of the query to specific chunks (vectors are L2-normalised)."""
        if not indices:
            return {}
        ids = [self.chunks[i].chunk_id for i in indices]
        got = self.collection.get(ids=ids, include=["embeddings"])
        return {self.by_id[cid]: float(np.dot(np.asarray(vec, dtype=np.float32), q_vec))
                for cid, vec in zip(got["ids"], got["embeddings"])}
