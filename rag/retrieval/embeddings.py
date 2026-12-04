"""Embedding interface. The committed default is a LOCAL sentence-transformers model."""
from __future__ import annotations

import hashlib
import os
import re
from abc import ABC, abstractmethod

import numpy as np

from rag.config import Config


class EmbeddingError(RuntimeError):
    """Raised when the embedding model cannot be loaded (-> HTTP 503)."""


class Embedder(ABC):
    dim: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_path: str, query_prefix: str, batch_size: int, max_seq_length: int, device: str) -> None:
        # never touch the network
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(model_path, device=device, local_files_only=True)
        except Exception as exc:  # missing dir, missing weights, missing package ...
            raise EmbeddingError(
                f"Cannot load local embedding model from '{model_path}': {exc}. "
                "Run `python download_models.py` once while online."
            ) from exc
        self.model.max_seq_length = max_seq_length
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        getter = (getattr(self.model, "get_embedding_dimension", None)
                  or getattr(self.model, "get_sentence_embedding_dimension", None))
        self.dim = int(getter()) if getter else int(self.model.encode(["probe"]).shape[1])

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True)
        return vecs.astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vec = self.model.encode([self.query_prefix + text], normalize_embeddings=True, convert_to_numpy=True)
        return vec[0].astype(np.float32)


class HashEmbedder(Embedder):
    """Deterministic bag-of-words hashing embedder. TESTS ONLY - not a semantic model."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9_]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


def make_embedder(cfg: Config) -> Embedder:
    e = cfg.embedding
    if e.provider == "hash":
        return HashEmbedder()
    return SentenceTransformerEmbedder(str(cfg.path(e.model_path)), e.query_prefix, e.batch_size,
                                       e.max_seq_length, e.device)
