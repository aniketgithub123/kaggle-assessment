"""Ingestion: load -> chunk -> embed -> persist. Run via `python ingest.py`."""
from __future__ import annotations

import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from rag.config import Config, DocumentSpec
from rag.ingestion.chunking import Chunker
from rag.ingestion.html_loader import html_to_blocks
from rag.ingestion.text_loaders import markdown_to_blocks, rst_to_blocks, text_to_blocks
from rag.retrieval.bm25 import BM25Index
from rag.retrieval.embeddings import Embedder, make_embedder
from rag.retrieval.store import write_index
from rag.types import Block, Chunk


def load_blocks(path: Path) -> tuple[list[Block], str]:
    """Parse one file. Returns (blocks, fallback_title)."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    ext = path.suffix.lower()
    if ext in (".html", ".htm"):
        blocks = html_to_blocks(raw)
    elif ext == ".md":
        blocks = markdown_to_blocks(raw)
    elif ext == ".rst":
        blocks = rst_to_blocks(raw)
    else:
        blocks = text_to_blocks(raw)
    title = next((b.text for b in blocks if b.kind == "heading"), path.stem)
    return blocks, title


def iter_files(root: Path, extensions: list[str], skip: list[str]) -> list[Path]:
    skip_res = [re.compile(p) for p in skip]
    files = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in extensions:
            rel = p.relative_to(root).as_posix()
            if not any(r.search(rel) for r in skip_res):
                files.append(p)
    return files


def build_chunks(cfg: Config, spec: DocumentSpec, log=print) -> tuple[list[Chunk], int]:
    root = cfg.docs_dir / spec.path
    if not root.is_dir():
        raise FileNotFoundError(f"Documentation folder not found: {root}")
    files = iter_files(root, cfg.ingestion.extensions, cfg.ingestion.skip_path_patterns)
    chunker = Chunker(cfg.chunking)
    chunks: list[Chunk] = []
    seen_texts: set[str] = set()
    for n, path in enumerate(files, 1):
        rel = path.relative_to(root).as_posix()
        blocks, title = load_blocks(path)
        for raw in chunker.chunk_blocks(blocks, document=spec.name, version=spec.version,
                                        source_file=rel, fallback_title=title):
            key = raw["text"]
            if key in seen_texts:       # exact duplicates (e.g. repeated release-note lines)
                continue
            seen_texts.add(key)
            idx = len(chunks) + 1
            anchor = raw["anchor"]
            chunks.append(Chunk(
                chunk_id=f"{spec.name}_{idx:05d}", chunk_index=idx,
                location=f"{rel}#{anchor}" if anchor else rel, **raw,
            ))
        if n % 500 == 0:
            log(f"  [{spec.name}] {n}/{len(files)} files, {len(chunks)} chunks")
    return chunks, len(files)


def run_ingestion(cfg: Config, embedder: Embedder | None = None, log=print) -> dict:
    started = time.time()
    all_chunks: list[Chunk] = []
    documents: list[dict] = []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for spec in cfg.documents:
        if spec.version.upper() in {"UNSET", ""}:
            log(f"WARNING: no pinned version for '{spec.name}' in config.yaml - set it and re-run.")
        log(f"Loading {spec.name} ...")
        chunks, n_files = build_chunks(cfg, spec, log)
        log(f"  {spec.name}: {n_files} files -> {len(chunks)} chunks")
        by_type: dict[str, int] = {}
        for c in chunks:
            by_type[c.chunk_type] = by_type.get(c.chunk_type, 0) + 1
        log(f"  chunk types: {by_type}")
        documents.append({"name": spec.name, "version": spec.version, "url": spec.url,
                          "file_count": n_files, "chunk_count": len(chunks), "ingested_at": now})
        all_chunks.extend(chunks)
    if not all_chunks:
        raise RuntimeError("No chunks produced - check docs_dir and the document paths in config.yaml.")

    embedder = embedder or make_embedder(cfg)
    log(f"Embedding {len(all_chunks)} chunks (CPU; this takes a while) ...")
    texts = [c.embed_text() for c in all_chunks]
    bs = max(cfg.embedding.batch_size * 8, 64)
    import numpy as np
    vecs = []
    t0 = time.time()
    for i in range(0, len(texts), bs):
        vecs.append(embedder.embed_documents(texts[i: i + bs]))
        done = min(i + bs, len(texts))
        if (i // bs) % 10 == 0:
            rate = done / max(time.time() - t0, 1e-9)
            log(f"  embedded {done}/{len(texts)}  ({rate:.1f} chunks/s)")
    vectors = np.concatenate(vecs)
    log("Building BM25 index ...")
    bm25 = BM25Index.build(texts)
    manifest = {
        "created_at": now, "n_chunks": len(all_chunks), "embedding_provider": cfg.embedding.provider,
        "embedding_model_path": cfg.embedding.model_path, "dim": int(vectors.shape[1]),
        "chunking": cfg.chunking.model_dump(),
    }
    write_index(cfg.index_dir, all_chunks, vectors, bm25, documents, manifest)
    log(f"Done in {time.time() - started:.0f}s. Index written to {cfg.index_dir}")
    return manifest
