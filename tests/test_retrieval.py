from rag.ingestion.text_loaders import markdown_to_blocks, rst_to_blocks
from rag.retrieval.store import IndexStore
from rag.retrieval.retriever import Retriever
from rag.retrieval.embeddings import HashEmbedder


def test_index_contents(cfg):
    store = IndexStore(cfg.index_dir)
    assert {d["name"] for d in store.documents} == {"python", "pandas", "numpy", "fastapi", "pydantic"}
    assert all(c.chunk_id.startswith(c.document + "_") for c in store.chunks)
    assert not any("genindex" in c.source_file for c in store.chunks)       # skipped page
    assert len({c.chunk_id for c in store.chunks}) == len(store.chunks)     # unique stable ids
    assert all(c.version for c in store.chunks)


def test_hybrid_finds_exact_identifier_and_table(cfg):
    store = IndexStore(cfg.index_dir)
    r = Retriever(store, HashEmbedder(), cfg.retrieval)
    hits = r.search("arguments of resource.prlimit audit event", r.default_params())
    assert any(store.get(h.chunk_id).anchor == "resource.prlimit" for h in hits[:3])
    hits = r.search("datetime64 unit code for day", r.default_params())
    assert store.get(hits[0].chunk_id).chunk_type == "table"


def test_doc_mention_filter_and_per_doc(cfg):
    store = IndexStore(cfg.index_dir)
    r = Retriever(store, HashEmbedder(), cfg.retrieval)
    from rag.types import SearchParams
    hits = r.search("json parsing", SearchParams(top_k=5, doc_filter=["pydantic"]))
    assert hits and all(store.get(h.chunk_id).document == "pydantic" for h in hits)
    hits = r.search("function", SearchParams(top_k=10, per_doc_k=1))
    assert len({store.get(h.chunk_id).document for h in hits[:3]}) >= 2


def test_markdown_and_rst_loaders():
    md = markdown_to_blocks("# Title { #t }\n\ntext\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n```py\nx=1\n```\n")
    assert [b.kind for b in md] == ["heading", "text", "table", "code"] and md[0].anchor == "t"
    rst = rst_to_blocks("Title\n=====\n\nIntro.\n\n.. function:: foo(a)\n\n   Does foo.\n\n   .. versionchanged:: 3.13\n      New arg.\n")
    kinds = [b.kind for b in rst]
    assert "heading" in kinds and "entry" in kinds
