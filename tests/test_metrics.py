from rag.evaluation.metrics import chunk_matches_gold, gold_hit, percentile
from rag.evaluation.questions import validate_schema
from rag.retrieval.store import IndexStore


def test_gold_matching_exact_and_partial():
    p = {"doc": "numpy", "section": "x", "quote": "D | day | relative"}
    assert chunk_matches_gold("numpy", "| D | day | relative |", p)
    assert not chunk_matches_gold("pandas", "| D | day | relative |", p)
    long = {"doc": "numpy", "section": "x", "quote": "alpha beta gamma delta epsilon zeta eta theta"}
    assert chunk_matches_gold("numpy", "alpha beta gamma delta epsilon zeta eta other", long)   # 7/8 tokens
    assert not chunk_matches_gold("numpy", "alpha unrelated text", long)


def test_gold_hit_against_index(cfg):
    store = IndexStore(cfg.index_dir)
    cid = next(c.chunk_id for c in store.chunks if "unit codes" in c.text)
    hit, n = gold_hit([cid], [{"doc": "numpy", "section": "", "quote": "D | day | relative"}], store)
    assert hit and n == 1


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3 and percentile([10], 95) == 10


def test_schema_validation_catches_problems():
    qs = [{"id": "Q1", "question": "q", "category": "single_passage", "gold_answer": "", "gold_passages": []}]
    problems = validate_schema(qs, {"python"})
    assert any("expected 20" in p for p in problems) and any("gold_answer" in p for p in problems)
