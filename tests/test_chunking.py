from rag.config import load_config
from rag.ingestion.chunking import Chunker, split_entry, split_table
from rag.ingestion.html_loader import html_to_blocks
from tests.conftest import DATETIME_BODY, RESOURCE_BODY, SPHINX


def _chunks(body, title="t"):
    blocks = html_to_blocks(SPHINX.format(id="x", title=title, body=body))
    return Chunker(load_config().chunking).chunk_blocks(blocks, document="python", version="3.13",
                                                        source_file="library/x.html", fallback_title=title)


def test_navigation_and_footer_removed():
    text = " ".join(c["text"] for c in _chunks(RESOURCE_BODY))
    assert "NAVIGATION" not in text and "FOOTER" not in text and "¶" not in text


def test_function_entry_is_one_chunk_with_version_note():
    entries = [c for c in _chunks(RESOURCE_BODY) if c["chunk_type"] == "function"]
    setrlimit = next(c for c in entries if c["anchor"] == "resource.setrlimit")
    assert "setrlimit(resource, limits)" in setrlimit["text"]
    assert "Changed in version 3.13" in setrlimit["text"] and setrlimit["has_version_note"]
    assert len(entries) == 2        # prlimit is a separate chunk


def test_table_is_one_chunk_with_header_and_intro():
    tables = [c for c in _chunks(DATETIME_BODY) if c["chunk_type"] == "table"]
    assert len(tables) == 1
    t = tables[0]["text"]
    assert "| Code | Meaning | Time span |" in t and "| D | day | relative |" in t and "unit codes" in t


def test_code_stays_with_explanation_and_section_path():
    ch = _chunks(DATETIME_BODY, title="Datetimes")
    code = next(c for c in ch if "datetime64[D]" in c["text"])
    assert "Create a date array" in code["text"]
    assert code["section"].endswith("Example") and code["anchor"] == "ex"


def test_large_table_split_repeats_header():
    rows = "\n".join(f"| k{i} | value number {i} |" for i in range(200))
    table = "Table: big\n| Key | Value |\n|---|---|\n" + rows
    parts = split_table(table, 800)
    assert len(parts) > 1
    for p in parts:
        assert p.startswith("Table: big\n| Key | Value |\n|---|---|")
    assert sum(p.count("| k") for p in parts) == 200


def test_large_entry_split_repeats_signature():
    text = "foo(a, b)\n\n" + "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(10))
    parts = split_entry(text, 700)
    assert len(parts) > 1 and all(p.startswith("foo(a, b)") for p in parts)
