"""Synthetic mini-corpus (5 'libraries') + test configuration (hash embedder, stub LLM)."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from rag.config import PROJECT_ROOT, Config
from rag.ingestion.pipeline import run_ingestion
from rag.llm.stub import StubLLM
from rag.retrieval.embeddings import HashEmbedder
from rag.workflow.service import RagService

SPHINX = """<html><body><nav>NAVIGATION SHOULD BE DROPPED</nav><div class="body" role="main">
<section id="{id}"><h1>{title}<a class="headerlink" href="#{id}">¶</a></h1>{body}</section></div><footer>FOOTER</footer></body></html>"""

RESOURCE_BODY = """
<p>This module provides basic mechanisms for measuring and controlling system resources.</p>
<dl class="py function"><dt class="sig sig-object py" id="resource.setrlimit"><span class="sig-prename">resource.</span><span class="sig-name">setrlimit</span>(<em>resource</em>, <em>limits</em>)</dt>
<dd><p>Sets new limits of consumption of <em>resource</em>. Raises an auditing event <code>resource.setrlimit</code> with arguments <code>resource</code>, <code>limits</code>.</p>
<div class="versionchanged"><p><span class="versionmodified changed">Changed in version 3.13: Accepts keyword arguments.</span></p></div></dd></dl>
<dl class="py function"><dt class="sig sig-object py" id="resource.prlimit"><span class="sig-prename">resource.</span><span class="sig-name">prlimit</span>(<em>pid</em>, <em>resource</em>[, <em>limits</em>])</dt>
<dd><p>Combines setrlimit() and getrlimit() in one function. Auditing event <code>resource.prlimit</code> with arguments <code>pid</code>, <code>resource</code>, <code>limits</code>.</p></dd></dl>
"""
DATETIME_BODY = """
<p>The datetime64 unit codes are listed in the following table.</p>
<table class="docutils"><thead><tr><th>Code</th><th>Meaning</th><th>Time span</th></tr></thead><tbody>
<tr><td>Y</td><td>year</td><td>relative</td></tr><tr><td>M</td><td>month</td><td>relative</td></tr>
<tr><td>W</td><td>week</td><td>relative</td></tr><tr><td>D</td><td>day</td><td>relative</td></tr></tbody></table>
<h2 id="ex">Example<a class="headerlink" href="#ex">¶</a></h2><p>Create a date array:</p><div class="highlight-python"><div class="highlight"><pre>np.array(['2007-07-13'], dtype='datetime64[D]')</pre></div></div>
"""
PANDAS_BODY = """
<dl class="py method"><dt class="sig sig-object py" id="pandas.DataFrame.eval"><span class="sig-prename">DataFrame.</span><span class="sig-name">eval</span>(<em>expr</em>, <em>inplace=False</em>)</dt>
<dd><p>Evaluate a string describing operations on DataFrame columns. Multiline expressions assign new columns.</p>
<dl class="field-list simple"><dt class="field-odd">Parameters<span class="colon">:</span></dt><dd class="field-odd"><dl class="simple"><dt><strong>expr</strong> (<em>str</em>)</dt><dd><p>The expression to evaluate.</p></dd></dl></dd></dl></dd></dl>
"""
FASTAPI_MD = """# Bigger Applications { #bigger-applications }

Use `APIRouter` to split path operations over several files. An `APIRouter` is a "mini FastAPI" class.

## Include a router { #include-a-router }

Call `app.include_router(router)` to add all path operations of the router to the main application.
"""
PYDANTIC_MD = """# JSON { #json }

## JSON Parsing { #json-parsing }

`model_validate_json` validates a JSON string. Pass `strict=True` to enable strict mode while parsing JSON.

| Method | Input |
|---|---|
| model_validate | python object |
| model_validate_json | JSON string |
"""


def write_corpus(root: Path) -> None:
    files = {
        "python/library/resource.html": SPHINX.format(id="resource", title="resource — Resource usage information", body=RESOURCE_BODY),
        "python/genindex.html": "<html><body><div role='main'>index junk</div></body></html>",
        "numpy/reference/arrays.datetime.html": SPHINX.format(id="datetime", title="Datetimes and Timedeltas", body=DATETIME_BODY),
        "pandas/reference/api/pandas.DataFrame.eval.html": SPHINX.format(id="eval", title="pandas.DataFrame.eval", body=PANDAS_BODY),
        "fastapi/tutorial/bigger-applications.md": FASTAPI_MD,
        "pydantic/concepts/json.md": PYDANTIC_MD,
    }
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def make_cfg(tmp_path: Path, **overrides) -> Config:
    raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["paths"].update(docs_dir=str(tmp_path / "docs"), index_dir=str(tmp_path / "index"),
                        questions=str(tmp_path / "questions.jsonl"), results=str(tmp_path / "results.jsonl"),
                        evaluation_dir=str(tmp_path / "evaluation"), trace_file=str(tmp_path / "trace.jsonl"))
    for d in raw["documents"]:
        d["version"] = d["version"] if d["version"] != "UNSET" else "1.0"
    raw["embedding"]["provider"] = "hash"
    raw["llm"]["provider"] = "stub"
    # hash embeddings are not semantic: loosen the dense normalisation, rely on lexical coverage
    raw["grading"].update(dense_low=0.0, dense_high=0.6, sufficient_above=0.6, insufficient_below=0.35,
                          use_llm_judge_in_band=False)
    for section, vals in overrides.items():
        raw[section].update(vals)
    return Config.model_validate(raw)


@pytest.fixture(scope="session")
def base_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("rag")
    write_corpus(d / "docs")
    return d


@pytest.fixture(scope="session")
def cfg(base_dir) -> Config:
    c = make_cfg(base_dir)
    run_ingestion(c, embedder=HashEmbedder(), log=lambda *_: None)
    return c


@pytest.fixture()
def service(cfg):
    return RagService(cfg, embedder=HashEmbedder(), llm=StubLLM())
