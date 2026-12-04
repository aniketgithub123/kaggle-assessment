# Offline RAG Q&A Assistant over Python Documentation

Answers developer questions **only from locally stored documentation**, cites the exact section, refuses when the
documentation is silent, and verifies its answer against the cited passages. Everything runs offline:
llama.cpp (Qwen2.5-3B-Instruct Q4_K_M) + bge-small-en-v1.5 + a local SQLite/numpy/BM25 index, orchestrated with
**LangGraph** and served with **FastAPI**.

> **Read this first — what is and is not in this project**
>
> | Included and tested (automated tests, synthetic corpus, fake LLM) | NOT included / NOT yet verified — you must do these |
> |---|---|
> | ingestion, chunking, hybrid retrieval, LangGraph workflow, FastAPI, evaluation runner, tooling | the documentation corpus (`docs/raw/…`, your existing download), the embedding model weights, the GGUF model |
> | 34 passing tests incl. every graph termination path and every API status code | gold answers / gold passages in `questions.jsonl` (needs a human + the real corpus) |
> | | real-corpus HTML parsing quality, calibrated grading thresholds, real latency, real evaluation numbers |
>
> **No result in this repository has been measured on the real corpus, model or target hardware.** All numbers in the
> report must come from you running `evaluate.py`.

---

## 0. Project layout

```
rag-project/
├── config.yaml              # ALL settings: paths, doc versions/URLs, chunking, top-k, thresholds, limits, timeouts, models
├── ingest.py                # standalone ingestion script (run once)
├── serve.py                 # starts the API
├── evaluate.py              # regenerates results.jsonl through the FastAPI app (+ summary.json, manual_review.csv)
├── validate_questions.py    # schema / counts / gold-quote checks for questions.jsonl
├── questions.jsonl          # the 20 questions (gold fields still to be filled — see step 7)
├── download_models.py       # one-time online download of bge-small into ./models
├── ask.py                   # debug: one question, or --retrieval-only [--full]
├── dev_calibrate.py         # calibrate sufficiency thresholds on a SEPARATE dev set
├── inspect_chunks.py        # inspect chunks (stats, per file, table/function examples for the report)
├── render_graph.py          # writes docs/graph.mmd (Mermaid of the compiled graph)
├── make_zip.py              # builds the submission zip
├── docs/raw/<lib>/…         # YOU put the downloaded documentation here (python, pandas, numpy, fastapi, pydantic)
├── docs/graph.mmd           # Mermaid rendering of the compiled graph
├── models/                  # bge-small-en-v1.5 goes here (LLM GGUF stays in C:\llama\models)
├── data/index/              # generated: chunks.sqlite, vectors.npy, bm25.pkl, manifest.json
├── evaluation/              # summary.json, manual_review.csv, question_drafting_notes.jsonl
├── report/report_template.md
├── rag/                     # package: config, ingestion/, retrieval/, llm/, workflow/, api/, evaluation/
└── tests/
```

## 1. Prerequisites (Windows 11, PowerShell)

* Python 3.10+ (developed/tested on 3.12). Check: `python --version`
* llama.cpp CPU binaries at `C:\llama` and `C:\llama\models\qwen2.5-3b-instruct-q4_k_m.gguf` (already done on your laptop).
* Internet is needed **only** for steps 2–3 (and to download docs). After step 3 you can unplug the network.

## 2. Create the environment and install dependencies (online, once)

Unzip the project, e.g. to `C:\rag-project`, then:

```powershell
cd C:\rag-project
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Expected: pip finishes without errors (torch is the big download). If a pinned version is unavailable for your
platform, see "Troubleshooting".

## 3. Download the embedding model (online, once)

```powershell
python download_models.py
```

Expected: ends with `Done. You can now disconnect from the network.` and `models\bge-small-en-v1.5\` contains
`config.json`, `modules.json`, `model.safetensors`, a `1_Pooling` folder, tokenizer files.

## 4. Put the documentation in place and pin versions

Copy your existing download so the layout is exactly:

```
docs\raw\python\…   docs\raw\pandas\…   docs\raw\numpy\…   docs\raw\fastapi\…   docs\raw\pydantic\…
```

Open `config.yaml` → `documents:` and replace every `version: "UNSET"` with the **exact version you downloaded**
(Python is pre-set to `3.13`) and check the `url:` of each. The assessment requires one pinned version + URL per
source; ingestion stores the version on every chunk and warns while a version is `UNSET`.
**Copy the same versions/URLs into the table below** (the assessment asks for them in the README):

| Doc | Pinned version | Source URL |
|---|---|---|
| Python | 3.13 | https://docs.python.org/3.13/ |
| pandas | *fill* | *fill* |
| NumPy | *fill* | *fill* |
| FastAPI | *fill* | *fill* |
| Pydantic | *fill* | *fill* |

## 5. Run the tests (offline, ~10 s)

```powershell
python -m pytest -q
```

Expected: `34 passed`. These use a synthetic mini-corpus, a hashing embedder and a stub/fake LLM — they prove the
logic (chunking, retrieval, all graph paths, API codes), not answer quality.

## 6. Ingest (the ONE command that builds the index)

```powershell
python ingest.py
```

Expected output: per document `files -> chunks` lines and chunk-type counts (your earlier loader reported ~28,441
chunks; this chunker will differ — that is fine), then embedding progress, then
`Done in …s. Index written to …\data\index`. Embedding ~28k chunks on a laptop CPU takes **minutes to tens of
minutes**; keep other apps closed (8 GB RAM). If it fails: `INGESTION FAILED: <reason>`.

**Inspect what the chunker did to the REAL corpus** (important — the HTML loader was only tested on synthetic
Sphinx-style markup):

```powershell
python inspect_chunks.py --stats
python inspect_chunks.py --file reference/arrays.html --doc pandas      # the table of Q10
python inspect_chunks.py --examples                                      # one table + one function chunk for the report
```

Check that tables appear as `[table]` chunks with their header row, API entries as `[function]` chunks with
signature + parameters + "Changed in version" notes, and that no navigation text leaked in. If something is
wrong, fix `rag/ingestion/html_loader.py` **before** looking at evaluation results.

## 7. Finalise `questions.jsonl` (REQUIRED before evaluating)

Your original file was not valid JSONL (some records spanned several lines) and had no `gold_answer` /
`gold_passages`. It has been normalised: one object per line, the 20 ids/questions/categories unchanged,
gold fields **empty** (your drafting metadata is in `evaluation/question_drafting_notes.jsonl`). I cannot write gold
answers for you: they must be copied from the real documentation, and "a wrong gold answer costs you twice".

For each answerable question set:

```json
{"id":"Q12","question":"…","category":"table_lookup","gold_answer":"short, factual, checkable",
 "gold_passages":[{"doc":"python","section":"Audit events table","quote":"exact text copied from the docs"}]}
```

Helpers: `python ask.py --retrieval-only --full "<question>"` shows the top chunks with full text so you can copy an
exact quote; `python validate_questions.py --corpus` checks every quote really occurs in the indexed docs.

Questions that need your attention (from the review of the handover and the files):

| Q | Problem |
|---|---|
| Q06 | source evidence never confirmed — find the `range` entry and quote it |
| Q14 | Pydantic evidence (chunk 33) is about union validation, not the migration the question asks about; a multi-doc question must need **both** docs |
| Q15 | the listed numpy source (`numpy.generic.flags`) has nothing to do with DatetimeIndex slicing; needs a real pandas + NumPy pair |
| Q16 | `isoformat(timespec='auto')` is not a Python 3.13 change. Find a real one: `Select-String -Path docs\raw\python\library\*.html -Pattern "Changed in version 3.13" \| Select -First 30` |
| Q17–Q20 | the assessment wants *plausible developer questions about the same libraries that the docs do not cover and that the model knows* (to test refusal vs. memory). A password / a laptop's token speed / "which employee approves PRs" / a rupee price are trivially unanswerable and say little. Candidate replacements (verify each is truly absent with `ask.py --retrieval-only` and `Select-String`): "How do I run Alembic migrations in a FastAPI project?", "How do I use Celery workers with FastAPI to retry failed jobs with exponential backoff?", "How do I read a MATLAB .mat file into a NumPy array?", "How do I run a Python script as a Windows service?" |
| style | Q01–Q05, Q09, Q12–Q13 are phrased as documentation-structure trivia ("which documentation evidence describes…", "according to the table…"). The brief wants questions a developer would ask while coding |

Keep the category counts fixed (9 / 4 / 2 / 1 / 4). When `python validate_questions.py --corpus` prints
`questions.jsonl is valid`, **freeze it and commit it on its own before committing the rest** (the assessment reads
the git history):

```powershell
git init
git add questions.jsonl docs/raw
git commit -m "Freeze questions.jsonl and corpus before building the graph"
git add -A
git commit -m "RAG workflow, API, evaluation"
```

Do not tune the system against these 20 questions afterwards.

## 8. Start the local LLM server (separate PowerShell window, keep it running)

Close Chrome and other heavy apps first (8 GB RAM).

```powershell
cd C:\llama
.\llama-server.exe -m .\models\qwen2.5-3b-instruct-q4_k_m.gguf -c 2048 -t 4 -b 256 -np 1 -ngl 0 -ctk q8_0 -ctv q8_0 --port 8080
```

Check from another window: `Invoke-RestMethod http://127.0.0.1:8080/v1/models` returns a model list.
`config.yaml → llm` already points to `http://127.0.0.1:8080/v1`, model alias `local-model`. The prompts are budgeted for
a 2048-token context (`generation.evidence_chars_total`).

## 9. Calibrate the sufficiency grader (recommended; uses a SEPARATE dev set)

The thresholds in `config.yaml → grading` are **uncalibrated defaults**. Create `data\dev_questions.jsonl`
(~8 answerable + ~8 unanswerable questions, none from `questions.jsonl`):

```json
{"id": "D01", "question": "…a question the docs answer…", "answerable": true}
{"id": "D02", "question": "…a plausible question the docs don't cover…", "answerable": false}
```

```powershell
python dev_calibrate.py
```

It prints each question's sufficiency score and suggests thresholds. Set `grading.sufficient_above` and
`grading.insufficient_below` accordingly (scores between them cost one extra LLM call).

## 10. Serve (the ONE command that serves)

```powershell
python serve.py
```

Starts on `http://127.0.0.1:8000` (change in `config.yaml → api`). `GET /documents` should answer within seconds.
Interactive docs: `http://127.0.0.1:8000/docs`.

Example request (second PowerShell window):

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/query -ContentType "application/json" `
  -Body '{"question":"What arguments does resource.prlimit take?"}' | ConvertTo-Json -Depth 5
Invoke-RestMethod http://127.0.0.1:8000/documents
```

Response shape (same fields as a `results.jsonl` row, minus `id`, plus `request_id`; **values below only illustrate the
format — replace with a real response from your run**):

```json
{"request_id": "…", "answer": "… [python_00123]", "refused": false,
 "citations": [{"doc": "python", "location": "library/resource.html#resource.prlimit", "chunk_id": "python_00123"}],
 "retrieved": ["python_00123", "…"], "retained": ["python_00123"], "verified": true,
 "retries": 0, "termination": "answered", "latency_s": 0.0}
```

| Situation | Status |
|---|---|
| answered **or refused** | 200 (`refused: true` for refusals) |
| empty / missing question, malformed JSON | 400 |
| question longer than `api.max_question_chars` | 413 |
| content-type not `application/json` | 415 |
| wrong field types / unknown fields | 422 |
| index, embedding model or LLM server unavailable | 503 (clean JSON) |
| no result within `api.request_timeout_s` | 504 (the graph also has a soft deadline and normally returns a `timeout` refusal first) |

Debug a single question without the API: `python ask.py "…"` (full result) or
`python ask.py --retrieval-only "…"` (hits + sufficiency score, no LLM). Per-request node timings are appended to
`data/logs/trace.jsonl`.

## 11. Evaluate (the ONE command that evaluates)

With the LLM server running:

```powershell
python evaluate.py
```

It refuses to run while `questions.jsonl` is not final (override with `--allow-unfrozen` for a dry run — metrics then
are incomplete). It sends the 20 questions to the real FastAPI app (in-process, same code path; use
`--base-url http://127.0.0.1:8000` to hit a running server), prints one line per question and writes:

* `results.jsonl` — assessment schema (`id, answer, refused, citations, retrieved, retained, verified, retries, termination, latency_s`)
* `evaluation/summary.json` — hit@k (retrieved / retained) per answerable category, refusals (of 4 unanswerable; wrongly refused of 16), median and p95 latency, termination and verification counts
* `evaluation/manual_review.csv` — template for the **manual** pass

Then, by hand: fill `manual_review.csv` (is each claim in each non-refused answer supported by a cited passage? is it
correct vs. the gold answer?), pick **three wrong answers** and trace each through the graph
(`data/logs/trace.jsonl` + `results.jsonl` + `python ask.py`), and complete `report/report_template.md` (max 5 pages,
export to PDF). Do not report anything you did not measure.

If the median latency exceeds 20 s, the levers (all in `config.yaml`) are: `verification.use_llm: false`,
`grading.use_llm_judge_in_band: false`, fewer `generation.max_chunks_in_prompt`, lower `generation.max_tokens`;
report what you cut. (Generation and verification share one prompt prefix so llama.cpp can reuse its KV cache; whether
that helps on your build must be measured.)

## 12. Offline validation checklist

Do this on the final machine configuration before submitting:

1. Disable Wi-Fi / unplug the cable.
2. Start `llama-server`, then `python serve.py`; `Invoke-RestMethod http://127.0.0.1:8000/documents` answers < 30 s.
3. `python evaluate.py` completes; no download attempts or errors in either console.
4. Confirm `data\index`, `models\bge-small-en-v1.5` and the GGUF exist locally. The embedder is loaded with
   `local_files_only=True` and `HF_HUB_OFFLINE=1`; `llm.base_url` points to localhost.
5. Record the measured median/p95 latency and hardware in the report and README.

## 13. Package the submission

```powershell
python make_zip.py               # ..\rag-submission.zip (includes .git and docs/raw, excludes .venv, caches, GGUF, models, index)
python make_zip.py --include-index   # also ships data\index so reviewers can skip ingestion
```

Include the final `results.jsonl`, `docs/graph.mmd`, the report PDF and `questions.jsonl`. Do not publish the brief,
your submission or the question set (assessment rule).

## 14. Design summary

* **Ingestion** (`rag/ingestion`): HTML (Sphinx / pydata / mkdocs), Markdown, RST, TXT. Navigation/scripts/footers
  removed. Headings carry anchors; API entries (`dl` with signature) are one block incl. parameters and version notes;
  tables rendered as Markdown; code stays with its explanation. HTML is the main format because the Python, pandas and
  NumPy docs are Sphinx HTML and tables/anchors survive there.
* **Chunking**: never crosses headings; entries and tables kept whole up to a size limit, otherwise split on paragraph /
  row boundaries repeating signature / header; version notes glued to what they modify. Metadata: document, version,
  source file, section path, anchor, `location` (`file#anchor`), chunk type, `has_version_note`.
* **Retrieval**: bge-small dense + own BM25 (identifier-aware tokenizer) fused with weighted RRF; document names in the
  question get a small boost; recovery modes: keyword-heavy and per-document balanced. Store: SQLite + numpy (an approved option).
* **Graph** (`docs/graph.mmd`): `retrieve → grade → {generate | recover→retrieve | refuse_no_context | timeout}`,
  `generate → {verify | recover | refuse_no_context | timeout}`, `verify → {finish | regenerate→generate | refuse_unverified | timeout}`.
  Retry counters bounded by `limits.*`, deadline checked in every router, LangGraph recursion limit as backstop.
  Sufficiency = coverage/similarity score, LLM judge only in the uncertain band. Verification = lexical support check
  of every number/identifier/quoted term + LLM verdict. A generator abstention (`INSUFFICIENT_EVIDENCE`) is treated as
  insufficient context and goes through recovery → refusal.
* **Interfaces**: `rag/llm/base.py` and `rag/retrieval/embeddings.py`; defaults are local (config only to swap).

## 15. Troubleshooting

| Symptom | Fix |
|---|---|
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope Process Bypass` |
| `pip` cannot find a pinned version | relax that pin in `requirements.txt` (the embedding stack was not executed during authoring) |
| `Cannot load local embedding model …` / HTTP 503 on start | run `python download_models.py` once online; check `models\bge-small-en-v1.5\modules.json` exists |
| `Index file missing …` | run `python ingest.py` |
| `llm_unavailable` (503) | `llama-server` not running / wrong port; test `Invoke-RestMethod http://127.0.0.1:8080/v1/models` |
| `llm_error` mentioning context size | prompt exceeded 2048 tokens (code-heavy chunks): lower `generation.evidence_chars_total` or `max_chunks_in_prompt` |
| out-of-memory / system freezes | close Chrome; keep `-c 2048 -np 1`; the index needs only ~100–200 MB |
| everything gets refused | thresholds too strict: run `dev_calibrate.py`; inspect with `ask.py --retrieval-only` |
| nothing gets refused | thresholds too lax, same remedy |
| ingestion slow | expected on CPU; it is a one-time step |

## 16. Known unverified items (be upfront about these in the report)

* Not run on the real corpus, the real embedding model, the real GGUF model or the 4-core/16 GB target: no latency, accuracy or
  retrieval figure exists yet.
* `torch` / `transformers` / `sentence-transformers` / `huggingface_hub` pins were resolved by pip but never executed here.
* HTML loader validated on synthetic Sphinx markup only; real pandas/NumPy/Pydantic pages may need selector tweaks.
* Grading thresholds are uncalibrated defaults; the 3B verifier is weak (the lexical check is the dependable part).
* Gold answers/passages are empty (step 7). The git history requirement (questions committed before the graph) can only
  be satisfied by you following the commit order in step 7.

## 17. AI assistants used (declare accurately; edit if wrong)

* **Claude (Anthropic)** — generated the initial code scaffolding (ingestion, chunking, retrieval, LangGraph workflow,
  FastAPI service, evaluation tooling), the automated tests, and this README. I reviewed and must be able to explain every
  line. «Add any other assistants and what they were used for, e.g. question drafting with the local Qwen model via `generate_questions.py`.»
