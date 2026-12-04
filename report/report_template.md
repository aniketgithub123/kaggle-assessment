# RAG Q&A Assistant over Python Documentation — Report
<!-- Max 5 pages incl. figures. Replace every «FILL» with MEASURED values (evaluation/summary.json, manual_review.csv).
     Do not report a number you did not measure. Export to PDF (Word / pandoc) when done. -->

## 1. Architecture and reasoning
Pipeline: `ingest.py` (HTML/MD/RST/TXT → structure-aware chunks → local embeddings → SQLite + numpy + BM25 pickle) →
LangGraph workflow (retrieve → grade → recover/generate → verify → regenerate/finish) → FastAPI (`/query`, `/documents`).
Local models behind two interfaces (`rag/llm`, `rag/retrieval/embeddings.py`); swapping = editing `config.yaml`.
Graph rendering: `docs/graph.mmd` (include the figure here).

**Chosen:** Qwen2.5-3B-Instruct Q4_K_M via llama.cpp; bge-small-en-v1.5; SQLite+numpy store; hybrid dense+BM25 (RRF).
**Rejected (and why):** «FILL — e.g. Chroma: extra dependency, no benefit at 28k chunks; LLM-only grading: latency on 4 CPU cores;
cross-encoder reranker: «FILL measured/not measured»; 7B model: latency budget.»

## 2. State schema (TypedDict `RAGState`, `rag/workflow/state.py`)
| Field | Written by | Read by | Why it exists |
|---|---|---|---|
| question | initial state | retrieve, grade, recover, generate, verify, refuse_no_context | original question; never modified, so grading/verification judge against what the user asked |
| deadline | initial state | grade, generate, verify (LLM timeouts), all routers | wall-clock guarantee of termination |
| query | initial, recover | retrieve | rewritten query for corrective retrieval |
| candidates | retrieve | grade | ranked hits of the current attempt (ids + scores) |
| retrieved | retrieve | retrieve (merge), API | everything retrieved, rank order, for evaluation (hit@k) |
| retrieval_attempts | retrieve | retrieve, recover, routers, refuse_no_context | bounds the recovery loop |
| sufficiency | grade, generate (abstain) | routers, generate | the explicit sufficiency decision {sufficient, score, method, reason} |
| retained | grade; cleared by recover / generate-abstain / refuse | generate, verify, finish, API | evidence that survived grading |
| looked_for | grade | refuse_no_context | terms searched for → refusal text says what was looked for |
| draft | generate | verify, finish, refuse_unverified | generated answer before verification |
| citations | verify (cleared on refusal) | API | {doc, location, chunk_id} for every cited passage |
| regenerations | regenerate | route_after_verify | bounds the regeneration loop |
| feedback | verify | generate, refuse_unverified | verification issues fed to the retry / disclosed |
| verification | verify | route_after_verify | lexical + LLM verification details |
| verified | verify | API | bool, null if never reached |
| retries | recover, regenerate | API | corrective loops taken |
| timed_out | grade, generate, verify | routers | an LLM call ran out of time |
| answer, refused, termination | terminal nodes | API | the outcome |

**How each path ends** (all → END): `answered` (verification passed) · `refused_no_context` (insufficient after ≤ `max_recovery_retrievals`
recoveries, or generator abstained and recovery exhausted) · `refused_unverified` (verification failed after ≤ `max_regenerations`
regenerations; `answered_unverified` if `on_verification_failure: disclose`) · `timeout` (soft deadline / LLM timeout) ·
`retry_limit` (LangGraph recursion backstop; unreachable by construction) · HTTP 504 hard timeout / 503 model unavailable at the API layer.
Worst-case node visits are bounded by config: «FILL: compute from config».

## 3. Chunking and retrieval
Strategy (see `rag/ingestion/chunking.py`): «FILL — headings as metadata, API entries kept whole (signature + parameters + version notes),
tables kept whole / split by rows repeating header, version notes glued, code with its explanation.»
**Table example:** «FILL — paste output of `python inspect_chunks.py --examples` (table chunk).»
**Function-entry example:** «FILL — same command (function chunk).»
Corpus: «FILL files/chunks per document from `python inspect_chunks.py --stats`».
Retrieval: hybrid RRF, k=«FILL» . Gold matching: a retrieved chunk matches a gold passage if same document and it contains the
normalised quote, or ≥75 % of the quote's tokens (chunk boundaries differ from quoted spans).
What was measured: «FILL — dense-only vs BM25-only vs hybrid on the 20 questions IF you ran that ablation; otherwise say "not measured".»

## 4. Grading, recovery, refusal, verification — decisions and latency cost
* Sufficiency: idf-weighted query-term coverage + dense similarity; uncertain band → one LLM judgement. Thresholds calibrated on «FILL: dev set size», NOT on the evaluation questions.
* Recovery: (1) keyword/identifier query with BM25 weight up, (2) per-document balanced retrieval. No LLM cost.
* Refusal text states what was searched for.
* Verification: lexical (valid citations; every number/identifier/quoted term in the answer must occur in the cited passages or the question) + LLM verdict.
* Latency per node (from `data/logs/trace.jsonl`): «FILL».

## 5. Evaluation (k = «FILL»)
| Category | n | hit@k retrieved | retained |
|---|---|---|---|
«FILL from summary.json»
Refusals: unanswerable refused «FILL»/4; answerable wrongly refused «FILL»/16.
Groundedness (manual pass on every non-refused answer; LLM judge, if used, only alongside): «FILL».
Latency over the 20 questions: median «FILL» s, p95 «FILL» s (hardware: «FILL»; 20 s target «met / not met»).
**Three traced failures** — for each: retrieved → grader decision → generator output → the single change that would fix it.
1. «FILL» 2. «FILL» 3. «FILL»

## 6. Cost of the local setup; what I would change
«FILL — quality/latency cost of a 3B 4-bit model on 4 cores; with a GPU: 7B model, LLM grader on every request, cross-encoder reranker;
with two more weeks: larger/validated dev set, query routing, calibrated thresholds, …»

## Limitations (honest list)
«FILL — e.g. lexical verifier cannot catch semantic errors; 3B verifier is weak; thresholds tuned on a small dev set; HTML loader tested on «FILL»; …»
