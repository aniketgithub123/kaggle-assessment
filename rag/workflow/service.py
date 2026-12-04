"""RagService: owns the compiled graph and turns a question into a results.jsonl-shaped dict."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from langgraph.errors import GraphRecursionError

from rag.config import Config
from rag.llm.base import LLM, make_llm
from rag.retrieval.embeddings import Embedder, make_embedder
from rag.retrieval.retriever import Retriever
from rag.retrieval.store import IndexStore
from rag.workflow.graph import Workflow, initial_state, recursion_limit


class RagService:
    def __init__(self, cfg: Config, *, store: IndexStore | None = None, embedder: Embedder | None = None,
                 llm: LLM | None = None) -> None:
        self.cfg = cfg
        self.store = store or IndexStore(cfg.index_dir)
        self.embedder = embedder or make_embedder(cfg)
        self.llm = llm or make_llm(cfg)
        self.workflow = Workflow(cfg, Retriever(self.store, self.embedder, cfg.retrieval), self.llm)
        self.graph = self.workflow.build()          # compiled ONCE
        self._trace_path = cfg.path(cfg.paths.trace_file) if cfg.paths.trace_file else None

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()

    def ask(self, question: str, *, budget_s: float | None = None, request_id: str = "") -> dict[str, Any]:
        """Run the graph. Always returns a defined outcome (LLM-unavailable errors propagate to the API)."""
        t0 = time.perf_counter()
        budget = budget_s if budget_s is not None else self.cfg.api.request_timeout_s - self.cfg.api.deadline_margin_s
        timings: list[dict] = []
        state = initial_state(question, time.monotonic() + budget)
        try:
            final = self.graph.invoke(state, config={"recursion_limit": recursion_limit(self.cfg),
                                                      "configurable": {"timings": timings}})
        except GraphRecursionError:        # defensive backstop; should be unreachable by construction
            final = {**state, "answer": "The request was stopped by the safety limit on workflow steps.",
                     "refused": True, "termination": "retry_limit", "citations": []}
        latency = time.perf_counter() - t0
        result = {
            "answer": final["answer"], "refused": bool(final["refused"]), "citations": final.get("citations", []),
            "retrieved": final.get("retrieved", []), "retained": final.get("retained", []),
            "verified": final.get("verified"), "retries": final.get("retries", 0),
            "termination": final["termination"], "latency_s": round(latency, 3),
        }
        self._write_trace(request_id, question, result, final, timings)
        return result

    def _write_trace(self, request_id: str, question: str, result: dict, final: dict, timings: list[dict]) -> None:
        if not self._trace_path:
            return
        try:
            self._trace_path.parent.mkdir(parents=True, exist_ok=True)
            rec = {"request_id": request_id, "question": question, "termination": result["termination"],
                   "latency_s": result["latency_s"], "sufficiency": final.get("sufficiency"),
                   "verification": final.get("verification"), "nodes": timings}
            with open(self._trace_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        except OSError:
            pass   # tracing must never break a request
