"""The LangGraph workflow: retrieve -> grade -> (recover | generate) -> verify -> (regenerate | finish).

Termination is guaranteed structurally:
* every loop passes through a node that increments a bounded counter
  (`retrieval_attempts` <= 1 + max_recovery_retrievals, `regenerations` <= max_regenerations),
* every router first checks the wall-clock deadline,
* every terminal node leads to END, and LangGraph's recursion limit is a final backstop.
"""
from __future__ import annotations

import time
from typing import Any, Callable

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from rag.config import Config
from rag.llm.base import LLM, LLMTimeout
from rag.retrieval.retriever import Retriever
from rag.retrieval.text import identifier_terms, query_terms
from rag.types import Hit, SearchParams
from rag.workflow import prompts
from rag.workflow.grading import heuristic_grade, parse_judge
from rag.workflow.state import RAGState
from rag.workflow.verification import CITATION_RE, lexical_check, parse_verdict

NodeFn = Callable[[RAGState, RunnableConfig], dict]


def recursion_limit(cfg: Config) -> int:
    r, g = cfg.limits.max_recovery_retrievals, cfg.limits.max_regenerations
    return 12 + 6 * (r + g + 1)


class Workflow:
    def __init__(self, cfg: Config, retriever: Retriever, llm: LLM) -> None:
        self.cfg, self.retriever, self.llm, self.store = cfg, retriever, llm, retriever.store
        self._vocab_cache: dict[str, set[str]] = {}
        self.max_recovery = min(cfg.limits.max_recovery_retrievals, len(cfg.retrieval.recovery))

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _remaining(state: RAGState) -> float:
        return state["deadline"] - time.monotonic()

    def _llm_timeout(self, state: RAGState) -> float | None:
        rem = self._remaining(state)
        return None if rem <= 1.0 else min(self.cfg.llm.timeout_s, rem)

    def _can_recover(self, state: RAGState) -> bool:
        return state["retrieval_attempts"] - 1 < self.max_recovery

    def _evidence_chunks(self, state: RAGState):
        ids = state["retained"][: self.cfg.generation.max_chunks_in_prompt]
        return [self.store.get(i) for i in ids]

    def _evidence(self, state: RAGState):
        chunks = self._evidence_chunks(state)
        terms = query_terms(state["question"])
        return chunks, prompts.render_evidence(chunks, terms, self.cfg.generation.evidence_chars_total)

    def _timed(self, name: str, fn: NodeFn) -> NodeFn:
        def wrapper(state: RAGState, config: RunnableConfig) -> dict:
            t0 = time.perf_counter()
            try:
                return fn(state, config)
            finally:
                timings = (config or {}).get("configurable", {}).get("timings")
                if timings is not None:
                    timings.append({"node": name, "seconds": round(time.perf_counter() - t0, 4)})
        return wrapper

    # ------------------------------------------------------------------ nodes
    def retrieve(self, state: RAGState, config: RunnableConfig) -> dict:
        n = state["retrieval_attempts"]
        rcfg = self.cfg.retrieval
        if n == 0:
            params = self.retriever.default_params()
        else:
            step = rcfg.recovery[n - 1]
            params = SearchParams(top_k=step.top_k, dense_weight=step.dense_weight, bm25_weight=step.bm25_weight,
                                  per_doc_k=step.per_doc_k if step.mode == "per_doc" else 0)
        hits = self.retriever.search(state["query"], params, boost_text=state["question"])
        retrieved = list(state["retrieved"])
        for h in hits:
            if h.chunk_id not in retrieved:
                retrieved.append(h.chunk_id)
        return {"candidates": [h.to_dict() for h in hits], "retrieved": retrieved, "retrieval_attempts": n + 1}

    def grade(self, state: RAGState, config: RunnableConfig) -> dict:
        g = self.cfg.grading
        hits = [Hit(**d) for d in state["candidates"]]
        hg = heuristic_grade(state["question"], hits, self.store, g, self._vocab_cache)
        method, sufficient = "heuristic", None
        relevant_ids: list[str] = []
        if hg.score >= g.sufficient_above:
            sufficient = True
        elif hg.score < g.insufficient_below:
            sufficient = False
        elif g.use_llm_judge_in_band and hits:
            top = hits[: self.cfg.generation.max_chunks_in_prompt]
            chunks = [self.store.get(h.chunk_id) for h in top]
            evidence = prompts.render_evidence(chunks, query_terms(state["question"]),
                                               self.cfg.generation.evidence_chars_total)
            timeout = self._llm_timeout(state)
            if timeout is None:
                return {"timed_out": True, "sufficiency": {"sufficient": False, "score": hg.score,
                        "method": "timeout", "reason": "no time left for the LLM judge"}, "retained": []}
            try:
                reply = self.llm.complete(prompts.SYSTEM, prompts.judge_prompt(evidence, state["question"]),
                                          max_tokens=40, temperature=0.0, timeout=timeout)
            except LLMTimeout:
                return {"timed_out": True, "sufficiency": {"sufficient": False, "score": hg.score,
                        "method": "timeout", "reason": "LLM judge timed out"}, "retained": []}
            verdict, rel = parse_judge(reply, len(top))
            method = "llm_judge"
            sufficient = verdict if verdict is not None else hg.score >= (g.sufficient_above + g.insufficient_below) / 2
            relevant_ids = [top[i - 1].chunk_id for i in rel]
        else:
            sufficient = hg.score >= (g.sufficient_above + g.insufficient_below) / 2

        retained: list[str] = []
        if sufficient:
            if relevant_ids:
                retained = relevant_ids[: g.max_retained]
            else:
                retained = [h.chunk_id for h in hits[: g.top_n]
                            if hg.per_chunk.get(h.chunk_id, 0.0) >= g.chunk_min_coverage][: g.max_retained]
                if not retained:
                    retained = [h.chunk_id for h in hits[:2]]
        looked_for = hg.missing_terms[:8] if hg.missing_terms else query_terms(state["question"])[:8]
        reason = (f"score={hg.score:.2f} (coverage={hg.coverage:.2f}, dense={hg.dense:.2f})"
                  + (f"; terms with no support: {', '.join(hg.missing_terms[:6])}" if hg.missing_terms else ""))
        return {"sufficiency": {"sufficient": bool(sufficient), "score": round(hg.score, 4), "method": method,
                                "reason": reason},
                "retained": retained, "looked_for": looked_for}

    def recover(self, state: RAGState, config: RunnableConfig) -> dict:
        step = self.cfg.retrieval.recovery[state["retrieval_attempts"] - 1]
        q = state["question"]
        if step.mode == "keyword":
            terms = identifier_terms(q) + query_terms(q)
            query = " ".join(dict.fromkeys(terms)) or q
        else:
            query = q
        return {"query": query, "retries": state["retries"] + 1, "retained": []}

    def generate(self, state: RAGState, config: RunnableConfig) -> dict:
        chunks, evidence = self._evidence(state)
        timeout = self._llm_timeout(state)
        if timeout is None:
            return {"timed_out": True}
        prompt = prompts.generation_prompt(evidence, state["question"], state.get("feedback", ""))
        try:
            text = self.llm.complete(prompts.SYSTEM, prompt, max_tokens=self.cfg.generation.max_tokens,
                                     temperature=self.cfg.generation.temperature, timeout=timeout)
        except LLMTimeout:
            return {"timed_out": True}
        if not text.strip() or text.strip().upper().startswith(prompts.ABSTAIN):
            return {"draft": "", "sufficiency": {**state["sufficiency"], "sufficient": False,
                                                 "method": "generator_abstain",
                                                 "reason": "the generator found no answer in the retained evidence"},
                    "retained": []}
        return {"draft": text.strip()}

    def verify(self, state: RAGState, config: RunnableConfig) -> dict:
        v = self.cfg.verification
        chunks, evidence = self._evidence(state)
        draft = state["draft"]
        lex = lexical_check(draft, state["question"], [c.text for c in chunks], v.max_unsupported_tokens)
        llm_result: dict[str, Any] = {"verdict": "SKIPPED", "issues": ""}
        if lex.ok and v.use_llm:
            timeout = self._llm_timeout(state)
            if timeout is None:
                return {"timed_out": True}
            try:
                reply = self.llm.complete(prompts.SYSTEM, prompts.verification_prompt(evidence, state["question"], draft),
                                          max_tokens=v.llm_max_tokens, temperature=0.0, timeout=timeout)
            except LLMTimeout:
                return {"timed_out": True}
            verdict, issues = parse_verdict(reply)
            llm_result = {"verdict": verdict, "issues": issues}
        passed = lex.ok and llm_result["verdict"] != "UNSUPPORTED"
        citations = [{"doc": chunks[n - 1].document, "location": chunks[n - 1].location,
                      "chunk_id": chunks[n - 1].chunk_id} for n in lex.cited_indices]
        issues_text = lex.reason if not lex.ok else (llm_result["issues"] or "the verifier found unsupported claims")
        return {"verification": {"passed": passed, "lexical": {"ok": lex.ok, "reason": lex.reason,
                                                                "missing_tokens": lex.missing_tokens},
                                 "llm": llm_result},
                "verified": passed, "citations": citations, "feedback": "" if passed else issues_text}

    def prepare_regeneration(self, state: RAGState, config: RunnableConfig) -> dict:
        return {"regenerations": state["regenerations"] + 1, "retries": state["retries"] + 1}

    # ---- terminal nodes ----------------------------------------------------
    def finish(self, state: RAGState, config: RunnableConfig) -> dict:
        chunk_by_idx = {i + 1: cid for i, cid in enumerate(state["retained"][: self.cfg.generation.max_chunks_in_prompt])}
        text = CITATION_RE.sub(lambda m: f"[{chunk_by_idx.get(int(m.group(1)), m.group(1))}]", state["draft"])
        return {"answer": text, "refused": False, "termination": "answered"}

    def refuse_no_context(self, state: RAGState, config: RunnableConfig) -> dict:
        terms = ", ".join(state.get("looked_for") or query_terms(state["question"])[:6]) or "the question terms"
        tried = state["retrieval_attempts"]
        text = (f"The indexed documentation does not cover this question. I searched for: {terms} "
                f"({tried} retrieval attempt{'s' if tried != 1 else ''}) and found no passage that answers it.")
        return {"answer": text, "refused": True, "retained": [], "citations": [], "termination": "refused_no_context"}

    def refuse_unverified(self, state: RAGState, config: RunnableConfig) -> dict:
        reason = state.get("feedback") or "verification failed"
        if self.cfg.limits.on_verification_failure == "disclose" and state.get("draft"):
            text = (f"{state['draft']}\n\n[WARNING: this answer could not be verified against its cited sources: {reason}]")
            return {"answer": text, "refused": False, "termination": "answered_unverified"}
        text = ("I found related documentation but could not produce an answer that is verified against it "
                f"({reason}). Refusing rather than returning an unsupported answer.")
        return {"answer": text, "refused": True, "citations": [], "termination": "refused_unverified"}

    def timeout(self, state: RAGState, config: RunnableConfig) -> dict:
        return {"answer": "The request ran out of time before a verified answer could be produced.",
                "refused": True, "citations": [], "termination": "timeout"}

    # ------------------------------------------------------------------ routers
    def route_after_grade(self, state: RAGState) -> str:
        if state.get("timed_out") or time.monotonic() > state["deadline"]:
            return "timeout"
        if state["sufficiency"]["sufficient"]:
            return "generate"
        return "recover" if self._can_recover(state) else "refuse_no_context"

    def route_after_generate(self, state: RAGState) -> str:
        if state.get("timed_out") or time.monotonic() > state["deadline"]:
            return "timeout"
        if not state["sufficiency"]["sufficient"]:      # generator abstained
            return "recover" if self._can_recover(state) else "refuse_no_context"
        return "verify"

    def route_after_verify(self, state: RAGState) -> str:
        if state.get("timed_out") or time.monotonic() > state["deadline"]:
            return "timeout"
        if state["verification"]["passed"]:
            return "finish"
        if state["regenerations"] < self.cfg.limits.max_regenerations:
            return "regenerate"
        return "refuse_unverified"

    # ------------------------------------------------------------------ build
    def build(self) -> CompiledStateGraph:
        g = StateGraph(RAGState)
        for name in ("retrieve", "grade", "recover", "generate", "verify", "finish",
                     "refuse_no_context", "refuse_unverified", "timeout"):
            g.add_node(name, self._timed(name, getattr(self, name)))
        g.add_node("regenerate", self._timed("regenerate", self.prepare_regeneration))
        g.add_edge(START, "retrieve")
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges("grade", self.route_after_grade,
                                {"generate": "generate", "recover": "recover",
                                 "refuse_no_context": "refuse_no_context", "timeout": "timeout"})
        g.add_edge("recover", "retrieve")
        g.add_conditional_edges("generate", self.route_after_generate,
                                {"verify": "verify", "recover": "recover",
                                 "refuse_no_context": "refuse_no_context", "timeout": "timeout"})
        g.add_conditional_edges("verify", self.route_after_verify,
                                {"finish": "finish", "regenerate": "regenerate",
                                 "refuse_unverified": "refuse_unverified", "timeout": "timeout"})
        g.add_edge("regenerate", "generate")
        for terminal in ("finish", "refuse_no_context", "refuse_unverified", "timeout"):
            g.add_edge(terminal, END)
        return g.compile()


def initial_state(question: str, deadline: float) -> RAGState:
    return RAGState(
        question=question, deadline=deadline, query=question, candidates=[],
        retrieved=[], retrieval_attempts=0, sufficiency={}, retained=[], looked_for=[], answer="", draft="",
        citations=[], regenerations=0, feedback="", verification={}, verified=None, retries=0, refused=False,
        termination="", timed_out=False,
    )
