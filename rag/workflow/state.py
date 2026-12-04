"""Typed graph state. Every field has exactly one reason to exist (see report, section 2)."""
from __future__ import annotations

from typing import Any, Optional, TypedDict


class RAGState(TypedDict, total=False):
    # --- input -------------------------------------------------------------
    question: str                 # original user question (never modified)
    deadline: float               # monotonic time after which the graph must wrap up
    # --- retrieval ---------------------------------------------------------
    query: str                    # query text of the current attempt (rewritten on recovery)
    candidates: list[dict[str, Any]]   # ranked hits of the CURRENT attempt {chunk_id, score, dense_sim, bm25}
    retrieved: list[str]          # every chunk_id retrieved so far, rank order, unique (reported)
    retrieval_attempts: int       # retrievals executed (1 = initial)
    # --- sufficiency grading -----------------------------------------------
    sufficiency: dict[str, Any]   # {sufficient, score, method, reason}
    retained: list[str]           # chunk_ids that survived grading (evidence for generation)
    looked_for: list[str]         # key terms searched for (used in the refusal text)
    # --- generation / verification -------------------------------------------
    answer: str                   # final text (answer or refusal)
    draft: str                    # current generated draft (before verification)
    citations: list[dict[str, str]]   # [{doc, location, chunk_id}]
    regenerations: int            # verification-triggered regenerations taken
    feedback: str                 # verification issues fed to the next generation
    verification: dict[str, Any]  # {passed, lexical, llm}
    verified: Optional[bool]      # None until verification ran
    # --- control / outcome ---------------------------------------------------
    retries: int                  # corrective loops taken (recovery retrievals + regenerations)
    refused: bool
    termination: str              # answered | refused_no_context | refused_unverified | answered_unverified | timeout
    timed_out: bool               # an LLM call hit the deadline
