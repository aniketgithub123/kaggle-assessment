"""Deterministic stand-in LLM used ONLY by the automated tests (llm.provider: stub)."""
from __future__ import annotations

import re

from rag.llm.base import LLM


class StubLLM(LLM):
    """Extractive stub: answers with the first sentence of evidence [1] that shares words with the question."""

    def __init__(self, script: dict[str, str] | None = None) -> None:
        self.script = script or {}
        self.calls: list[str] = []

    def complete(self, system: str, user: str, *, max_tokens: int, temperature: float = 0.0,
                 timeout: float | None = None) -> str:
        self.calls.append(user)
        for key, reply in self.script.items():
            if key in user:
                return reply
        if "VERDICT" in user and "DRAFT ANSWER" in user:
            return "VERDICT: SUPPORTED\nISSUES: none"
        if "Reply with JSON" in user:
            return '{"sufficient": true, "relevant": [1]}'
        m = re.search(r"\[1\] \([^)]*\)\n(.+?)(?:\n\n|\Z)", user, re.S)
        if not m:
            return "INSUFFICIENT_EVIDENCE"
        first = re.split(r"(?<=[.!?])\s", m.group(1).strip())[0]
        return f"{first[:300]} [1]"
