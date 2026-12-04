"""Prompts. Generation and verification share the same system prompt and the same
evidence prefix, so llama.cpp can reuse its KV cache for the second call."""
from __future__ import annotations

from rag.types import Chunk

SYSTEM = (
    "You are a documentation assistant for Python, pandas, NumPy, FastAPI and Pydantic. "
    "Use ONLY the numbered EVIDENCE passages in the user message. Never use outside knowledge, "
    "even if you know the answer. Cite passages as [1], [2]. Be concise (at most 4 sentences). "
    "If the evidence does not contain the answer, reply exactly: INSUFFICIENT_EVIDENCE."
)

ABSTAIN = "INSUFFICIENT_EVIDENCE"


def focus_excerpt(text: str, terms: list[str], max_chars: int) -> str:
    """Shorten `text` to max_chars, centred on the densest cluster of query terms."""
    if len(text) <= max_chars:
        return text
    low = text.lower()
    positions = [m for t in terms for m in _find_all(low, t)]
    if not positions:
        return text[:max_chars].rstrip() + " …"
    best_start, best_hits = 0, -1
    for p in positions:
        start = max(0, min(p - max_chars // 3, len(text) - max_chars))
        hits = sum(1 for q in positions if start <= q < start + max_chars)
        if hits > best_hits:
            best_start, best_hits = start, hits
    # always keep the first line (signature / table header) for context
    head = text.split("\n", 1)[0][:200]
    body = text[best_start: best_start + max_chars]
    if best_start > 0 and head not in body:
        body = head + "\n…\n" + body[: max_chars - len(head) - 3]
    return body.rstrip() + (" …" if best_start + max_chars < len(text) else "")


def _find_all(low: str, term: str) -> list[int]:
    out, i = [], low.find(term)
    while i != -1 and len(out) < 20:
        out.append(i)
        i = low.find(term, i + 1)
    return out


def render_evidence(chunks: list[Chunk], terms: list[str], total_chars: int) -> str:
    per = max(300, total_chars // max(len(chunks), 1))
    blocks = []
    for i, c in enumerate(chunks, 1):
        blocks.append(f"[{i}] ({c.document} {c.version} | {c.location})\n{focus_excerpt(c.text, terms, per)}")
    return "EVIDENCE:\n" + "\n\n".join(blocks)


def generation_prompt(evidence: str, question: str, feedback: str = "") -> str:
    tail = ("TASK: Answer the question using only the evidence. Put a citation like [1] after every claim. "
            f"If the evidence does not answer the question, reply exactly {ABSTAIN}.")
    if feedback:
        tail += f"\nYour previous attempt was rejected: {feedback} Rewrite it using only facts and terms present in the cited evidence."
    return f"{evidence}\n\nQUESTION: {question}\n\n{tail}"


def verification_prompt(evidence: str, question: str, draft: str) -> str:
    return (f"{evidence}\n\nQUESTION: {question}\n\n"
            "TASK: Check the DRAFT ANSWER. Is every claim directly supported by the evidence passage(s) it cites?\n"
            f"DRAFT ANSWER: {draft}\n"
            "Reply in exactly this format:\nVERDICT: SUPPORTED or UNSUPPORTED\nISSUES: unsupported claims, or none")


def judge_prompt(evidence: str, question: str) -> str:
    return (f"{evidence}\n\nQUESTION: {question}\n\n"
            "TASK: Decide whether the evidence contains enough information to answer the question. "
            'Reply with JSON only: {"sufficient": true|false, "relevant": [numbers of the useful passages]}')
