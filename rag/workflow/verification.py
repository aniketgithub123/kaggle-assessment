"""Deterministic (lexical) verification of an answer against its cited passages."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from rag.retrieval.text import normalize

CITATION_RE = re.compile(r"\[(\d+)\]")
_SALIENT = [
    re.compile(r"`([^`]+)`"),                                           # backticked code
    re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+(?:\(\))?"),   # dotted names
    re.compile(r"\b[A-Za-z]+_[A-Za-z0-9_]+\b"),                          # snake_case
    re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+\b"),                # CamelCase
    re.compile(r"\b\d+(?:\.\d+)*\b"),                                    # numbers / versions
    re.compile(r"\"([^\"]{2,60})\"|'([^']{2,60})'"),                     # quoted strings
]


def strip_citations(text: str) -> str:
    return CITATION_RE.sub("", text)


def salient_tokens(answer: str) -> list[str]:
    body = strip_citations(answer)
    found: dict[str, None] = {}
    for rx in _SALIENT:
        for m in rx.finditer(body):
            tok = next((g for g in m.groups() if g), None) if m.groups() else m.group(0)
            tok = (tok or m.group(0)).strip().rstrip("().,;:")
            if tok:
                found.setdefault(tok, None)
    return list(found)


@dataclass
class LexicalResult:
    ok: bool
    cited_indices: list[int] = field(default_factory=list)
    missing_tokens: list[str] = field(default_factory=list)
    reason: str = ""


def lexical_check(answer: str, question: str, evidence_texts: list[str], max_unsupported: int) -> LexicalResult:
    """evidence_texts[i] is passage number i+1. Checks citations exist and salient tokens are supported."""
    cited = sorted({int(n) for n in CITATION_RE.findall(answer)})
    valid = [n for n in cited if 1 <= n <= len(evidence_texts)]
    if not valid:
        return LexicalResult(False, [], [], "answer contains no valid citation")
    if len(valid) != len(cited):
        return LexicalResult(False, valid, [], "answer cites a passage number that does not exist")
    haystack = normalize(" ".join(evidence_texts[n - 1] for n in valid))
    allowed = normalize(question)
    missing = []
    for tok in salient_tokens(answer):
        norm = normalize(tok)
        if norm and norm not in haystack and norm not in allowed:
            missing.append(tok)
    if len(missing) > max_unsupported:
        return LexicalResult(False, valid, missing, f"terms not found in cited evidence: {', '.join(missing[:6])}")
    return LexicalResult(True, valid, missing, "ok")


def parse_verdict(reply: str) -> tuple[str, str]:
    """Returns (SUPPORTED | UNSUPPORTED | INCONCLUSIVE, issues text)."""
    m = re.search(r"VERDICT:\s*(UNSUPPORTED|SUPPORTED)", reply, re.I)
    verdict = m.group(1).upper() if m else "INCONCLUSIVE"
    issues = re.search(r"ISSUES:\s*(.*)", reply, re.I | re.S)
    return verdict, (issues.group(1).strip()[:300] if issues else "")
