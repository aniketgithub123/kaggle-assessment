"""Tokenisation shared by BM25 and the sufficiency grader.

Technical documentation is full of identifiers (`numpy.ndarray.itemsize`,
`PyRun_String`, `model_validate_json`).  The tokeniser keeps dotted names whole
*and* emits their parts so that both exact and partial queries match.
"""
from __future__ import annotations

import re

_ATOM = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_DOTTED = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+")

STOPWORDS = frozenset(
    """a an and are as at be been being by can could did do does for from had has have how i if in into is it its
    me my of on or our should so than that the their them then there these they this those to was we were what when
    where which who whom why will with would you your about according also any each exactly specifically between
    use used using get given please explain describe tell example take takes make makes""".split()
)


def stem(token: str) -> str:
    """Very light suffix stripper, only for plain lowercase alphabetic words."""
    if not token.isalpha() or len(token) <= 4:
        return token
    for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: len(token) - len(suffix)] + repl
    return token


def atoms(text: str) -> list[str]:
    """Lower-cased atomic word/identifier tokens."""
    return [m.group(0).lower() for m in _ATOM.finditer(text)]


def tokenize(text: str) -> list[str]:
    """Tokens used for BM25: atoms, stems, and whole dotted identifiers."""
    out: list[str] = []
    for tok in atoms(text):
        out.append(tok)
        s = stem(tok)
        if s != tok:
            out.append(s)
    out.extend(m.group(0).lower() for m in _DOTTED.finditer(text))
    return out


def query_terms(text: str) -> list[str]:
    """Unique, non-stopword atomic terms of a question (order preserved)."""
    seen: dict[str, None] = {}
    for tok in atoms(text):
        if tok not in STOPWORDS and len(tok) > 1:
            seen.setdefault(tok, None)
    return list(seen)


def identifier_terms(text: str) -> list[str]:
    """Identifier-like terms (dotted, snake_case, CamelCase, backticked, digits)."""
    found: dict[str, None] = {}
    for m in re.finditer(r"`([^`]+)`", text):
        found.setdefault(m.group(1).strip(), None)
    for m in _DOTTED.finditer(text):
        found.setdefault(m.group(0), None)
    for m in re.finditer(r"\b[A-Za-z]+_[A-Za-z0-9_]+\b|\b[A-Z][a-z]+(?:[A-Z][a-z0-9]+)+\b|\b\w+\(\)", text):
        found.setdefault(m.group(0).rstrip("()"), None)
    return list(found)


def normalize(text: str) -> str:
    """Lower-case and collapse everything that is not alphanumeric (for matching)."""
    return " ".join(re.findall(r"[a-z0-9_]+", text.lower()))
