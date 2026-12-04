"""Loading and validating questions.jsonl (schema required by the assessment)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

REQUIRED = ["id", "question", "category", "gold_answer", "gold_passages"]
CATEGORY_COUNTS = {"single_passage": 9, "table_lookup": 4, "multi_document": 2, "version_dependent": 1, "unanswerable": 4}


def load_questions(path: Path) -> list[dict]:
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{n} is not a complete JSON object on one line ({exc}). "
                                 "JSONL needs exactly one object per line.") from exc
    return out


def validate_schema(questions: list[dict], valid_docs: set[str]) -> list[str]:
    """Return a list of problems (empty list = valid and frozen-ready)."""
    problems: list[str] = []
    if len(questions) != 20:
        problems.append(f"expected 20 questions, found {len(questions)}")
    ids = [q.get("id") for q in questions]
    for dup, n in Counter(ids).items():
        if n > 1:
            problems.append(f"duplicate id {dup}")
    counts = Counter(q.get("category") for q in questions)
    for cat, want in CATEGORY_COUNTS.items():
        if counts.get(cat, 0) != want:
            problems.append(f"category {cat}: expected {want}, found {counts.get(cat, 0)}")
    for cat in counts:
        if cat not in CATEGORY_COUNTS:
            problems.append(f"unknown category {cat!r}")
    for q in questions:
        qid = q.get("id", "?")
        for key in REQUIRED:
            if key not in q:
                problems.append(f"{qid}: missing field {key}")
        if not str(q.get("question", "")).strip():
            problems.append(f"{qid}: empty question")
        answerable = q.get("category") != "unanswerable"
        gp = q.get("gold_passages", [])
        if answerable:
            if not str(q.get("gold_answer", "")).strip():
                problems.append(f"{qid}: gold_answer is empty")
            if not gp:
                problems.append(f"{qid}: gold_passages is empty")
            if q.get("category") == "multi_document" and len({p.get("doc") for p in gp}) < 2:
                problems.append(f"{qid}: multi_document needs gold passages from two different docs")
        elif gp:
            problems.append(f"{qid}: unanswerable question must have no gold_passages")
        for p in gp:
            if not {"doc", "section", "quote"} <= set(p):
                problems.append(f"{qid}: gold passage needs doc, section, quote")
            elif p["doc"] not in valid_docs:
                problems.append(f"{qid}: gold passage doc {p['doc']!r} not in configured documents")
    return problems
