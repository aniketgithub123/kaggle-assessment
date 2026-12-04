"""Document-aware chunking.

Rules (see the report for rationale):
1. Chunks never cross a heading boundary; the heading path is stored as metadata.
2. API entries (signature + parameters + notes) are ONE chunk (`function`); an
   oversized entry is split on paragraph boundaries and every part repeats the
   signature line.
3. Tables are ONE chunk (`table`); an oversized table is split by rows and every
   part repeats the caption and header rows, so a row never loses its header.
4. Version notes ("Changed in version ...") are glued to the block they modify.
5. A short introductory paragraph directly before a table or code block stays
   with it, and a code block stays with the paragraph that explains it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from rag.config import ChunkingCfg
from rag.types import Block, Chunk

VERSION_RE = re.compile(r"(Changed in version|New in version|Deprecated since|Deprecated in version|Removed in version)", re.I)


@dataclass
class _Pending:
    kind: str
    text: str
    anchor: str


@dataclass
class _State:
    path: list[tuple[int, str]] = field(default_factory=list)
    anchor: str = ""

    def section(self, fallback: str) -> str:
        names = [t for _, t in self.path]
        return " > ".join(names) if names else fallback


def split_table(text: str, max_chars: int) -> list[str]:
    """Split a rendered table by rows; every part repeats caption + header rows."""
    lines = text.split("\n")
    if len(text) <= max_chars or len(lines) < 4:
        return [text]
    head: list[str] = []
    idx = 0
    if lines[0].startswith("Table:"):
        head.append(lines[0])
        idx = 1
    # markdown tables: header row + separator row
    if idx + 1 < len(lines) and re.match(r"^\|[\s:\-|]*$", lines[idx + 1].replace("---", "-")):
        head.extend(lines[idx: idx + 2])
        idx += 2
    else:
        head.extend(lines[idx: idx + 1])
        idx += 1
    header = "\n".join(head)
    parts: list[str] = []
    cur: list[str] = []
    size = len(header)
    for row in lines[idx:]:
        if cur and size + len(row) + 1 > max_chars:
            parts.append(header + "\n" + "\n".join(cur))
            cur, size = [], len(header)
        cur.append(row)
        size += len(row) + 1
    if cur:
        parts.append(header + "\n" + "\n".join(cur))
    return parts


def split_entry(text: str, max_chars: int) -> list[str]:
    """Split an oversized API entry on paragraph boundaries, repeating the signature."""
    if len(text) <= max_chars:
        return [text]
    paras = text.split("\n\n")
    sig = paras[0]
    parts: list[str] = []
    cur = sig
    for p in paras[1:]:
        if len(cur) + len(p) + 2 > max_chars and cur != sig:
            parts.append(cur)
            cur = sig
        if len(sig) + len(p) + 2 > max_chars:  # single huge paragraph: hard split on lines
            for line in p.split("\n"):
                if len(cur) + len(line) + 1 > max_chars and cur != sig:
                    parts.append(cur)
                    cur = sig
                cur += "\n" + line
        else:
            cur += "\n\n" + p
    if cur != sig or not parts:
        parts.append(cur)
    return parts


class Chunker:
    def __init__(self, cfg: ChunkingCfg) -> None:
        self.cfg = cfg

    def chunk_blocks(self, blocks: list[Block], *, document: str, version: str, source_file: str,
                     fallback_title: str) -> list[dict]:
        """Return chunk dicts (without ids) in document order."""
        out: list[dict] = []
        state = _State()
        buf: list[_Pending] = []

        def section() -> str:
            return state.section(fallback_title)

        def emit(kind: str, text: str, anchor: str, force_section: str | None = None) -> None:
            text = text.strip()
            if not text:
                return
            out.append({
                "document": document, "version": version, "source_file": source_file,
                "section": force_section or section(), "anchor": anchor or state.anchor,
                "chunk_type": kind, "text": text, "has_version_note": bool(VERSION_RE.search(text)),
            })

        def flush() -> None:
            if not buf:
                return
            cur: list[_Pending] = []
            size = 0
            anchor = buf[0].anchor
            kinds: set[str] = set()

            def close() -> None:
                nonlocal cur, size, kinds, anchor
                if cur:
                    kind = "code" if kinds == {"code"} else "text"
                    emit(kind, "\n\n".join(p.text for p in cur), anchor)
                cur, size, kinds = [], 0, set()

            for unit in buf:
                if cur and size + len(unit.text) > self.cfg.max_chars:
                    close()
                if not cur:
                    anchor = unit.anchor
                cur.append(unit)
                size += len(unit.text) + 2
                kinds.add(unit.kind)
            close()
            buf.clear()

        for blk in blocks:
            if blk.kind == "heading":
                flush()
                while state.path and state.path[-1][0] >= blk.level:
                    state.path.pop()
                state.path.append((blk.level, blk.text))
                state.anchor = blk.anchor
                continue
            if blk.kind == "entry":
                flush()
                parts = split_entry(blk.text, self.cfg.entry_max_chars)
                for j, part in enumerate(parts):
                    emit("function", part, blk.anchor)
                continue
            if blk.kind == "table":
                intro = ""
                if buf and buf[-1].kind == "text" and len(buf[-1].text) <= self.cfg.glue_intro_max_chars:
                    intro = buf.pop().text + "\n\n"
                flush()
                for part in split_table(blk.text, self.cfg.table_max_chars):
                    emit("table", intro + part, blk.anchor)
                    intro = ""
                continue
            if blk.kind == "note":
                if buf:
                    buf[-1].text += "\n\n" + blk.text      # never separate a note from its subject
                else:
                    buf.append(_Pending("text", blk.text, state.anchor))
                continue
            if blk.kind == "code":
                if buf and buf[-1].kind == "text":
                    buf[-1].text += "\n\n" + blk.text      # keep code with its explanation
                    buf[-1].kind = "text"
                else:
                    buf.append(_Pending("code", blk.text, state.anchor))
                continue
            buf.append(_Pending("text", blk.text, state.anchor))
        flush()
        return self._merge_small(out)

    def _merge_small(self, chunks: list[dict]) -> list[dict]:
        """Merge tiny text chunks into the previous chunk of the same section."""
        merged: list[dict] = []
        for ch in chunks:
            prev = merged[-1] if merged else None
            if (prev is not None and ch["chunk_type"] in ("text", "code") and len(ch["text"]) < self.cfg.min_chars
                    and prev["chunk_type"] in ("text", "code") and prev["section"] == ch["section"]
                    and len(prev["text"]) + len(ch["text"]) <= self.cfg.max_chars * 1.3):
                prev["text"] += "\n\n" + ch["text"]
                prev["has_version_note"] = prev["has_version_note"] or ch["has_version_note"]
                continue
            merged.append(ch)
        return merged
