"""Markdown, reStructuredText and plain-text loaders producing the same Blocks."""
from __future__ import annotations

import re

from rag.types import Block

VERSION_RE = re.compile(r"(Changed in version|New in version|Deprecated since|Deprecated in version|Removed in version)", re.I)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


# ------------------------------------------------------------------ Markdown
def markdown_to_blocks(src: str) -> list[Block]:
    src = re.sub(r"\A---\n.*?\n---\n", "", src, flags=re.S)  # YAML front matter
    lines = src.splitlines()
    blocks: list[Block] = []
    para: list[str] = []
    i = 0

    def flush() -> None:
        if para:
            text = "\n".join(para).strip()
            if text:
                kind = "note" if VERSION_RE.search(text[:80]) else "text"
                blocks.append(Block(kind, text))
            para.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        fence = re.match(r"^\s*(```+|~~~+)", line)
        if fence:
            flush()
            marker = fence.group(1)
            code = [line.strip()]
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(marker[:3]):
                code.append(lines[i])
                i += 1
            code.append(marker)
            i += 1
            blocks.append(Block("code", "\n".join(code)))
            continue
        m = re.match(r"^(#{1,6})\s+(.*?)\s*(?:\{\s*#([\w\-.:]+)\s*\})?\s*#*\s*$", line)
        if m:
            flush()
            title = m.group(2).strip()
            blocks.append(Block("heading", title, level=len(m.group(1)), anchor=m.group(3) or _slug(title)))
            i += 1
            continue
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|?[\s:\-|]+\|[\s:\-|]*$", lines[i + 1]):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            blocks.append(Block("table", "\n".join(rows)))
            continue
        if not stripped:
            flush()
        else:
            para.append(line.rstrip())
        i += 1
    flush()
    return blocks


# ------------------------------------------------------------------ reStructuredText
_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+._:])\1{2,}\s*$")
_ENTRY_DIRECTIVE = re.compile(r"^\.\. (?:py:|c:|cpp:)?(function|method|class|attribute|data|exception|classmethod|staticmethod|decorator|c:function|c:macro|c:type)::\s*(.+)$")
_VERSION_DIRECTIVE = re.compile(r"^\.\. (versionchanged|versionadded|deprecated|versionremoved)::\s*(.*)$")


def _indented(lines: list[str], start: int) -> tuple[list[str], int]:
    body: list[str] = []
    i = start
    while i < len(lines) and (not lines[i].strip() or lines[i].startswith((" ", "\t"))):
        body.append(lines[i])
        i += 1
    while body and not body[-1].strip():
        body.pop()
    return body, i


def rst_to_blocks(src: str) -> list[Block]:
    lines = src.splitlines()
    blocks: list[Block] = []
    levels: dict[str, int] = {}
    para: list[str] = []
    i = 0

    def flush() -> None:
        if para:
            text = "\n".join(para).strip()
            if text:
                blocks.append(Block("text", text))
            para.clear()

    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if line.strip() and _UNDERLINE.match(nxt) and len(nxt.strip()) >= len(line.strip()) and not _UNDERLINE.match(line):
            flush()
            ch = nxt.strip()[0]
            level = levels.setdefault(ch, len(levels) + 1)
            blocks.append(Block("heading", line.strip(), level=level, anchor=_slug(line)))
            i += 2
            continue
        m = _ENTRY_DIRECTIVE.match(line)
        if m:
            flush()
            sig = m.group(2).strip()
            body, i = _indented(lines, i + 1)
            text = sig + "\n\n" + "\n".join(b[3:] if b.startswith("   ") else b.strip() for b in body).strip()
            name = re.match(r"[\w.]+", sig)
            blocks.append(Block("entry", text.strip(), anchor=name.group(0) if name else ""))
            continue
        m = _VERSION_DIRECTIVE.match(line)
        if m:
            flush()
            body, i = _indented(lines, i + 1)
            label = {"versionchanged": "Changed in version", "versionadded": "New in version",
                     "deprecated": "Deprecated since version", "versionremoved": "Removed in version"}[m.group(1)]
            text = f"{label} {m.group(2)} " + " ".join(b.strip() for b in body if b.strip())
            blocks.append(Block("note", text.strip()))
            continue
        if re.match(r"^\.\. (code-block|sourcecode|code|highlight)::", line) or line.rstrip().endswith("::"):
            if line.rstrip().endswith("::") and not line.startswith(".."):
                para.append(line.rstrip()[:-1] if line.strip() != "::" else "")
            flush()
            body, i = _indented(lines, i + 1)
            code = "\n".join(b[3:] if b.startswith("   ") else b.strip() for b in body).strip("\n")
            if code.strip():
                blocks.append(Block("code", "```\n" + code + "\n```"))
            continue
        if re.match(r"^\s*(\+[-=+]+\+|={3,}\s+={3,})", line):  # grid / simple tables
            flush()
            rows = []
            while i < len(lines) and lines[i].strip():
                rows.append(lines[i].rstrip())
                i += 1
            blocks.append(Block("table", "\n".join(rows)))
            continue
        if re.match(r"^\.\. list-table::", line):
            flush()
            body, i = _indented(lines, i + 1)
            blocks.append(Block("table", "\n".join(b.strip() for b in body if b.strip())))
            continue
        if line.startswith(".. "):  # other directives / comments: skip their body
            _, i = _indented(lines, i + 1)
            continue
        if not line.strip():
            flush()
        else:
            para.append(line.rstrip())
        i += 1
    flush()
    return blocks


# ------------------------------------------------------------------ plain text
def text_to_blocks(src: str) -> list[Block]:
    return [Block("text", p.strip()) for p in re.split(r"\n\s*\n", src) if p.strip()]
