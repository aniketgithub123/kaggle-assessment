"""Structure-aware HTML -> Block conversion (Sphinx, pydata-sphinx, mkdocs-material).

What is deliberately preserved:
* headings with their anchors (needed for precise citations),
* API entries (`<dl>` with `<dt class="sig">`): signature + parameter descriptions
  + "Changed in version" notes stay in ONE block,
* tables, rendered as Markdown rows (so a row is never separated from its header),
* code blocks, version notes and admonitions.
Navigation, headers, footers, scripts, styles and permalink anchors are removed.
"""
from __future__ import annotations

import re

from bs4 import BeautifulSoup, NavigableString, Tag

from rag.types import Block

HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
DROP_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "button", "svg", "iframe"]
DROP_CLASSES = {
    "headerlink", "sphinxsidebar", "related", "bd-sidebar", "bd-sidebar-primary", "bd-sidebar-secondary",
    "bd-toc", "bd-header", "bd-footer", "md-sidebar", "md-header", "md-footer", "md-nav", "md-source-file",
    "md-top", "prev-next-area", "prev-next-footer", "edit-this-page", "toc", "navigation", "toctree-wrapper",
    "md-content__button", "viewcode-link", "footnote-reference",
}
MAIN_SELECTORS = ["article", "div[role=main]", "main", "div.body", "div.document", "body"]
VERSION_CLASSES = {"versionadded", "versionchanged", "deprecated", "versionremoved", "version-modified"}
VERSION_RE = re.compile(r"\b(Changed in version|New in version|Deprecated since|Deprecated in version|Removed in version)\b", re.I)
NOTE_CLASSES = {"admonition", "note", "warning", "seealso", "important", "tip", "caution", "danger"}
INLINE_TAGS = {"a", "em", "strong", "code", "span", "b", "i", "sup", "sub", "kbd", "abbr", "cite", "samp", "var", "tt", "small"}


def _classes(el: Tag) -> set[str]:
    cls = el.get("class") or []
    return set(cls if isinstance(cls, list) else str(cls).split())


def _clean_ws(text: str) -> str:
    text = text.replace("\xa0", " ").replace("¶", "").replace("\u200b", "")
    return re.sub(r"[ \t]+", " ", text).strip()


def _inline_text(el: Tag) -> str:
    return _clean_ws(re.sub(r"\s+", " ", el.get_text("", strip=False)))


def _anchor_of(el: Tag) -> str:
    if el.get("id"):
        return str(el["id"])
    parent = el.parent
    while isinstance(parent, Tag):
        if parent.get("id") and parent.name in {"section", "div", "article"}:
            return str(parent["id"])
        parent = parent.parent
    return ""


def render_table(table: Tag) -> str:
    """Render an HTML table as Markdown, keeping header and every row together."""
    rows: list[list[str]] = []
    header_rows = 0
    for tr in table.find_all("tr"):
        cells = tr.find_all(["th", "td"])
        if not cells:
            continue
        rows.append([_inline_text(c).replace("|", "/") for c in cells])
        if tr.find_parent("thead") is not None or all(c.name == "th" for c in cells):
            header_rows = max(header_rows, len(rows))
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines: list[str] = []
    caption = table.find("caption")
    if caption is not None:
        lines.append(f"Table: {_inline_text(caption)}")
    head = rows[0]
    body = rows[1:] if header_rows <= 1 else rows[header_rows:]
    if header_rows > 1:
        head = [" / ".join(filter(None, col)) for col in zip(*rows[:header_rows])]
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "---|" * width)
    lines.extend("| " + " | ".join(r) + " |" for r in body)
    return "\n".join(lines)


class HtmlConverter:
    """Walks a cleaned DOM and appends Blocks."""

    def __init__(self) -> None:
        self.blocks: list[Block] = []

    # ---------------------------------------------------------------- rendering
    def render(self, el: Tag, skip_object_dl: bool = False) -> str:
        """Render a subtree to readable text (nested API entries are skipped).

        Consecutive text nodes and inline tags form ONE run (a paragraph's sentence),
        block-level children are separated by blank lines.
        """
        parts: list[str] = []
        run: list[str] = []

        def flush_run() -> None:
            text = _clean_ws(re.sub(r"\s+", " ", "".join(run)))
            run.clear()
            if text:
                parts.append(text)

        for child in el.children:
            if isinstance(child, NavigableString):
                run.append(str(child))
                continue
            name = child.name
            if name in INLINE_TAGS:
                run.append(child.get_text(""))
                continue
            if name == "br":
                run.append(" ")
                continue
            flush_run()
            if name == "pre":
                parts.append("```\n" + child.get_text().strip("\n") + "\n```")
            elif name == "table":
                parts.append(render_table(child))
            elif name in ("ul", "ol"):
                items = []
                for i, li in enumerate(child.find_all("li", recursive=False), 1):
                    bullet = f"{i}." if name == "ol" else "-"
                    items.append(f"{bullet} {self.render(li)}".replace("\n", " ").strip())
                parts.append("\n".join(items))
            elif name == "dl":
                if skip_object_dl and self._is_object_dl(child):
                    continue
                parts.append(self._render_dl_inline(child))
            elif name in HEADINGS:
                parts.append(_inline_text(child))
            else:
                inner = self.render(child, skip_object_dl)
                if inner:
                    parts.append(inner)
        flush_run()
        text = "\n\n".join(p for p in parts if p)
        return re.sub(r"\n{3,}", "\n\n", text).strip()

    def _render_dl_inline(self, dl: Tag) -> str:
        lines: list[str] = []
        for child in dl.children:
            if not isinstance(child, Tag):
                continue
            if child.name == "dt":
                lines.append(_inline_text(child).rstrip(":") + ":")
            elif child.name == "dd":
                body = self.render(child)
                lines.append("  " + body.replace("\n", "\n  "))
        return "\n".join(lines)

    @staticmethod
    def _is_object_dl(dl: Tag) -> bool:
        return any("sig" in _classes(dt) for dt in dl.find_all("dt", recursive=False))

    # ---------------------------------------------------------------- walking
    def walk(self, root: Tag) -> None:
        for child in list(root.children):
            if isinstance(child, NavigableString):
                t = _clean_ws(str(child))
                if t:
                    self.blocks.append(Block("text", t))
                continue
            self._visit(child)

    def _visit(self, el: Tag) -> None:
        name, cls = el.name, _classes(el)
        if name in HEADINGS:
            text = _inline_text(el)
            if text:
                self.blocks.append(Block("heading", text, level=HEADINGS[name], anchor=_anchor_of(el)))
        elif name == "table":
            text = render_table(el)
            if text:
                kind = "code" if "dataframe" in cls else "table"
                self.blocks.append(Block(kind, text, anchor=_anchor_of(el)))
        elif name == "pre":
            code = el.get_text().strip("\n")
            if code.strip():
                self.blocks.append(Block("code", "```\n" + code + "\n```"))
        elif name == "dl":
            if self._is_object_dl(el):
                self._visit_object_dl(el)
            else:
                text = self._render_dl_inline(el)
                if text:
                    self.blocks.append(Block("text", text))
        elif name in ("ul", "ol"):
            text = self.render(el)
            if text:
                self.blocks.append(Block("text", text))
        elif name == "p":
            text = self.render(el)
            if text:
                kind = "note" if VERSION_RE.match(text) else "text"
                self.blocks.append(Block(kind, text))
        elif name == "div" and cls & VERSION_CLASSES:
            text = self.render(el)
            if text:
                self.blocks.append(Block("note", text))
        elif name == "div" and (cls & NOTE_CLASSES) and not el.find(["h1", "h2", "h3"]):
            text = self.render(el)
            if text:
                self.blocks.append(Block("note", text))
        elif name == "div" and any(c.startswith("highlight") for c in cls) and el.find("pre"):
            pre = el.find("pre")
            code = pre.get_text().strip("\n")
            if code.strip():
                self.blocks.append(Block("code", "```\n" + code + "\n```"))
        elif name in {"section", "div", "article", "main", "details", "blockquote", "figure", "body", "summary", "li"}:
            self.walk(el)
        elif name in INLINE_TAGS:
            text = _inline_text(el)
            if text:
                self.blocks.append(Block("text", text))

    def _visit_object_dl(self, dl: Tag) -> None:
        """Each (dt..., dd) pair becomes one `entry` block; nested entries follow it."""
        sigs: list[Tag] = []
        for child in dl.children:
            if not isinstance(child, Tag):
                continue
            if child.name == "dt":
                sigs.append(child)
            elif child.name == "dd":
                self._emit_entry(sigs, child)
                sigs = []
        if sigs:
            self._emit_entry(sigs, None)

    def _emit_entry(self, sigs: list[Tag], dd: Tag | None) -> None:
        if not sigs:
            return
        sig_text = "\n".join(_inline_text(s) for s in sigs)
        anchor = next((str(s["id"]) for s in sigs if s.get("id")), "")
        body = self.render(dd, skip_object_dl=True) if dd is not None else ""
        text = sig_text + ("\n\n" + body if body else "")
        self.blocks.append(Block("entry", text, anchor=anchor))
        if dd is not None:
            for nested in dd.find_all("dl"):
                # only top-most object dl's inside this dd (nested ones are handled recursively)
                if self._is_object_dl(nested) and not self._has_object_dl_ancestor_within(nested, dd):
                    self._visit_object_dl(nested)

    def _has_object_dl_ancestor_within(self, node: Tag, boundary: Tag) -> bool:
        parent = node.parent
        while isinstance(parent, Tag) and parent is not boundary:
            if parent.name == "dl" and self._is_object_dl(parent):
                return True
            parent = parent.parent
        return False


def html_to_blocks(html: str) -> list[Block]:
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:  # lxml missing/broken -> pure-python parser
        soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(DROP_TAGS):
        tag.decompose()
    for tag in soup.find_all(True):
        if tag.attrs is not None and _classes(tag) & DROP_CLASSES:
            tag.decompose()
    root: Tag | None = None
    for sel in MAIN_SELECTORS:
        root = soup.select_one(sel)
        if root is not None:
            break
    if root is None:
        return []
    conv = HtmlConverter()
    conv.walk(root)
    return conv.blocks
