"""EDGAR 10-K HTML (inline XBRL) -> the element stream the chunkers read (``rag.parse.Element``).

EDGAR HTML has no pages, so ``Element.page`` holds the **citation unit** instead: a run of consecutive elements
that starts at a heading. A new unit starts at every ``Item N.`` heading, and at any other heading once the current
unit holds at least ``MIN_UNIT_CHARS`` characters; a unit that reaches ``MAX_UNIT_CHARS`` is closed at the next
element boundary (a table is never split across units). Units are numbered 0, 1, 2 ... in document order, so a
citation is ``(accession, unit)``, shown as ``<doc_name> u<unit> (<Item>)``. The parse is deterministic, and the
input file is content-hashed in the EDGAR manifest, so a unit number is stable for a given filing. Chunks never
cross a unit (the chunkers never cross a page), so every chunk carries its unit in ``Chunk.page``.

Kinds: ``heading`` (``Item N.`` lines and short all-bold lines), ``text`` (paragraphs, ``PART`` lines), ``table``
(markdown; layout tables with one row or one column become text). Hidden blocks (the ``ix:header``), page numbers
and running headers/footers (short lines repeated ``RUNNING_REPEATS`` times or more) are dropped. Inline XBRL tags
keep their text; ``dei`` cover facts (fiscal year focus, period end) are read separately by ``cover_facts``.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import lxml.html
from lxml import etree

from filings_analyst.rag.parse import Element

MIN_UNIT_CHARS = 1500
MAX_UNIT_CHARS = 8000
RUNNING_REPEATS = 8
HEADING_MAX_CHARS = 120
_BLOCK = {"div", "p", "table", "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "center",
          "blockquote", "body", "dl", "dt", "dd", "pre", "form"}
_SKIP = {"script", "style", "head", "title", "ix:header", "noscript"}
_ITEM_NO = r"items?\s+(\d{1,2}[a-c]?)(?:\s*(?:and|,|&)\s*\d{1,2}[a-c]?)*"
_ITEM_HEAD = re.compile(rf"^{_ITEM_NO}\s*[.:–—�-]", re.IGNORECASE)
_ITEM_ONLY = re.compile(rf"^{_ITEM_NO}\.?$", re.IGNORECASE)
_PART = re.compile(r"^part\s+(i|ii|iii|iv)\b\.?", re.IGNORECASE)
_PAGE_NO = re.compile(r"^(?:page\s+)?(?:\d{1,3}|[ivxlc]{1,6}|[a-z]?-?\d{1,3}|\d{1,3}\s*of\s*\d{1,3})$", re.IGNORECASE)
_BOLD = re.compile(r"font-weight\s*:\s*(?:bold|[6-9]00)", re.IGNORECASE)
_HIDDEN = re.compile(r"display\s*:\s*none", re.IGNORECASE)
_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class Unit:
    unit: int
    item: str  # "Item 7", or "" before the first item heading
    heading: str  # the unit's first heading text ("" if it starts mid-section)
    chars: int


def _tag(el) -> str:
    t = el.tag if isinstance(el.tag, str) else ""
    return t.lower().rsplit("}", 1)[-1] if "}" in t else t.lower()


def _norm(text: str) -> str:
    return _WS.sub(" ", text.replace("\xa0", " ").replace("​", "")).strip()


def _hidden(el) -> bool:
    return bool(_HIDDEN.search(el.get("style") or ""))


def _all_bold(el) -> bool:
    """Every non-blank text run in ``el`` sits inside a bold element (b/strong or a bold font-weight style)."""
    def bold(node) -> bool:
        while node is not None:
            if _tag(node) in ("b", "strong") or _BOLD.search(node.get("style") or ""):
                return True
            node = node.getparent()
        return False

    runs = 0
    for node in el.iter():
        if not isinstance(node.tag, str):
            continue
        if node.text and node.text.strip():
            runs += 1
            if not bold(node):
                return False
        if node is not el and node.tail and node.tail.strip():
            runs += 1
            if not bold(node.getparent()):
                return False
    return runs > 0


def _cell_text(cell) -> str:
    return _norm(cell.text_content())


def table_rows(table) -> list[list[str]]:
    """Rows of cell texts with spacer cells dropped: ``$`` joins the next cell, ``)`` and ``%`` join the previous one.
    The first cell is kept even when empty, so a header row with a blank label column stays aligned with the body."""
    rows = []
    for tr in table.iter("tr"):
        cells = [_cell_text(td) for td in tr if _tag(td) in ("td", "th")]
        if not any(cells):
            continue
        first, rest = cells[0], [c for c in cells[1:] if c]
        merged: list[str] = []
        pending = ""
        for c in rest:
            if c in ("$", "€", "£"):
                pending = c
                continue
            if merged and (c in (")", "%", ")%", "%)") or re.fullmatch(r"\)?\s*%?", c)):
                merged[-1] += c
                continue
            merged.append(f"{pending}{c}" if pending else c)
            pending = ""
        rows.append([first, *merged])
    return rows


def table_markdown(rows: list[list[str]]) -> str:
    width = max(len(r) for r in rows)

    def line(r: list[str]) -> str:
        return "| " + " | ".join(c.replace("|", "/") for c in r + [""] * (width - len(r))) + " |"

    return "\n".join([line(rows[0]), "|" + "---|" * width, *(line(r) for r in rows[1:])])


def _running_key(text: str) -> str:
    """A short line with its page number removed, so "Acme 2024 Annual Report 17" repeats as one running footer."""
    return re.sub(r"[\s|–—-]*\d{1,3}$", "", text).strip().lower()


def _blocks(root) -> list[tuple[str, str, object]]:
    """(kind, text, element) for each leaf block in document order; kind is ``table`` or ``para``."""
    out: list[tuple[str, str, object]] = []

    def visit(el) -> None:
        tag = _tag(el)
        if tag in _SKIP or _hidden(el):
            return
        if tag == "table":
            out.append(("table", "", el))
            return
        has_block = any(isinstance(c.tag, str) and _tag(c) in _BLOCK for c in el.iter() if c is not el)
        if not has_block:
            text = _norm(el.text_content())
            if text:
                out.append(("para", text, el))
            return
        if el.text and el.text.strip():
            out.append(("para", _norm(el.text), el))
        for child in el:
            if not isinstance(child.tag, str):
                continue
            visit(child)
            if child.tail and child.tail.strip():
                out.append(("para", _norm(child.tail), el))

    body = root.find(".//body")
    visit(body if body is not None else root)
    return out


def _parse_root(raw: bytes):
    # Drop the XML declaration (lxml.html refuses str input with one) and parse bytes as HTML.
    raw = re.sub(rb"^\s*<\?xml[^>]*\?>", b"", raw)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:  # a few older filings are windows-1252
        text = raw.decode("cp1252", errors="replace")
    root = lxml.html.fromstring(text, parser=lxml.html.HTMLParser(recover=True, huge_tree=True))
    for br in root.iter("br"):  # a line break separates words ("September 26,<br>2026")
        br.tail = " " + (br.tail or "")
    return root


def raw_elements(raw: bytes) -> list[tuple[str, int | None, str]]:
    """(kind, level, text) per block before unit numbering: headings, text and tables, running lines dropped."""
    blocks = _blocks(_parse_root(raw))
    items: list[tuple[str, int | None, str]] = []
    for kind, text, el in blocks:
        if kind == "table":
            rows = table_rows(el)
            if not rows:
                continue
            if len(rows) == 1 or max(len(r) for r in rows) == 1:
                # layout table: one line per row
                for r in rows:
                    t = _norm(" ".join(c for c in r if c))
                    if t:
                        items.append(("para", None, t))
                continue
            items.append(("table", None, table_markdown(rows)))
        else:
            items.append(("para", None, text))
    counts = Counter(_running_key(t) for k, _, t in items if k == "para" and len(t) <= 80)
    out: list[tuple[str, int | None, str]] = []
    for kind, level, text in items:
        if kind == "table":
            out.append(("table", None, text))
            continue
        structural = bool(_ITEM_ONLY.fullmatch(text) or _ITEM_HEAD.match(text) or _PART.match(text))
        if _PAGE_NO.fullmatch(text) or (not structural and len(text) <= 80 and counts[_running_key(text)] >= RUNNING_REPEATS):
            continue
        out.append((kind, level, text))
    # second pass: classify paragraphs; merge "Item 7." lines with a following title line
    final: list[tuple[str, int | None, str]] = []
    para_els = {}
    for kind, text, el in blocks:
        if kind == "para":
            para_els.setdefault(text, el)
    i = 0
    while i < len(out):
        kind, _, text = out[i]
        if kind == "para":
            if _ITEM_ONLY.fullmatch(text) and i + 1 < len(out) and out[i + 1][0] == "para" and len(out[i + 1][2]) <= HEADING_MAX_CHARS:
                final.append(("heading", 1, f"{text.rstrip('.')}. {out[i + 1][2]}"))
                i += 2
                continue
            if _ITEM_HEAD.match(text) and len(text) <= HEADING_MAX_CHARS * 2:
                final.append(("heading", 1, text))
            elif _PART.match(text) and len(text) <= HEADING_MAX_CHARS:
                final.append(("text", None, text))
            elif len(text) <= HEADING_MAX_CHARS and text[-1] not in ".:;," and para_els.get(text) is not None \
                    and _all_bold(para_els[text]) and re.search(r"[A-Za-z]{3}", text):
                final.append(("heading", 2, text))
            else:
                final.append(("text", None, text))
        else:
            final.append((kind, None, text))
        i += 1
    return final


def number_units(items: list[tuple[str, int | None, str]]) -> tuple[list[Element], list[Unit]]:
    """Assign citation units (see the module docstring) and return the elements plus one ``Unit`` row per unit."""
    elements: list[Element] = []
    units: list[Unit] = []
    unit, size, item, head = 0, 0, "", ""
    started = False
    for kind, level, text in items:
        is_item = kind == "heading" and level == 1
        new = started and (
            is_item or (kind == "heading" and size >= MIN_UNIT_CHARS) or size >= MAX_UNIT_CHARS
        )
        if new:
            units.append(Unit(unit, item, head, size))
            unit, size, head = unit + 1, 0, ""
        if is_item:
            m = re.match(_ITEM_NO, text, re.IGNORECASE)
            item = f"Item {m.group(1).upper()}"
        if kind == "heading" and not head:
            head = text
        elements.append(Element(unit, kind, level, text))
        size += len(text)
        started = True
    if started:
        units.append(Unit(unit, item, head, size))
    return elements, units


def parse_html(raw: bytes) -> tuple[list[Element], list[Unit]]:
    return number_units(raw_elements(raw))


COVER_FACTS = ("DocumentFiscalYearFocus", "DocumentPeriodEndDate", "DocumentType", "EntityRegistrantName")


def cover_facts(raw: bytes) -> dict[str, str]:
    """dei cover facts tagged in the filing (first occurrence of each), text only. Each tag's text runs to the
    next closing ``ix:nonNumeric``, which handles one tag nested inside another."""
    out: dict[str, str] = {}
    for name in COVER_FACTS:
        m = re.search(rb"<ix:nonnumeric[^>]*name=[\"']dei:" + name.encode() + rb"[\"'][^>]*>(.*?)</ix:nonnumeric>", raw, re.I | re.S)
        if m:
            text = re.sub(rb"<[^>]+>", b"", m.group(1)).decode("utf-8", "replace")
            out[name] = _norm(etree.HTML(f"<p>{text}</p>").xpath("string()") if "&" in text else text)
    return out


def citation(doc_name: str, unit: int, item: str = "") -> str:
    return f"{doc_name} u{unit}" + (f" ({item})" if item else "")
