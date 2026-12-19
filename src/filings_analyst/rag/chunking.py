"""Docling elements -> chunks (pure: elements in, chunks out). Variants form a cumulative ladder:
section < tables < template; ``llm`` is ``tables`` with an LLM context line. Chunks never cross a page; ``idx`` is unique within a page."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace

from filings_analyst.rag.corpus import Chunk, windows
from filings_analyst.rag.parse import Element

CHUNKERS = ("naive", "section", "tables", "template", "llm")
TABLE_MAX_CHARS = 6000
# filing names for the doc_type values present in FinanceBench's document information
FORM_NAMES = {"10k": "10-K", "10k_annualreport": "10-K annual report", "10q": "10-Q", "8k": "8-K", "Earnings": "earnings release"}
_LOOKBACK = 6
_ITEM = re.compile(r"^\s*item\s+(\d+[A-C]?)\b\.?\s*[-:–—]?\s*(.*)$", re.IGNORECASE | re.DOTALL)
_UNITS = re.compile(r"in\s+(?:millions|thousands|billions)|except\s+per[\s-]share|\(\s*(?:millions|thousands|dollars)", re.IGNORECASE)


def parse_heading(text: str) -> tuple[str | None, str]:
    """(normalised item like 'Item 7' or None, remaining title) of a heading's text."""
    m = _ITEM.match(text)
    if m is None:
        return None, " ".join(text.split())
    return f"Item {m.group(1).upper()}", " ".join(m.group(2).split())


def template_meta(company: str, year: int, doc_type: str) -> str:
    return f"{company} | FY{year} | {FORM_NAMES[doc_type]}"


def section_path(item: str, heading: str) -> str:
    return " > ".join(p for p in (item, heading) if p)


def table_rows_as_flow(markdown: str) -> str:
    """Markdown table -> plain text: cells joined by spaces, separator rows dropped."""
    rows = []
    for line in markdown.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c) and any(cells):
            continue
        row = " ".join(c for c in cells if c)
        if row:
            rows.append(row)
    return " ".join(rows)


def split_table(markdown: str, prefix: str, limit: int = TABLE_MAX_CHARS) -> list[str]:
    """Pieces of ``prefix`` + header rows + body rows, each within ``limit`` (a lone oversize row stays whole);
    the two header lines (header row and separator) repeat in every piece."""
    lines = markdown.splitlines()
    head, body = "\n".join(lines[:2]), lines[2:]
    head_text = f"{prefix}\n{head}" if prefix else head
    if len(prefix) + len(markdown) + 1 <= limit or not body:
        return [f"{prefix}\n{markdown}" if prefix else markdown]
    pieces: list[str] = []
    cur: list[str] = []
    size = len(head_text)
    for row in body:
        if cur and size + len(row) + 1 > limit:
            pieces.append(head_text + "\n" + "\n".join(cur))
            cur, size = [], len(head_text)
        cur.append(row)
        size += len(row) + 1
    pieces.append(head_text + "\n" + "\n".join(cur))
    return pieces


def table_prefix(elements: list[Element], i: int) -> str:
    """Nearest preceding caption and nearest units line on the table's page (within a short lookback)."""
    table = elements[i]
    caption = units = ""
    for e in reversed(elements[max(0, i - _LOOKBACK):i]):
        if e.page != table.page:
            break
        if e.kind == "table":
            break
        if not caption and e.kind == "caption":
            caption = e.text
        if not units and e.kind in ("caption", "heading", "text") and _UNITS.search(e.text) and len(e.text) < 300:
            units = e.text
        if caption and units:
            break
    return "\n".join(dict.fromkeys(p for p in (caption, units) if p))


def chunk_elements(
    doc_name: str, elements: list[Element], variant: str, meta: str = "", size: int = 1500, overlap: int = 200,
    contexts: Mapping[str, str] | None = None,
) -> list[Chunk]:
    """Chunks of one doc for ``variant`` in section|tables|template|llm. ``meta`` is the template line's
    "company | FYyear | form" prefix; the full context line is ``meta | section path``. ``llm`` is the ``tables``
    chunks (same ids and text) with ``context`` taken from ``contexts`` (chunk id -> line), which must cover them all."""
    if variant not in CHUNKERS[1:]:
        raise ValueError(f"unknown variant {variant!r}")
    next_idx: defaultdict[int, int] = defaultdict(int)
    chunks: list[Chunk] = []
    item = heading = ""
    buf: list[str] = []
    buf_page = 0

    def emit(page: int, text: str, section: str, kind: str) -> None:
        context = " | ".join(p for p in (meta, section) if p) if variant == "template" else ""
        chunks.append(Chunk(doc_name, page, next_idx[page], text, section, kind, context))
        next_idx[page] += 1

    def flush() -> None:
        for _, window in windows(" ".join(buf), size, overlap):
            emit(buf_page, window, section_path(item, heading), "text")
        buf.clear()

    for i, e in enumerate(elements):
        if buf and e.page != buf_page:
            flush()
        buf_page = e.page
        if e.kind == "heading":
            flush()
            found, title = parse_heading(e.text)
            if found:
                item, heading = found, title
            else:
                heading = title
            buf.append(e.text)
        elif e.kind == "table":
            if variant != "section":
                prefix = table_prefix(elements, i)
                for piece in split_table(e.text, prefix):
                    emit(e.page, piece, section_path(item, heading), "table")
            else:
                buf.append(table_rows_as_flow(e.text))
        else:
            buf.append(e.text)
    flush()
    if variant == "llm":
        if contexts is None:
            raise ValueError("the llm variant needs contexts")
        missing = [c.id for c in chunks if c.id not in contexts]
        if missing:
            raise ValueError(f"no context line for {len(missing)} chunks of {doc_name}, e.g. {missing[0]}")
        chunks = [replace(c, context=contexts[c.id]) for c in chunks]
    return chunks


def merge_small_chunks(chunks: list[Chunk], min_chars: int, max_chars: int = TABLE_MAX_CHARS) -> list[Chunk]:
    """Join each chunk whose ``text`` is under ``min_chars`` into the following chunk, else the preceding one, when
    both share page and section and the joined text fits ``max_chars``; otherwise it stays. ``context`` (the template
    prefix) is a separate field, so it appears once. ``idx`` is renumbered per page. ``min_chars`` 0 returns ``chunks``."""
    if min_chars <= 0:
        return chunks
    out: list[Chunk] = []
    carry: Chunk | None = None

    def fits(a: Chunk, b: Chunk) -> bool:
        return (a.doc_name, a.page, a.section) == (b.doc_name, b.page, b.section) and len(a.text) + 1 + len(b.text) <= max_chars

    def settle() -> None:
        nonlocal carry
        if carry is None:
            return
        if out and fits(out[-1], carry):
            out[-1] = replace(out[-1], text=out[-1].text + "\n" + carry.text)
        else:
            out.append(carry)
        carry = None

    for c in chunks:
        if carry is not None:
            if fits(carry, c):
                c = replace(c, text=carry.text + "\n" + c.text)
                carry = None
            else:
                settle()
        if len(c.text) < min_chars:
            carry = c
        else:
            out.append(c)
    settle()
    next_idx: defaultdict[tuple[str, int], int] = defaultdict(int)
    renumbered = []
    for c in out:
        key = (c.doc_name, c.page)
        renumbered.append(replace(c, idx=next_idx[key]))
        next_idx[key] += 1
    return renumbered
