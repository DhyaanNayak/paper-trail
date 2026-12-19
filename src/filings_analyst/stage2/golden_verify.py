"""Programmatic checks for golden-set golds over the parsed stage 2 filings.

- ``find_value``: a reported number (an XBRL fact value) is present in a filing's own tables, in a row whose label
  matches the concept, at the scale the filing reports in. The matching row is the verbatim evidence quote and its
  element's ``page`` is the citation unit.
- ``doc_numbers`` / ``absent``: the number a question would need is nowhere in the given filings (unanswerable
  questions), at any of the usual reporting scales.

Number cells are compared exactly after dropping ``$``, thousands commas, parentheses (negative) and ``%``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal

from filings_analyst.rag.parse import Element

SCALES = (("millions", Decimal(10) ** 6), ("thousands", Decimal(10) ** 3), ("billions", Decimal(10) ** 9))
_NUM = re.compile(r"[($\-]{0,3}\s*\d[\d,]*(?:\.\d+)?\)?%?")
_UNITS = re.compile(r"\bin\s+(millions|thousands|billions)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Match:
    unit: int  # citation unit (Element.page)
    element: int  # index of the table element in the filing's element list
    row: str  # the matching table row, cells joined by " | "
    header: str  # the table's first row (column headings), same format
    scale: str  # "millions" | "thousands" | "billions" | "units"
    scale_stated: bool  # the scale word appears in the table or in the 6 elements before it, same unit
    col: int = 0  # position of the matching number among the row's number cells (0 = first, usually the current year)


def cells(md_line: str) -> list[str]:
    return [c.strip() for c in md_line.strip().strip("|").split("|")]


def norm_number(cell: str) -> str | None:
    """'$(1,234.5)' -> '1234.5'; None if the cell is not a single number. Sign is dropped (statements show outflows in
    parentheses while XBRL may tag them positive)."""
    c = cell.replace("—", "").replace("–", "").strip()
    if not c or not _NUM.fullmatch(c):
        return None
    c = re.sub(r"[()$,%\s-]", "", c)
    whole, _, frac = c.partition(".")
    whole = whole.lstrip("0") or "0"
    return f"{whole}.{frac}" if frac else whole


def tokens(value: Decimal, per_share: bool = False) -> list[tuple[str, str]]:
    """(scale name, normalised token) for every scale at which ``value`` is a whole number (or, for per-share values,
    the value itself to 2 decimals)."""
    v = abs(value)
    if per_share:
        return [("units", f"{v.quantize(Decimal('0.01'))}")]
    out = []
    for name, s in SCALES:
        q = v / s
        if q == q.to_integral_value() and q >= 1:
            out.append((name, str(int(q))))
        if name == "billions" and q >= 1:  # prose rounds to one or two decimals: "$391.0 billion"
            out += [(name, f"{q.quantize(Decimal('0.1'))}"), (name, f"{q.quantize(Decimal('0.01'))}")]
    return out


def find_value(elements: list[Element], value: Decimal, label: re.Pattern[str], per_share: bool = False,
               scales: Iterable[str] = ("millions", "thousands", "units")) -> list[Match]:
    """Every table row whose first cell matches ``label`` and that contains ``value`` at an allowed scale."""
    want = [(s, t) for s, t in tokens(value, per_share) if s in scales]
    out: list[Match] = []
    for i, e in enumerate(elements):
        if e.kind != "table":
            continue
        lines = e.text.splitlines()
        header = " | ".join(c for c in cells(lines[0]) if c) if lines else ""
        for line in lines[2:]:
            cs = cells(line)
            if not cs or not label.search(cs[0]):
                continue
            nums = [n for n in (norm_number(c) for c in cs[1:]) if n is not None]
            for scale, tok in want:
                if tok in nums:
                    row = " | ".join(c for c in cs if c)
                    out.append(Match(e.page, i, row, header, scale, _stated(elements, i, scale), nums.index(tok)))
                    break
    return out


def _stated(elements: list[Element], i: int, scale: str) -> bool:
    if scale == "units":
        return True
    t = elements[i]
    window = [t.text] + [e.text for e in elements[max(0, i - 6):i] if e.page == t.page]
    return any(m.group(1).lower() == scale for w in window for m in _UNITS.finditer(w))


def doc_numbers(elements: list[Element]) -> set[str]:
    """Every normalised number in a filing's text and tables."""
    out: set[str] = set()
    for e in elements:
        for m in _NUM.finditer(e.text):
            n = norm_number(m.group(0))
            if n:
                out.add(n)
    return out


def absent(value: Decimal, numbers: Iterable[set[str]]) -> bool:
    """True when ``value`` appears at none of the usual scales in any of the given number sets."""
    toks = {t for _, t in tokens(value)}
    return not any(toks & ns for ns in numbers)
