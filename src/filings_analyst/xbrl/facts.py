"""``get_fact``: one value for (company, concept, period) from the loaded XBRL facts.

Period syntax: ``FY2022`` and ``FY2022Q2`` are the company's own fiscal labels (``fy``/``fp`` as filed);
``CY2022``, ``CY2022Q2``, ``CY2022Q4I`` are calendar frames (``I`` = instant). Fiscal lookup comes first, then
the calendar frame as a fallback. Companyfacts ``fy``/``fp`` describe the *filing*, not the fact (a FY2022
10-K also carries FY2021 values tagged ``fy=2022``), so the period is anchored on the fact in the filing with
the latest period end, and every filing's value for exactly that period is then a candidate: the one in
``as_of_filing`` if given, else the latest filed (restatements).
"""

from __future__ import annotations

import datetime
import os
import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal

import psycopg

from filings_analyst.env import load_env_var
from filings_analyst.rag.query import squash_name
from filings_analyst.xbrl.concepts import tags_for
from filings_analyst.xbrl.load import COLUMNS, FactRow

FISCAL_DAYS = {"FY": (340, 380), "Q": (80, 105)}  # duration windows (52/53-week years, 13/14-week quarters)
UNIT_PREFERENCE = ("USD", "USD/shares", "shares", "pure")
_PERIOD = re.compile(r"(FY|CY)(\d{4})(?:Q([1-4])(I?))?", re.IGNORECASE)


@dataclass(frozen=True)
class Period:
    kind: str  # "FY" | "CY"
    year: int
    quarter: int | None
    instant: bool  # CY...Q4I form


def parse_period(text: str) -> Period | None:
    m = _PERIOD.fullmatch(text.strip())
    if not m:
        return None
    kind, year, quarter, instant = m[1].upper(), int(m[2]), int(m[3]) if m[3] else None, bool(m[4])
    return Period(kind, year, quarter, instant)


@dataclass(frozen=True)
class Found:
    value: Decimal
    unit: str
    start: datetime.date | None
    end: datetime.date
    fy: int | None
    fp: str | None
    form: str
    accn: str
    filed: datetime.date
    frame: str | None
    tag: str
    via: str  # "fiscal" | "frame"


@dataclass(frozen=True)
class NotFound:
    company: str | int
    concept: str
    period: str
    reason: str


def _norm_accn(accn: str) -> str:
    return accn.replace("-", "")


def _frames(p: Period) -> list[str]:
    base = f"CY{p.year}" + (f"Q{p.quarter}" if p.quarter else "")
    instant = f"CY{p.year}Q{p.quarter or 4}I"
    return [instant] if p.instant else [base, instant]


def _pick_unit(units: Iterable[str]) -> str | None:
    present = set(units)
    return next((u for u in UNIT_PREFERENCE if u in present), None)


def _anchor(rows: Sequence[FactRow], p: Period) -> tuple[FactRow | None, str]:
    """(row fixing the period's start/end/unit, reason when none). Fiscal labels first for FY, else the frame."""
    if p.kind == "FY":
        fp = f"Q{p.quarter}" if p.quarter else "FY"
        lo, hi = FISCAL_DAYS["Q" if p.quarter else "FY"]
        cand = [r for r in rows if r.fy == p.year and r.fp == fp and (r.start is None or lo <= (r.end - r.start).days + 1 <= hi)]
        unit = _pick_unit(r.unit for r in cand)
        cand = [r for r in cand if r.unit == unit]
        if cand:
            return max(cand, key=lambda r: (r.end, r.start or datetime.date.min)), "fiscal"
    frames = _frames(p)
    cand = [r for r in rows if r.frame in frames]
    unit = _pick_unit(r.unit for r in cand)
    cand = [r for r in cand if r.unit == unit]
    if cand:
        return max(cand, key=lambda r: r.filed), "frame"
    return None, "no fact for that period"


def _choose(rows: Sequence[FactRow], anchor: FactRow, as_of_filing: str | None) -> FactRow | None:
    same = [r for r in rows if (r.start, r.end, r.unit) == (anchor.start, anchor.end, anchor.unit)]
    if as_of_filing is not None:
        same = [r for r in same if _norm_accn(r.accn) == _norm_accn(as_of_filing)]
    return max(same, key=lambda r: (r.filed, r.accn), default=None)


def select_fact(rows: Sequence[FactRow], tags: Sequence[str], period: Period, as_of_filing: str | None = None) -> Found | str:
    """First tag (in order) with a fact for the period -> Found; else the reason string. ``rows`` are one company's facts."""
    reasons: list[str] = []
    for tag in tags:
        tag_rows = [r for r in rows if r.tag == tag]
        anchor, via = _anchor(tag_rows, period)
        if anchor is None:
            reasons.append(f"{tag}: {via}")
            continue
        r = _choose(tag_rows, anchor, as_of_filing)
        if r is None:
            reasons.append(f"{tag}: period exists but not in filing {as_of_filing}")
            continue
        return Found(r.value, r.unit, r.start, r.end, r.fy, r.fp, r.form, r.accn, r.filed, r.frame, tag, via)
    return "; ".join(reasons)


def match_company(companies: Iterable[tuple[int, str, str, str | None]], text: str | int) -> list[int]:
    """CIKs whose number, corpus key, ticker, squashed title or squashed key equals ``text`` (a unique match is the
    caller's check). EDGAR titles may end in a state tag (``BANK OF AMERICA CORP /DE/``), which is ignored."""
    wanted = str(text).strip()
    squashed = squash_name(wanted)
    out = []
    for cik, key, title, ticker in companies:
        names = {squash_name(re.sub(r"\s*/[A-Za-z]{2,3}/?\s*$", "", title)), re.sub(r"[^a-z0-9]", "", key.lower())}
        by_name = bool(squashed) and squashed in names
        if wanted == str(cik) or wanted.upper() in (key.upper(), (ticker or "").upper()) or by_name:
            out.append(cik)
    return out


CONNECT_TIMEOUT_S = 10
CONNECT_ATTEMPTS = 3


def connect() -> psycopg.Connection:
    """Connection from ``FA_PG_DSN`` (environment or ``.env``); fails loudly when unset."""
    load_env_var("FA_PG_DSN")
    dsn = os.environ.get("FA_PG_DSN")
    if not dsn:
        raise SystemExit("FA_PG_DSN is unset (set it in .env, see compose.yml)")
    # a short timeout plus a few retries: a WSL-forwarded Postgres can stall briefly under memory pressure,
    # and one stalled connect must not take down a paid multi-question run
    for attempt in range(CONNECT_ATTEMPTS):
        try:
            return psycopg.connect(dsn, connect_timeout=CONNECT_TIMEOUT_S)
        except psycopg.OperationalError:
            if attempt == CONNECT_ATTEMPTS - 1:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def get_fact(
    company: str | int, concept: str, period: str, as_of_filing: str | None = None, *, conn: psycopg.Connection | None = None,
) -> Found | NotFound:
    """Value for a standard concept (``revenue``) or explicit tag (``us-gaap:Revenues``) in a period; typed ``NotFound`` otherwise.
    ``as_of_filing`` is the accession number of the filing the question is about."""
    tags, p = tags_for(concept), parse_period(period)
    if tags is None:
        return NotFound(company, concept, period, "unknown concept")
    if p is None:
        return NotFound(company, concept, period, "unparseable period (use FY2022, FY2022Q2, CY2022, CY2022Q4I)")
    owns = conn is None
    conn = conn or connect()
    try:
        ciks = match_company(conn.execute("SELECT cik, key, title, ticker FROM xbrl_company").fetchall(), company)
        if len(ciks) != 1:
            return NotFound(company, concept, period, "unknown company" if not ciks else f"ambiguous company ({len(ciks)} matches)")
        cols = ", ".join(f'"{c}"' for c in COLUMNS)
        stored = conn.execute(
            f"SELECT {cols} FROM xbrl_fact WHERE cik = %s AND taxonomy || ':' || concept = ANY(%s)", (ciks[0], list(tags)),
        ).fetchall()
    finally:
        if owns:
            conn.close()
    result = select_fact([FactRow(*r) for r in stored], tags, p, as_of_filing)
    if isinstance(result, str):
        return NotFound(company, concept, period, result)
    return result
