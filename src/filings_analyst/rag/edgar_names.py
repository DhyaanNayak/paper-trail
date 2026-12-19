"""Corpus company -> EDGAR registrant title and tickers, from SEC ``company_tickers.json``.

The file is fetched once (User-Agent from ``SEC_USER_AGENT``, never printed) into ``data/edgar`` and every
later run reads the cache. A corpus company is matched by normalised name only: an exact match on the
suffix-stripped squashed name, else a unique token-aligned prefix of an EDGAR title (at least 5 characters).
More than one candidate company, or none, means no match: nothing is guessed.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from filings_analyst import edgar
from filings_analyst.rag.query import squash_name

CACHE_PATH = edgar.DEFAULT_DIR / "company_tickers.json"
MIN_PREFIX_CHARS = 5


@dataclass(frozen=True)
class Entry:
    cik: int
    ticker: str
    title: str


def load_entries(cache: Path = CACHE_PATH) -> list[Entry]:
    """Entries from the cache; fetched (and cached) first only when the cache file is missing."""
    if not cache.exists():
        body = edgar.EdgarClient(edgar.user_agent()).get(edgar.TICKERS_URL)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(body)
    data = json.loads(cache.read_text(encoding="utf-8"))
    return [Entry(int(r["cik_str"]), r["ticker"].upper(), r["title"]) for r in data.values()]


def match_corpus(
    names: Mapping[str, Iterable[str]], entries: Iterable[Entry],
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """``names``: company key -> names to match on (metadata names, the key itself).
    Returns (company key -> EDGAR titles, upper-case ticker -> company key) for confidently matched companies.
    A ticker claimed by two companies is dropped."""
    exact: dict[str, set[int]] = {}
    prefix: dict[str, set[int]] = {}
    titles: dict[int, str] = {}
    tickers: dict[int, list[str]] = {}
    for e in entries:
        titles.setdefault(e.cik, e.title)
        tickers.setdefault(e.cik, []).append(e.ticker)
        toks = e.title.split()
        for n in range(1, len(toks) + 1):
            sq = squash_name(" ".join(toks[:n]))
            if sq:
                (exact if n == len(toks) else prefix).setdefault(sq, set()).add(e.cik)
    out_titles: dict[str, list[str]] = {}
    claimed: dict[str, set[str]] = {}
    for key, variants in names.items():
        squashed = {sq for v in variants if (sq := squash_name(v))}
        hits = _hits(exact, squashed) or _hits(prefix, {s for s in squashed if len(s) >= MIN_PREFIX_CHARS})
        if len(hits) != 1:
            continue  # no match, or several candidate companies
        ciks = next(iter(hits))
        out_titles[key] = [titles[ciks]]
        for t in tickers[ciks]:
            claimed.setdefault(t, set()).add(key)
    return out_titles, {t: next(iter(keys)) for t, keys in claimed.items() if len(keys) == 1}


def _hits(index: Mapping[str, set[int]], squashed: Iterable[str]) -> set[int]:
    return set().union(*(index.get(s, set()) for s in squashed))
