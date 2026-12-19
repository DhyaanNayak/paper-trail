"""Recall strategies over a scored candidate list (pure: hits in, hits out). All are opt-in; the frozen config uses none.

- Page aggregation: score each page from its chunks' scores (max, sum of the top m, reciprocal rank) and order pages.
- Page selection: emit the best chunk(s) of each page in page order, so ``k`` units cover more distinct pages.
- Page diversification: keep the hit order but allow at most ``n`` chunks per page (skipped hits refill the tail).
- Neighbour pages: pages +/- 1 of the top pages, to add to a candidate pool (multi-page golds are often adjacent).
- Query decomposition: rule-based sub-queries (statement name, metric phrase, fiscal year) for multi-query fusion.
- Statement routing: which primary financial statement a metric question needs, and whether a page is that statement.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

import numpy as np

from filings_analyst.rag.corpus import Chunk

PageKey = tuple[str, int]
Hit = tuple[Chunk, float]
AGGREGATIONS = ("max", "sum", "rrf")
RRF_K = 60


def top_masked(scores: np.ndarray, mask: np.ndarray, chunks: Sequence[Chunk], n: int) -> list[int]:
    """Top ``n`` chunk rows among ``mask`` by score; ties by chunk id (``retrieve.search`` order, no access scope)."""
    cand = np.flatnonzero(mask)
    if len(cand) == 0 or n <= 0:
        return []
    n = min(n, len(cand))
    sub = scores[cand]
    kth = np.partition(sub, len(sub) - n)[len(sub) - n]
    pool = cand[sub >= kth]
    return sorted(pool.tolist(), key=lambda i: (-float(scores[i]), chunks[i].id))[:n]


def page_of(c: Chunk) -> PageKey:
    return (c.doc_name, c.page)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def page_scores(
    hits: Sequence[Hit], method: Literal["max", "sum", "rrf"] = "max", m: int = 2, rrf_k: int = RRF_K,
) -> list[tuple[PageKey, float]]:
    """Pages of ``hits`` (assumed in rank order) with an aggregated score, best first; ties keep first appearance.
    ``max``: best chunk score. ``sum``: sum of the page's top ``m`` chunk scores (pass non-negative scores, e.g. a
    cross-encoder's sigmoid). ``rrf``: sum of 1/(rrf_k + rank) over the page's chunk ranks."""
    if method not in AGGREGATIONS:
        raise ValueError(f"method must be one of {AGGREGATIONS}, got {method!r}")
    per_page: dict[PageKey, list[float]] = {}
    for rank, (c, s) in enumerate(hits, 1):
        per_page.setdefault(page_of(c), []).append(1.0 / (rrf_k + rank) if method == "rrf" else s)
    agg: dict[PageKey, float] = {}
    for page, vals in per_page.items():
        if method == "max":
            agg[page] = max(vals)
        elif method == "sum":
            agg[page] = sum(sorted(vals, reverse=True)[:m])
        else:
            agg[page] = sum(vals)
    first = {p: i for i, p in enumerate(per_page)}
    return sorted(agg.items(), key=lambda kv: (-kv[1], first[kv[0]]))


def select_by_page(hits: Sequence[Hit], k: int, page_order: Sequence[PageKey] | None = None, per_page: int = 1) -> list[Hit]:
    """Up to ``k`` hits: the best ``per_page`` hits of each page (hit order within a page), pages in ``page_order``
    (default: order of first appearance). Pages absent from ``hits`` are skipped."""
    by_page: dict[PageKey, list[Hit]] = defaultdict(list)
    for h in hits:
        by_page[page_of(h[0])].append(h)
    order = page_order if page_order is not None else list(by_page)
    out: list[Hit] = []
    for p in order:
        for h in by_page.get(p, [])[:per_page]:
            if len(out) == k:
                return out
            out.append(h)
    return out


def diversify(hits: Sequence[Hit], k: int, max_per_page: int = 1) -> list[Hit]:
    """First ``k`` hits allowing at most ``max_per_page`` per page; if that leaves fewer than ``k``, the skipped hits
    fill the remainder in their original order."""
    count: dict[PageKey, int] = defaultdict(int)
    out: list[Hit] = []
    skipped: list[Hit] = []
    for h in hits:
        p = page_of(h[0])
        if count[p] < max_per_page:
            count[p] += 1
            out.append(h)
            if len(out) == k:
                return out
        else:
            skipped.append(h)
    return out + skipped[: k - len(out)]


def neighbour_pages(pages: Iterable[PageKey], offsets: Sequence[int] = (-1, 1)) -> list[PageKey]:
    """Pages at ``offsets`` from each of ``pages`` (in order, deduplicated, excluding ``pages`` themselves and
    negative page numbers)."""
    pages = list(pages)
    have = set(pages)
    out: dict[PageKey, None] = {}
    for doc, n in pages:
        for o in offsets:
            q = (doc, n + o)
            if q[1] >= 0 and q not in have:
                out.setdefault(q, None)
    return list(out)


# ---- query side --------------------------------------------------------------------------------------------------

STATEMENTS = ("cash_flow", "income", "balance")
STATEMENT_QUERY = {
    "cash_flow": "consolidated statements of cash flows",
    "income": "consolidated statements of income operations",
    "balance": "consolidated balance sheets",
}
# Generic accounting vocabulary -> primary statement holding the line item. Order matters only for ties.
_METRIC_STATEMENT: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cash_flow", re.compile(
        r"\bcapex\b|capital\s+expenditure|purchases?\s+of\s+property|cash\s+(?:flows?\s+)?from\s+operat|operating\s+cash\s+flow"
        r"|free\s+cash\s+flow|cash\s+flow|dividends?\s+paid|repurchase|buyback|depreciation\s+and\s+amortization|\bd&a\b",
        re.IGNORECASE)),
    ("income", re.compile(
        r"revenue|net\s+sales|\bsales\b|net\s+income|net\s+earnings|net\s+loss|cost\s+of\s+(?:goods|sales|revenue)|\bcogs\b"
        r"|gross\s+(?:margin|profit)|operating\s+(?:income|margin|profit)|\bebitda?\b|interest\s+expense|\beps\b"
        r"|earnings\s+per\s+share|sg&a|selling,?\s+general|research\s+and\s+development|r&d|income\s+tax|effective\s+tax",
        re.IGNORECASE)),
    ("balance", re.compile(
        r"total\s+assets|total\s+liabilities|current\s+assets|current\s+liabilities|inventor|receivable|payable"
        r"|shareholders.?\s+equity|stockholders.?\s+equity|total\s+equity|total\s+debt|long[-\s]term\s+debt|working\s+capital"
        r"|current\s+ratio|quick\s+ratio|cash\s+and\s+(?:cash\s+)?equivalents|pp&e|property,?\s+plant|goodwill|balance\s+sheet",
        re.IGNORECASE)),
)
_STATEMENT_NAME = {
    "cash_flow": re.compile(r"statements?\s+of\s+(?:consolidated\s+)?cash\s+flows?", re.IGNORECASE),
    "income": re.compile(
        r"statements?\s+of\s+(?:consolidated\s+)?(?:income|operations|earnings|comprehensive\s+income)\b"
        r"|income\s+statements?", re.IGNORECASE),
    "balance": re.compile(r"balance\s+sheets?|statements?\s+of\s+(?:consolidated\s+)?financial\s+position", re.IGNORECASE),
}
_YEAR = re.compile(r"\b(?:FY\s?)?((?:19|20)\d{2})\b", re.IGNORECASE)
_LEAD = re.compile(
    r"^\s*(?:what|how\s+much|how\s+many|which|is|was|were|does|did|do|according\s+to|based\s+on|using|by|in)\b.*?\b"
    r"(?:is|was|were|the)\s+", re.IGNORECASE)


def statements_for(question: str) -> list[str]:
    """Primary statements whose line items the question names (by generic accounting vocabulary), in STATEMENTS
    order; an explicit statement name ("balance sheet") counts too."""
    found = {s for s, pat in _METRIC_STATEMENT if pat.search(question)}
    found |= {s for s, pat in _STATEMENT_NAME.items() if pat.search(question)}
    return [s for s in STATEMENTS if s in found]


def statement_of_page(texts: Iterable[str], head_chars: int = 400) -> str | None:
    """The primary statement a page *is* (its title near the top of the page text), else None. ``texts`` are the
    page's chunk texts in reading order. A mention deeper in the page ("see the statements of cash flows") is not
    a title."""
    head = " ".join(texts)[:head_chars]
    for s in STATEMENTS:
        if _STATEMENT_NAME[s].search(head):
            return s
    return None


def decompose(question: str) -> list[str]:
    """Rule-based sub-queries for multi-query retrieval (the question itself is not included): one per routed
    statement ("consolidated statements of cash flows FY2019") and the question's metric phrase with its years."""
    years = sorted({m.group(1) for m in _YEAR.finditer(question)})
    year_txt = " ".join(f"FY{y}" for y in years)
    subs = [" ".join(p for p in (STATEMENT_QUERY[s], year_txt) if p) for s in statements_for(question)]
    metric = _metric_phrase(question)
    if metric:
        subs.append(" ".join(p for p in (metric, year_txt) if p))
    return list(dict.fromkeys(s for s in subs if s and s.lower() != question.lower()))


def _metric_phrase(question: str) -> str:
    """The first sentence's clause after the leading interrogative ("What is the FY2019 capex for X?" -> "capex for
    X"), with years and trailing punctuation dropped; empty if nothing shorter than the question remains."""
    first = re.split(r"(?<=[?.])\s", question.strip(), maxsplit=1)[0]
    rest = _LEAD.sub("", first, count=1)
    rest = _YEAR.sub("", rest)
    rest = re.sub(r"\s+", " ", rest).strip(" ?.,:;")
    rest = re.sub(r"^(?:the|a|an)\s+", "", rest, flags=re.IGNORECASE)
    return rest if rest and len(rest) < len(question) else ""


def fuse_rankings(rankings: Sequence[Sequence[int]], k: int = RRF_K, weights: Sequence[float] | None = None) -> list[int]:
    """Reciprocal-rank fusion of index rankings; ties by smaller index."""
    scores: dict[int, float] = {}
    for ranking, w in zip(rankings, weights or [1.0] * len(rankings), strict=False):
        for rank, i in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0.0) + w / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


def pages_text(chunks_by_page: Mapping[PageKey, Sequence[Chunk]], pages: Iterable[PageKey]) -> list[str]:
    """Each page's chunk texts joined in idx order (for "send whole pages" token counts)."""
    return ["\n".join(c.text for c in sorted(chunks_by_page.get(p, ()), key=lambda c: c.idx)) for p in pages]


# ---- company names -----------------------------------------------------------------------------------------------

_NAME_DROP = {"the", "of", "inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "llc",
              "lp", "holdings", "holding", "group"}


def initialisms(names: Mapping[str, Iterable[str]], reserved: Iterable[str] = ()) -> dict[str, str]:
    """Initialism aliases (ticker-style: matched as a standalone, case-sensitive token) for multi-word company names:
    "Johnson & Johnson" -> "JJ" and "JnJ" ("&"/"and" read as "n"). Generic, not a nickname table. An initialism that
    two companies share, or that is in ``reserved`` (case-insensitive; e.g. the EDGAR tickers of companies outside the
    corpus), is dropped."""
    owners: dict[str, set[str]] = defaultdict(set)
    for key, ns in names.items():
        for name in ns:
            toks = re.findall(r"[A-Za-z0-9]+|&", name)
            words: list[str] = []
            for t in toks:
                low = t.lower()
                if t == "&" or low == "and":
                    words.append("n")
                elif low not in _NAME_DROP:
                    words.append(t[0].upper())
            while words and words[-1] == "n":
                words.pop()
            letters = [w for w in words if w != "n"]
            if len(letters) < 2:
                continue
            owners["".join(letters)].add(key)
            if "n" in words:
                owners["".join(words)].add(key)
    reserved = {r.upper() for r in reserved}
    return {a: next(iter(ks)) for a, ks in owners.items() if len(ks) == 1 and a.upper() not in reserved and len(a) >= 2}
