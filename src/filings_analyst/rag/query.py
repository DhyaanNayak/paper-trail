"""Rule-based query parsing: which companies and fiscal years a question names.

Company matching is generic normalisation only (no per-company table): doc_name keys and question
text are lowercased, "&"/"and" and punctuation dropped, and compared with spaces removed on
word-aligned token spans, so ``JOHNSON_JOHNSON`` matches "Johnson & Johnson". Extra names (document
metadata, EDGAR registrant titles) are normalised the same way, with legal suffixes stripped; tickers
match only as standalone upper-case tokens outside a generic common-word list.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

_DOC_YEAR = re.compile(r"_(\d{4})")
_FY_YEAR = re.compile(r"\bFY\s?(\d{4}|\d{2})(?![\d%])", re.IGNORECASE)
# Bare 1990-2039: not after $, digit, comma or period-digit; not before %, ",<digit>" or a quantity word.
_BARE_YEAR = re.compile(
    r"(?<![$\d,.])((?:199\d|20[0-3]\d))(?![\d%])(?!,\d)(?!\s+(?:shares|million|billion|thousand|units|employees|stores)\b)",
    re.IGNORECASE,
)
_TOKEN = re.compile(r"[A-Za-z0-9]+")
_GAP = re.compile(r"[\s\-&]*(?:and[\s\-&]*)?")
_QUANTITY_WORDS = {"m", "million", "billion", "bn"}
_MAX_SPAN = 4  # tokens joined when matching a squashed name
_LEGAL_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "holdings", "holding",
    "group", "llc", "lp", "the",
}
# Generic English words, state codes and finance acronyms that must never read as a ticker.
_NOT_TICKERS = frozenset("""
A AM AN AND ARE AS AT BE BY DO FOR GO HAS HE IF IN IS IT ITS ME MY NO NOT OF ON ONE OR OUR SO TO UP US WE ALL ANY CAN
DID GET HAD HOW NEW NOW OLD OUT SEE THE TWO WAS WHO WHY YES YOU FROM HAVE INTO THAT THEM THEN THIS WERE WHAT WHEN WILL
WITH ABOUT AFTER OVER SUCH THAN BOTH EACH MORE MOST SOME ONLY HERE WELL BACK LIKE JUST LOW HIGH BEST GOOD FREE FAST
FY Q1 Q2 Q3 Q4 CEO CFO COO CTO EPS GAAP ROE ROA ROIC SEC IPO ETF USD EUR GBP EBIT EBITDA COGS PPE SGA SG R D RD
CAPEX OPEX YOY QOQ TTM LTM NA NM PE EV IR IT AI API US USA UK EU UN FASB IFRS AR AP FCF DCF WACC ESG LLC INC CORP LTD
AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI
SC SD TN TX UT VT VA WA WV WI WY DC PDF PR
""".split())
_FORM_CUES = (  # (doc type, pattern): a cue present in the question names a filing form
    ("10k", re.compile(r"\b10[\s-]?K\b|\bannual\s+(?:report|filing)s?\b", re.IGNORECASE)),
    ("10q", re.compile(r"\b10[\s-]?Q\b|\bquarterly\s+(?:report|filing)s?\b", re.IGNORECASE)),
    ("8k", re.compile(r"\b8[\s-]?K\b", re.IGNORECASE)),
    ("earnings", re.compile(r"\bearnings\s+(?:release|call|report|press|transcript)s?\b", re.IGNORECASE)),
)
_DOC_TYPE = re.compile(r"_(10K|10Q|8K|EARNINGS|annualreport)(?:_|$)", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedQuery:
    companies: tuple[str, ...]
    years: tuple[int, ...]
    doc_types: tuple[str, ...] = ()  # form cues in the question ("10k", "10q", "8k", "earnings"); () = none


def company_key(doc_name: str) -> str:
    """Doc_name prefix before the first ``_<year>`` token, upper-cased: ``3M_2018_10K`` -> ``3M``."""
    m = _DOC_YEAR.search(doc_name)
    return (doc_name[: m.start()] if m else doc_name).upper()


def doc_year(doc_name: str) -> int | None:
    m = _DOC_YEAR.search(doc_name)
    return int(m.group(1)) if m else None


def doc_type(doc_name: str) -> str | None:
    """Filing form from the doc_name suffix: ``AMD_2022_annualreport`` -> ``10k``; None if unrecognised."""
    m = _DOC_TYPE.search(doc_name)
    if m is None:
        return None
    t = m.group(1).lower()
    return "10k" if t == "annualreport" else t


def squash_name(name: str) -> str:
    """Lowercase, "&"/"and"/punctuation dropped, spaces removed, with leading "the" and trailing legal suffixes
    stripped: ``The Coca-Cola Company`` -> ``cocacola``. Empty when nothing is left."""
    toks = [t for t in re.findall(r"[a-z0-9]+", name.lower()) if t != "and"]
    while toks and toks[0] == "the":
        toks.pop(0)
    while toks and toks[-1] in _LEGAL_SUFFIXES:
        toks.pop()
    return "".join(toks)


def company_aliases(doc_names: Iterable[str], extra_names: Mapping[str, Iterable[str]] | None = None) -> dict[str, str]:
    """Squashed lowercase key (letters and digits only) -> company key, for every company in ``doc_names``.
    ``extra_names`` (company key -> names, e.g. metadata or EDGAR titles) adds each name as written and
    suffix-stripped; an alias already owned by another company is left alone (doc_name aliases win)."""
    keys = {company_key(n) for n in doc_names}
    aliases = {re.sub(r"[^a-z0-9]", "", key.lower()): key for key in keys}
    for key, names in (extra_names or {}).items():
        if key not in keys:
            continue
        for name in names:
            for alias in (re.sub(r"[^a-z0-9]", "", name.lower()), squash_name(name)):
                if alias:
                    aliases.setdefault(alias, key)
    return aliases


def _ticker_matches(question: str, tickers: Mapping[str, str]) -> set[str]:
    """Company keys whose ticker appears as a standalone upper-case token (length >= 2, not a common word)."""
    found = set()
    for m in _TOKEN.finditer(question):
        t = m.group()
        key = tickers.get(t)
        if key is None or len(t) < 2 or t in _NOT_TICKERS:
            continue
        if question[max(0, m.start() - 1): m.start()] == "-" or question[m.end(): m.end() + 1] == "-":
            continue  # a hyphenated fragment ("10-K", "AMD-based") is not a standalone ticker
        found.add(key)
    return found


def _name_matches(question: str, aliases: dict[str, str]) -> set[str]:
    toks = [m for m in _TOKEN.finditer(question) if m.group().lower() != "and"]
    found: set[str] = set()
    for i, first in enumerate(toks):
        before = question[max(0, first.start() - 2): first.start()]
        if before[-1:] == "$" or before[-1:].isdigit() or re.search(r"\d[.,]$", before):
            continue  # "$3M", "1.3M": an amount, not a name
        joined = ""
        for j in range(i, min(i + _MAX_SPAN, len(toks))):
            if j > i and not _GAP.fullmatch(question[toks[j - 1].end(): toks[j].start()]):
                break
            joined += toks[j].group().lower()
            key = aliases.get(joined)
            if key is None:
                continue
            # a single word must be capitalised (or start with a digit): "Block" yes, "building block" no
            if j == i and not (first.group()[0].isupper() or first.group()[0].isdigit()):
                continue
            nxt = toks[j + 1].group().lower() if j + 1 < len(toks) else ""
            if nxt in _QUANTITY_WORDS:
                continue  # "3M million"
            found.add(key)
    return found


def parse(question: str, aliases: dict[str, str], tickers: Mapping[str, str] | None = None) -> ParsedQuery:
    years: set[int] = set()
    for m in _FY_YEAR.finditer(question):
        y = m.group(1)
        years.add(int(y) if len(y) == 4 else 2000 + int(y))
    years.update(int(m.group(1)) for m in _BARE_YEAR.finditer(question))
    companies = _name_matches(question, aliases) | _ticker_matches(question, tickers or {})
    types = tuple(t for t, pat in _FORM_CUES if pat.search(question))
    return ParsedQuery(tuple(sorted(companies)), tuple(sorted(years)), types)
