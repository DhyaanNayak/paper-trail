"""Stage 2 companyfacts: fetch for the 40 companies, and report which mapped concepts resolve per company and year."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from filings_analyst import edgar
from filings_analyst.rag import edgar_names
from filings_analyst.stage2.companies import COMPANIES
from filings_analyst.xbrl import fetch
from filings_analyst.xbrl.concepts import CONCEPTS
from filings_analyst.xbrl.facts import Found, get_fact

# Concepts a company of this kind does not report by construction; counted separately, not as map gaps.
NOT_APPLICABLE = {
    "Financials": {"cogs", "gross_profit", "inventory", "current_assets", "current_liabilities", "accounts_payable", "rnd"},
}


def fetch_companyfacts(client: edgar.EdgarClient, out_dir) -> dict:
    """``xbrl.fetch.fetch_all`` for the stage 2 companies; keeps the manifest's FinanceBench ``unmatched`` list."""
    # EDGAR title for the name, but the primary ticker from the company list: a CIK with several share classes
    # (GOOG/GOOGL) or preferred listings appears once per ticker in company_tickers.json, and the last one would win.
    titles = {e.cik: e.title for e in edgar_names.load_entries()}
    matched = {c.key: edgar_names.Entry(c.cik, c.ticker, titles.get(c.cik, c.name)) for c in COMPANIES}
    prior = fetch.read_manifest(out_dir)
    return fetch.fetch_all(client, matched, prior.get("unmatched", []), out_dir)


def coverage(conn, docs: Iterable[dict], concepts: Iterable[str] = tuple(CONCEPTS)) -> dict:
    """{(key, concept): [fiscal years resolved]} plus totals, over every (filing, concept) pair.
    Each lookup is ``get_fact(cik, concept, FY<year>, as_of_filing=<that filing's accession>)``."""
    concepts = list(concepts)
    hits: dict[tuple[str, str], list[int]] = {}
    misses: dict[tuple[str, str], list[int]] = {}
    sectors = {c.key: c.sector for c in COMPANIES}
    for d in sorted(docs, key=lambda d: (d["key"], d["fiscal_year"])):
        for concept in concepts:
            r = get_fact(d["cik"], concept, f"FY{d['fiscal_year']}", d["accession"], conn=conn)
            (hits if isinstance(r, Found) else misses).setdefault((d["key"], concept), []).append(d["fiscal_year"])
    return {"hits": hits, "misses": misses, "concepts": concepts, "sectors": sectors}


def format_report(report: dict) -> str:
    hits, misses, concepts, sectors = report["hits"], report["misses"], report["concepts"], report["sectors"]
    keys = sorted({k for k, _ in (*hits, *misses)})
    lines = [f"{'company':<18} resolved/applicable filing-concepts; concepts missing in every year"]
    per_concept: Counter = Counter()
    per_concept_na: Counter = Counter()
    total = got = 0
    for key in keys:
        na = NOT_APPLICABLE.get(sectors.get(key, ""), set())
        k_total = k_got = 0
        never = []
        for c in concepts:
            h, m = len(hits.get((key, c), [])), len(misses.get((key, c), []))
            if c in na:
                per_concept_na[c] += 1
                continue
            k_total += h + m
            k_got += h
            if h:
                per_concept[c] += 1
            if not h and m:
                never.append(c)
        total += k_total
        got += k_got
        lines.append(f"{key:<18} {k_got}/{k_total} ({k_got / max(1, k_total):.0%}); never: {', '.join(never) or '-'}")
    lines.append(f"ALL {got}/{total} ({got / max(1, total):.1%}) filing-concept lookups resolve (not-applicable excluded)")
    lines.append("companies resolving each concept in at least one year: " + ", ".join(
        f"{c} {per_concept[c]}/{len(keys) - per_concept_na[c]}" for c in concepts))
    return "\n".join(lines)
