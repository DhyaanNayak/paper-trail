"""Stage 2 corpus: parse the fetched 10-K HTML into cached elements, then chunk with the frozen week 3 chunker.

Layout under ``data/stage2`` (gitignored):

- ``docs.jsonl``: one row per parsed filing (doc_name, company key, CIK, accession, fiscal year, period end,
  sec.gov URL, source sha256, element and unit counts).
- ``elements/<doc_name>.jsonl``: ``rag.parse.Element`` rows; ``page`` is the citation unit (see ``htmlparse``).
- ``elements/<doc_name>.units.jsonl``: one ``htmlparse.Unit`` row per unit (item, first heading, size).

Doc names follow FinanceBench's pattern, ``<KEY>_<fiscal year>_10K``, so ``rag.query`` parses company, year and
form from them unchanged. The fiscal year is the filing's own ``dei:DocumentFiscalYearFocus`` (Target's year
ending 2026-01-31 is its fiscal 2025), falling back to the period-end year when the tag is missing.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, replace
from pathlib import Path

from filings_analyst import edgar
from filings_analyst.rag import chunking, corpus, parse
from filings_analyst.stage2 import filings, htmlparse
from filings_analyst.stage2.companies import BY_KEY

DOCS = "docs.jsonl"
# The frozen week 3 chunking: ``--chunker template --min-chars 300`` with the default 1500/200 windows.
CHUNKER, MIN_CHARS, SIZE, OVERLAP = "template", 300, 1500, 200


def elements_dir(out: Path) -> Path:
    return out / "elements"


def fiscal_year(cover: dict[str, str], report_date: str) -> int:
    fy = cover.get("DocumentFiscalYearFocus", "").strip()
    return int(fy) if fy.isdigit() and len(fy) == 4 else int(report_date[:4])


def doc_name(key: str, fy: int, form: str = "10-K", accession: str = "") -> str:
    """``<KEY>_<fy>_10K``; an amendment (10-K/A) adds ``_A`` and the accession's last six digits, so it never collides
    with its original and ``rag.query`` still reads company, year and form (10k) from the name."""
    if form == "10-K/A":
        return f"{key}_{fy}_10K_A{accession.replace('-', '')[-6:]}"
    return f"{key}_{fy}_10K"


def superseded_map(docs: Iterable[dict]) -> dict[str, str]:
    """accession -> accession of the 10-K/A that supersedes it. A 10-K/A that contains Item 8 (restated financial
    statements) supersedes every earlier filing of the same company (CIK) and report period; a partial amendment
    (Part III only, no Item 8) supplements the original and supersedes nothing. Derived from the doc rows on every
    build, so ``parse`` re-runs cannot lose it."""
    by_period: dict[tuple[int, str], list[dict]] = {}
    for d in docs:
        by_period.setdefault((int(d["cik"]), d["report_date"]), []).append(d)
    out: dict[str, str] = {}
    for rows in by_period.values():
        rows.sort(key=lambda d: (d["filing_date"], d["accession"]))
        full = [d for d in rows if d.get("form") == "10-K/A" and "Item 8" in d.get("items", ())]
        if not full:
            continue
        latest = full[-1]
        for d in rows:
            if (d["filing_date"], d["accession"]) < (latest["filing_date"], latest["accession"]):
                out[d["accession"]] = latest["accession"]
    return out


def parse_one(row: dict, path: Path, out: Path) -> dict:
    raw = path.read_bytes()
    cover = htmlparse.cover_facts(raw)
    fy = fiscal_year(cover, row["report_date"])
    name = doc_name(row["key"], fy, row.get("form", "10-K"), row.get("accession", ""))
    elements, units = htmlparse.parse_html(raw)
    d = elements_dir(out)
    parse.write_elements(d / f"{name}.jsonl", elements)
    (d / f"{name}.units.jsonl").write_text("".join(json.dumps(asdict(u), ensure_ascii=False) + "\n" for u in units), encoding="utf-8")
    return {
        "doc_name": name, "key": row["key"], "cik": row["cik"], "company": BY_KEY[row["key"]].name, "accession": row["accession"],
        "form": row["form"], "fiscal_year": fy, "fy_source": "dei" if cover.get("DocumentFiscalYearFocus") else "period_end",
        "report_date": row["report_date"], "filing_date": row["filing_date"], "url": edgar.Filing(
            row["cik"], row["company"], row["accession"], row["form"], row["filing_date"], row["report_date"], row["primary_doc"]).url,
        "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "elements": len(elements), "units": len(units),
        "tables": sum(e.kind == "table" for e in elements), "headings": sum(e.kind == "heading" for e in elements),
        "items": sorted({u.item for u in units if u.item}),
    }


def parse_all(out: Path, edgar_dir: Path) -> tuple[list[dict], list[tuple[str, str]]]:
    """Parse every selected filing; returns (doc rows, failures as (accession, error)). Rewrites ``docs.jsonl``."""
    rows = filings.read_selection(out)
    manifest = edgar.load_manifest(edgar_dir)
    docs: list[dict] = []
    failed: list[tuple[str, str]] = []
    for r in rows:
        m = manifest.get(r["accession"])
        path = Path(m["path"]) if m else edgar.local_path(edgar_dir, filings.as_filing(r))
        try:
            if not path.exists():
                raise FileNotFoundError(f"not fetched: {path}")
            docs.append(parse_one(r, path, out))
        except Exception as e:  # noqa: BLE001 - one bad filing is reported, not fatal
            failed.append((r["accession"], f"{type(e).__name__}: {e}"))
    names = [d["doc_name"] for d in docs]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise SystemExit(f"duplicate doc names (two filings with one fiscal year): {dupes}")
    tmp = out / (DOCS + ".part")
    tmp.write_text("".join(json.dumps(d) + "\n" for d in docs), encoding="utf-8")
    tmp.replace(out / DOCS)
    return docs, failed


def read_docs(out: Path) -> list[dict]:
    p = out / DOCS
    if not p.exists():
        raise SystemExit(f"no {p}: run `python -m filings_analyst.stage2 parse` first")
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_elements(out: Path, name: str) -> list[parse.Element]:
    return parse.read_elements(elements_dir(out) / f"{name}.jsonl")


def load_units(out: Path, name: str) -> list[htmlparse.Unit]:
    p = elements_dir(out) / f"{name}.units.jsonl"
    return [htmlparse.Unit(**json.loads(line)) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def doc_chunks(doc: dict, elements: list[parse.Element]) -> list[corpus.Chunk]:
    """The frozen chunker over one filing: template context ``company | FYyear | 10-K | Item > heading``."""
    meta = chunking.template_meta(doc["company"], doc["fiscal_year"], "10k")
    chunks = chunking.chunk_elements(doc["doc_name"], elements, CHUNKER, meta, SIZE, OVERLAP)
    return chunking.merge_small_chunks(chunks, MIN_CHARS)


def build_chunks(out: Path) -> list[corpus.Chunk]:
    """Chunks of every parsed filing; a filing superseded by a 10-K/A (``superseded_map``) keeps its chunks, marked
    ``superseded_by`` so retrieval excludes them by default (``rag.access``)."""
    chunks: list[corpus.Chunk] = []
    docs = read_docs(out)
    sup = superseded_map(docs)
    for d in sorted(docs, key=lambda d: d["doc_name"]):
        doc_chunks_ = doc_chunks(d, load_elements(out, d["doc_name"]))
        if d["accession"] in sup:
            doc_chunks_ = [replace(c, superseded_by=sup[d["accession"]]) for c in doc_chunks_]
        chunks.extend(doc_chunks_)
    return chunks
