"""Stage 2 filing selection: the five most recent original 10-Ks per company, recorded in ``data/stage2/filings.jsonl``."""

from __future__ import annotations

import datetime
import json
from dataclasses import asdict
from pathlib import Path

from filings_analyst import edgar
from filings_analyst.stage2.companies import COMPANIES, FORM, YEARS

DEFAULT_DIR = Path("data/stage2")
SELECTION = "filings.jsonl"


def selection_path(out: Path) -> Path:
    return out / SELECTION


def select_all(client: edgar.EdgarClient, today: datetime.date | None = None) -> list[dict]:
    """One row per selected filing: the company key plus the ``edgar.Filing`` fields. Reads older submission pages
    back to ``YEARS + 2`` years ago so heavy filers still yield five 10-Ks."""
    today = today or datetime.date.today()
    since = today.replace(year=today.year - YEARS - 2).isoformat()
    rows = []
    for c in COMPANIES:
        picked = edgar.latest_annual(edgar.list_filings_all(client, c.cik, since), YEARS, FORM)
        if len(picked) < YEARS:
            print(f"{c.key}: only {len(picked)} {FORM} filings found")
        rows += [{"key": c.key, **asdict(f)} for f in picked]
    return rows


def write_selection(out: Path, rows: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tmp = selection_path(out).with_suffix(".part")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(selection_path(out))


def read_selection(out: Path) -> list[dict]:
    p = selection_path(out)
    if not p.exists():
        raise SystemExit(f"no {p}: run `python -m filings_analyst.stage2 select` first")
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def as_filing(row: dict) -> edgar.Filing:
    return edgar.Filing(**{k: row[k] for k in ("cik", "company", "accession", "form", "filing_date", "report_date", "primary_doc")})
