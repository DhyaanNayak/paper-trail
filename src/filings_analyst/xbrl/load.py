"""Parse EDGAR companyfacts JSON and upsert its facts into Postgres."""

from __future__ import annotations

import datetime
import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import psycopg

from filings_analyst.xbrl.fetch import cache_path, read_manifest

COLUMNS = ("cik", "taxonomy", "concept", "unit", "value", "start", "end", "fy", "fp", "form", "accn", "filed", "frame")
_KEY = "cik, taxonomy, concept, unit, (COALESCE(start, DATE '0001-01-01')), \"end\", accn"


@dataclass(frozen=True)
class FactRow:
    cik: int
    taxonomy: str
    concept: str
    unit: str
    value: Decimal
    start: datetime.date | None  # None: instant fact
    end: datetime.date
    fy: int | None
    fp: str | None
    form: str
    accn: str
    filed: datetime.date
    frame: str | None

    @property
    def tag(self) -> str:
        return f"{self.taxonomy}:{self.concept}"


def parse_companyfacts(raw: bytes | str) -> tuple[int, str, list[FactRow]]:
    """(cik, entity name, one FactRow per fact entry). Numbers parse as Decimal, never float."""
    data = json.loads(raw, parse_float=Decimal)
    cik = int(data["cik"])
    rows = []
    for taxonomy, concepts in data["facts"].items():
        for concept, body in concepts.items():
            for unit, entries in body["units"].items():
                for e in entries:
                    rows.append(FactRow(
                        cik, taxonomy, concept, unit, Decimal(e["val"]),
                        datetime.date.fromisoformat(e["start"]) if e.get("start") else None, datetime.date.fromisoformat(e["end"]),
                        e.get("fy"), e.get("fp"), e["form"], e["accn"], datetime.date.fromisoformat(e["filed"]), e.get("frame"),
                    ))
    return cik, data.get("entityName", ""), rows


def upsert_facts(conn: psycopg.Connection, rows: list[FactRow]) -> int:
    """Upsert on the unique key (a restated value overwrites); returns rows inserted or updated."""
    cols = ", ".join(f'"{c}"' for c in COLUMNS)
    with conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE xbrl_stage (LIKE xbrl_fact)")
        with cur.copy(f"COPY xbrl_stage ({cols}) FROM STDIN") as copy:
            for r in rows:
                copy.write_row([getattr(r, c) for c in COLUMNS])
        cur.execute(
            f"INSERT INTO xbrl_fact ({cols}) SELECT DISTINCT ON ({_KEY}) {cols} FROM xbrl_stage ORDER BY {_KEY}, filed DESC "
            f"ON CONFLICT ({_KEY}) DO UPDATE SET value = EXCLUDED.value, fy = EXCLUDED.fy, fp = EXCLUDED.fp, "
            f"form = EXCLUDED.form, filed = EXCLUDED.filed, frame = EXCLUDED.frame"
        )
        n = cur.rowcount
        cur.execute("DROP TABLE xbrl_stage")
        return n


def load_all(conn: psycopg.Connection, out_dir: Path) -> tuple[int, int, int]:
    """Load every cached file the database does not already have at that hash. Returns (loaded, skipped, rows)."""
    manifest = read_manifest(out_dir)
    loaded = skipped = total = 0
    with conn.transaction():
        for key, c in manifest["companies"].items():
            conn.execute(
                "INSERT INTO xbrl_company (cik, key, title, ticker) VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (cik) DO UPDATE SET key = EXCLUDED.key, title = EXCLUDED.title, ticker = EXCLUDED.ticker",
                (c["cik"], key, c["title"], c["ticker"]),
            )
    for cik in sorted(int(k) for k in manifest["files"]):
        raw = cache_path(out_dir, cik).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        have = conn.execute("SELECT sha256 FROM xbrl_source WHERE cik = %s", (cik,)).fetchone()
        if have and have[0] == digest:
            skipped += 1
            continue
        _, entity, rows = parse_companyfacts(raw)
        with conn.transaction():
            total += upsert_facts(conn, rows)
            conn.execute(
                "INSERT INTO xbrl_source (cik, sha256, entity_name) VALUES (%s, %s, %s) "
                "ON CONFLICT (cik) DO UPDATE SET sha256 = EXCLUDED.sha256, entity_name = EXCLUDED.entity_name, loaded_at = now()",
                (cik, digest, entity),
            )
        loaded += 1
    return loaded, skipped, total
