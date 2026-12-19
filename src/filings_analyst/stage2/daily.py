"""Daily ingest (freshness): read EDGAR's daily index, ingest new 10-K and 10-K/A filings of the stage 2 companies.

One run, for each business day from the day after the last one processed (``data/stage2/daily-state.json``) up to
``until`` (default today):

1. read ``daily-index/<year>/QTR<q>/master.<yyyymmdd>.idx`` (one request a day; a missing index, i.e. a holiday or a
   day not yet published, is skipped);
2. keep rows whose CIK is a stage 2 company and whose form is 10-K or 10-K/A, and drop accessions already selected;
3. resolve each new accession through the company's submissions JSON (primary document, report period); an accession
   not listed there yet stays ``pending`` in the state file and is retried on the next run;
4. download it with ``edgar.fetch`` (content-hashed manifest: a file already held with a matching sha256 is not
   fetched again) and parse it with the stage 2 parser; a filing whose bytes hash like an already parsed one is
   recorded as a duplicate, not parsed twice;
5. append it to ``filings.jsonl`` and ``docs.jsonl``.

Amendments: ``stage2.corpus.superseded_map`` decides, from the doc rows, which filings a 10-K/A supersedes (one that
restates Item 8 supersedes the original of the same period; a Part III-only amendment supplements it). The superseded
filing's chunks stay in the index, marked, and retrieval leaves them out unless asked (``--include-superseded``).
Embedding after an ingest re-embeds only the new chunks (``rag.embed_cache``). Scheduling is left to the OS; see
``docs/production-controls.md`` for the Task Scheduler and cron lines.
"""

from __future__ import annotations

import datetime
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from filings_analyst import edgar
from filings_analyst.stage2 import corpus, filings
from filings_analyst.stage2.companies import BY_CIK

MASTER_URL = "https://www.sec.gov/Archives/edgar/daily-index/{y}/QTR{q}/master.{ymd}.idx"
FORMS = ("10-K", "10-K/A")
STATE = "daily-state.json"
MAX_DAYS = 31  # a longer gap needs an explicit --since (a backfill is a decision, not an accident)
NO_INDEX = (403, 404)  # EDGAR answers a missing daily index with 403 or 404


@dataclass(frozen=True)
class IndexRow:
    cik: int
    company: str
    form: str
    date_filed: str  # ISO
    filename: str

    @property
    def accession(self) -> str:
        return Path(self.filename).stem


def master_url(day: datetime.date) -> str:
    return MASTER_URL.format(y=day.year, q=(day.month - 1) // 3 + 1, ymd=day.strftime("%Y%m%d"))


def parse_master(text: str) -> list[IndexRow]:
    """Rows of a ``master.idx`` (``CIK|Company Name|Form Type|Date Filed|Filename`` after a dashed rule)."""
    lines = text.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith("-----")) + 1
    except StopIteration:
        raise ValueError("master index without the dashed header rule") from None
    out = []
    for line in lines[start:]:
        parts = line.split("|")
        if len(parts) != 5 or not parts[0].strip().isdigit():
            continue
        cik, name, form, date, fname = (p.strip() for p in parts)
        if len(date) == 8 and date.isdigit():
            date = f"{date[:4]}-{date[4:6]}-{date[6:]}"
        out.append(IndexRow(int(cik), name, form, date, fname))
    return out


def business_days(start: datetime.date, end: datetime.date) -> list[datetime.date]:
    days, d = [], start
    while d <= end:
        if d.weekday() < 5:
            days.append(d)
        d += datetime.timedelta(days=1)
    return days


def fetch_index(client: edgar.EdgarClient, day: datetime.date) -> list[IndexRow] | None:
    """The day's master index rows, or None when EDGAR has no index for that day."""
    try:
        body = client.get(master_url(day))
    except RuntimeError as e:
        if any(f"EDGAR {s} " in str(e) for s in NO_INDEX):
            return None
        raise
    return parse_master(body.decode("latin-1"))


@dataclass
class State:
    last_date: str | None = None
    pending: list[dict] = field(default_factory=list)  # IndexRow dicts not yet in the submissions JSON


def read_state(out: Path) -> State:
    p = out / STATE
    if not p.exists():
        return State()
    d = json.loads(p.read_text(encoding="utf-8"))
    return State(d.get("last_date"), d.get("pending", []))


def write_state(out: Path, state: State) -> None:
    tmp = out / (STATE + ".part")
    tmp.write_text(json.dumps(asdict(state), indent=1) + "\n", encoding="utf-8")
    tmp.replace(out / STATE)


def _append_docs(out: Path, rows: list[dict]) -> None:
    existing = (out / corpus.DOCS).read_text(encoding="utf-8") if (out / corpus.DOCS).exists() else ""
    tmp = out / (corpus.DOCS + ".part")
    tmp.write_text(existing + "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(out / corpus.DOCS)


def ingest(
    client: edgar.EdgarClient, out: Path = filings.DEFAULT_DIR, edgar_dir: Path = edgar.DEFAULT_DIR,
    until: datetime.date | None = None, since: datetime.date | None = None, max_days: int = MAX_DAYS, dry_run: bool = False,
) -> dict:
    """One daily-ingest run (see the module docstring). Returns a report dict; ``dry_run`` reads the index only."""
    until = until or datetime.date.today()
    state = read_state(out)
    if since is None:
        since = (datetime.date.fromisoformat(state.last_date) + datetime.timedelta(days=1)) if state.last_date else until
    days = business_days(since, until)
    if len(days) > max_days:
        raise SystemExit(f"{len(days)} business days since {since} exceeds --max-days {max_days}: pass --since or raise --max-days")
    selection = filings.read_selection(out)
    docs = corpus.read_docs(out) if (out / corpus.DOCS).exists() else []
    known = {r["accession"] for r in selection} | {d["accession"] for d in docs}
    hashes = {d["sha256"]: d["doc_name"] for d in docs}
    report: dict = {"days": [], "matched": [], "ingested": [], "duplicates": [], "pending": [], "failed": [], "no_index": []}
    queue = [IndexRow(**p) for p in state.pending if p["filename"] and Path(p["filename"]).stem not in known]
    for day in days:
        rows = fetch_index(client, day)
        report["days"].append(day.isoformat())
        if rows is None:
            report["no_index"].append(day.isoformat())
            continue
        queue += [r for r in rows if r.form in FORMS and r.cik in BY_CIK and r.accession not in known]
    queue = list({r.accession: r for r in queue}.values())
    report["matched"] = [f"{BY_CIK[r.cik].key} {r.form} {r.accession} filed {r.date_filed}" for r in queue]
    if dry_run:
        return report
    still_pending: list[dict] = []
    listings: dict[int, dict[str, edgar.Filing]] = {}
    new_sel, new_docs = [], []
    for r in queue:
        if r.cik not in listings:
            try:
                listings[r.cik] = {f.accession: f for f in edgar.list_filings(client, r.cik)}
            except (RuntimeError, ValueError, KeyError) as e:  # submissions unreachable: retry the accession next run
                listings[r.cik] = {}
                report["failed"].append(f"submissions for CIK {r.cik}: {type(e).__name__}: {e}")
        f = listings[r.cik].get(r.accession)
        if f is None or not f.primary_doc:
            still_pending.append(asdict(r))
            report["pending"].append(r.accession)
            continue
        sel = {"key": BY_CIK[r.cik].key, **asdict(f)}
        try:
            edgar.fetch(client, [f], edgar_dir)
            path = Path(edgar.load_manifest(edgar_dir)[f.accession]["path"])
            raw_sha = edgar.load_manifest(edgar_dir)[f.accession]["sha256"]
            if raw_sha in hashes:
                report["duplicates"].append(f"{f.accession} = {hashes[raw_sha]}")
                new_sel.append(sel)  # selected (so it is not matched again) but not parsed twice
                continue
            doc = corpus.parse_one(sel, path, out)
        except Exception as e:  # noqa: BLE001 - one bad filing is reported, the rest of the day proceeds
            report["failed"].append(f"{f.accession}: {type(e).__name__}: {e}")
            still_pending.append(asdict(r))
            continue
        if doc["doc_name"] in {d["doc_name"] for d in docs + new_docs}:
            report["failed"].append(f"{f.accession}: doc name {doc['doc_name']} already used")
            continue
        hashes[doc["sha256"]] = doc["doc_name"]
        new_sel.append(sel)
        new_docs.append(doc)
        report["ingested"].append(f"{doc['doc_name']} ({f.form}, {f.accession})")
    if new_sel:
        filings.write_selection(out, selection + new_sel)
    if new_docs:
        _append_docs(out, new_docs)
    sup = corpus.superseded_map(docs + new_docs)
    report["superseded"] = {a: b for a, b in sup.items() if b in {d["accession"] for d in new_docs}}
    write_state(out, State(next_last_date(days, report["no_index"], state.last_date), still_pending))
    return report


def next_last_date(days: list[datetime.date], no_index: list[str], previous: str | None) -> str | None:
    """The last day to record as done: the last day read, but never past a trailing run of days without an index (not
    published yet, e.g. today), so those are read again next run. A holiday followed by a published day is done."""
    done = list(days)
    while done and done[-1].isoformat() in no_index:
        done.pop()
    return done[-1].isoformat() if done else previous


def format_report(r: dict) -> str:
    lines = [f"days read {len(r['days'])} (no index: {', '.join(r['no_index']) or 'none'}); matched {len(r['matched'])} new 10-K/10-K/A"]
    lines += [f"  matched {m}" for m in r["matched"]]
    lines += [f"  ingested {x}" for x in r.get("ingested", [])]
    lines += [f"  duplicate content {x}" for x in r.get("duplicates", [])]
    lines += [f"  superseded {a} by {b}" for a, b in r.get("superseded", {}).items()]
    lines += [f"  pending (not in submissions yet) {x}" for x in r.get("pending", [])]
    lines += [f"  FAILED {x}" for x in r.get("failed", [])]
    return "\n".join(lines)
