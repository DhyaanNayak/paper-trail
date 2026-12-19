"""SEC EDGAR fetcher: ticker -> CIK, submissions listing, primary-document download.

SEC fair-access rules: a declared User-Agent with contact details on every request, and at most
10 requests per second. The User-Agent comes from ``SEC_USER_AGENT`` (environment or ``.env``); it
is never printed or written to disk. Downloads are content-hashed into a manifest, so a re-run
skips what it already has and the index can be rebuilt incrementally.
"""

from __future__ import annotations

import datetime
import gzip
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from filings_analyst.env import read_dotenv

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"
DEFAULT_DIR = Path("data/edgar")
MAX_RPS = 8.0  # under SEC's published 10/s
TIMEOUT_S = 30.0
RETRY_STATUS = (429, 500, 502, 503, 504)
MAX_ATTEMPTS = 4


def user_agent(env_file: Path = Path(".env")) -> str:
    """``SEC_USER_AGENT`` from the environment, else ``.env``. Must name a contact (SEC requires one)."""
    ua = os.environ.get("SEC_USER_AGENT") or read_dotenv("SEC_USER_AGENT", env_file)
    if not ua or "@" not in ua:
        raise SystemExit("SEC_USER_AGENT is unset or has no contact email; SEC requires 'Name email' (set it in .env)")
    return ua


class RateLimiter:
    """Spaces calls at least ``1/rps`` seconds apart. Clock and sleep are injectable for tests."""

    def __init__(self, rps: float = MAX_RPS, now: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        if not 0 < rps <= 10:
            raise ValueError("rps must be in (0, 10] (SEC fair-access limit)")
        self.interval, self.now, self.sleep = 1.0 / rps, now, sleep
        self._next = 0.0

    def wait(self) -> None:
        t = self.now()
        if t < self._next:
            self.sleep(self._next - t)
            t = self._next
        self._next = t + self.interval


Transport = Callable[[str, dict[str, str], float], tuple[int, bytes, dict[str, str]]]


def urllib_transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes, dict[str, str]]:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(), {k.lower(): v for k, v in r.headers.items()}
    except urllib.error.HTTPError as e:
        return e.code, e.read() or b"", {k.lower(): v for k, v in (e.headers or {}).items()}


class EdgarClient:
    def __init__(self, ua: str, transport: Transport = urllib_transport, limiter: RateLimiter | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.headers = {"User-Agent": ua, "Accept-Encoding": "gzip"}
        self.transport, self.sleep = transport, sleep
        self.limiter = limiter or RateLimiter()

    def get(self, url: str) -> bytes:
        """GET with rate limit, gzip decode, and bounded backoff on 429/5xx. Other errors raise."""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self.limiter.wait()
            status, body, headers = self.transport(url, self.headers, TIMEOUT_S)
            if status == 200:
                return gzip.decompress(body) if headers.get("content-encoding") == "gzip" else body
            if status not in RETRY_STATUS or attempt == MAX_ATTEMPTS:
                raise RuntimeError(f"EDGAR {status} for {url}")
            self.sleep(min(2 ** attempt, 30))
        raise AssertionError("unreachable")

    def get_json(self, url: str) -> dict:
        return json.loads(self.get(url))


@dataclass(frozen=True)
class Filing:
    cik: int
    company: str
    accession: str
    form: str
    filing_date: str
    report_date: str
    primary_doc: str

    @property
    def url(self) -> str:
        return ARCHIVE_URL.format(cik=self.cik, acc=self.accession.replace("-", ""), doc=self.primary_doc)


def ticker_map(client: EdgarClient) -> dict[str, tuple[int, str]]:
    """Upper-case ticker -> (CIK, company title)."""
    data = client.get_json(TICKERS_URL)
    return {row["ticker"].upper(): (int(row["cik_str"]), row["title"]) for row in data.values()}


def parse_submissions(data: dict) -> list[Filing]:
    """Filings from a submissions JSON ``filings.recent`` block (columnar arrays), newest first."""
    return parse_page(int(data["cik"]), data.get("name", ""), data["filings"]["recent"])


def parse_page(cik: int, name: str, r: dict) -> list[Filing]:
    """Filings from one columnar block: ``filings.recent`` or an older-filings page listed in ``filings.files``."""
    cols = ("accessionNumber", "form", "filingDate", "reportDate", "primaryDocument")
    n = len(r["accessionNumber"])
    if any(len(r.get(c, ())) != n for c in cols):
        raise ValueError(f"CIK {cik}: submissions columns have unequal lengths")
    return [
        Filing(cik, name, r["accessionNumber"][i], r["form"][i], r["filingDate"][i], r["reportDate"][i], r["primaryDocument"][i])
        for i in range(n)
    ]


def select(filings: list[Filing], forms: tuple[str, ...], years: int, today: datetime.date | None = None) -> list[Filing]:
    """Filings of the given forms filed within the last ``years`` years (by filing date), newest first."""
    today = today or datetime.date.today()
    cutoff = today.replace(year=today.year - years).isoformat()
    return [f for f in filings if f.form in forms and f.filing_date >= cutoff and f.primary_doc]


def list_filings(client: EdgarClient, cik: int) -> list[Filing]:
    # Note: only ``filings.recent`` (the latest ~1000 filings or one year, whichever is more).
    # That covers five years of 10-Ks for most issuers; older pages in ``filings.files`` are not read.
    return parse_submissions(client.get_json(SUBMISSIONS_URL.format(cik=cik)))


def list_filings_all(client: EdgarClient, cik: int, since: str = "") -> list[Filing]:
    """``list_filings`` plus the older pages in ``filings.files`` whose ``filingTo`` is on or after ``since``
    (ISO date; empty reads every page). Needed for heavy filers (banks) whose ``recent`` block covers under a year."""
    data = client.get_json(SUBMISSIONS_URL.format(cik=cik))
    cik_, name = int(data["cik"]), data.get("name", "")
    out = parse_page(cik_, name, data["filings"]["recent"])
    for page in data["filings"].get("files", []):
        if since and page.get("filingTo", "9999") < since:
            continue
        out += parse_page(cik_, name, client.get_json(SUBMISSIONS_PAGE_URL.format(name=page["name"])))
    seen: set[str] = set()
    return [f for f in out if not (f.accession in seen or seen.add(f.accession))]


def latest_annual(filings: list[Filing], n: int, form: str = "10-K") -> list[Filing]:
    """The ``n`` original ``form`` filings (no amendments) with the latest report periods, newest first; one per period
    (the earliest filed wins, so a re-filed duplicate does not displace the original)."""
    by_period: dict[str, Filing] = {}
    for f in sorted((f for f in filings if f.form == form and f.primary_doc and f.report_date), key=lambda f: f.filing_date):
        by_period.setdefault(f.report_date, f)
    return [by_period[p] for p in sorted(by_period, reverse=True)[:n]]


def manifest_path(out_dir: Path) -> Path:
    return out_dir / "manifest.jsonl"


def load_manifest(out_dir: Path) -> dict[str, dict]:
    p = manifest_path(out_dir)
    if not p.exists():
        return {}
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["accession"]: r for r in rows}


def local_path(out_dir: Path, f: Filing) -> Path:
    return out_dir / str(f.cik) / f.accession / Path(f.primary_doc).name


def fetch(client: EdgarClient, filings: list[Filing], out_dir: Path = DEFAULT_DIR) -> tuple[int, int]:
    """Download each filing's primary document unless the manifest already has it with a matching file.
    Returns (downloaded, skipped). Each download appends a manifest row with its sha256."""
    have = load_manifest(out_dir)
    got = skipped = 0
    for f in filings:
        path = local_path(out_dir, f)
        row = have.get(f.accession)
        if row and path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]:
            skipped += 1
            continue
        body = client.get(f.url)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(body)
        tmp.replace(path)
        entry = {**asdict(f), "url": f.url, "path": str(path), "sha256": hashlib.sha256(body).hexdigest(),
                 "bytes": len(body), "fetched": datetime.datetime.now(datetime.UTC).isoformat()}
        with manifest_path(out_dir).open("a", encoding="utf-8") as m:
            m.write(json.dumps(entry) + "\n")
        got += 1
    return got, skipped


def main(argv: list[str] | None = None) -> None:
    """fa-edgar: list or fetch a company's filings from SEC EDGAR."""
    import argparse

    ap = argparse.ArgumentParser(prog="fa-edgar", description=main.__doc__)
    ap.add_argument("cmd", choices=("list", "fetch"))
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--form", action="append", help="form type, repeatable (default 10-K)")
    ap.add_argument("--years", type=int, default=5, help="filed within the last N years")
    ap.add_argument("--out", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--max-filings", type=int, default=50, help="refuse a fetch larger than this")
    args = ap.parse_args(argv)
    forms = tuple(args.form or ["10-K"])
    client = EdgarClient(user_agent())
    tickers = ticker_map(client)
    selected: list[Filing] = []
    for t in args.tickers:
        if t.upper() not in tickers:
            raise SystemExit(f"unknown ticker {t}")
        cik, title = tickers[t.upper()]
        fs = select(list_filings(client, cik), forms, args.years)
        print(f"{t.upper()} CIK {cik} {title}: {len(fs)} filing(s) {'/'.join(forms)} in {args.years}y")
        for f in fs:
            print(f"  {f.filing_date} {f.form:<7} period {f.report_date} {f.accession} {f.primary_doc}")
        selected.extend(fs)
    if args.cmd == "fetch":
        if len(selected) > args.max_filings:
            raise SystemExit(f"{len(selected)} filings exceeds --max-filings {args.max_filings}")
        got, skipped = fetch(client, selected, args.out)
        print(f"downloaded {got}, skipped {skipped} (already in {manifest_path(args.out)})")


if __name__ == "__main__":
    main()
