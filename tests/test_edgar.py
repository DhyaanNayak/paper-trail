import datetime
import gzip
import json

import pytest

from filings_analyst import edgar

UA = "Test Agent test@example.com"
SUBS = {
    "cik": "320193", "name": "Apple Inc.",
    "filings": {"recent": {
        "accessionNumber": ["0000320193-24-000123", "0000320193-24-000100", "0000320193-18-000145"],
        "form": ["10-K", "10-Q", "10-K"],
        "filingDate": ["2024-11-01", "2024-08-02", "2018-11-05"],
        "reportDate": ["2024-09-28", "2024-06-29", "2018-09-29"],
        "primaryDocument": ["aapl-20240928.htm", "aapl-20240629.htm", "a10-k20189292018.htm"],
    }},
}


class FakeTransport:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def __call__(self, url, headers, timeout):
        self.calls.append((url, headers))
        r = self.routes[url]
        return r.pop(0) if isinstance(r, list) else r


def client(routes, sleeps=None):
    t = FakeTransport(routes)
    lim = edgar.RateLimiter(10, now=lambda: 0.0, sleep=lambda s: None)
    return edgar.EdgarClient(UA, t, lim, sleep=(sleeps.append if sleeps is not None else lambda s: None)), t


def test_user_agent_from_env_file_requires_contact(tmp_path, monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    env = tmp_path / ".env"
    env.write_text("OTHER=1\nexport SEC_USER_AGENT='Name a@b.c'\n")
    assert edgar.user_agent(env) == "Name a@b.c"
    env.write_text("SEC_USER_AGENT=no contact\n")
    with pytest.raises(SystemExit, match="contact"):
        edgar.user_agent(env)
    monkeypatch.setenv("SEC_USER_AGENT", "Env x@y.z")
    assert edgar.user_agent(env) == "Env x@y.z"


def test_rate_limiter_spaces_calls():
    clock, slept = [0.0], []

    def sleep(s):
        slept.append(s)
        clock[0] += s

    lim = edgar.RateLimiter(5, now=lambda: clock[0], sleep=sleep)
    for _ in range(3):
        lim.wait()
    assert slept == pytest.approx([0.2, 0.2])
    with pytest.raises(ValueError):
        edgar.RateLimiter(11)


def test_get_sends_user_agent_decodes_gzip_and_retries():
    url = "https://x/a"
    sleeps = []
    c, t = client({url: [(429, b"", {}), (503, b"", {}), (200, gzip.compress(b"ok"), {"content-encoding": "gzip"})]}, sleeps)
    assert c.get(url) == b"ok"
    assert len(t.calls) == 3 and all(h["User-Agent"] == UA for _, h in t.calls)
    assert sleeps == [2, 4]


def test_get_raises_on_non_retryable_and_after_max_attempts():
    c, _ = client({"https://x/404": (404, b"", {})})
    with pytest.raises(RuntimeError, match="404"):
        c.get("https://x/404")
    c, t = client({"https://x/503": (503, b"", {})})
    with pytest.raises(RuntimeError, match="503"):
        c.get("https://x/503")
    assert len(t.calls) == edgar.MAX_ATTEMPTS


def test_parse_select_and_url():
    fs = edgar.parse_submissions(SUBS)
    assert [f.form for f in fs] == ["10-K", "10-Q", "10-K"]
    sel = edgar.select(fs, ("10-K",), 5, today=datetime.date(2026, 11, 28))
    assert [f.accession for f in sel] == ["0000320193-24-000123"]
    assert sel[0].url == "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm"
    bad = json.loads(json.dumps(SUBS))
    bad["filings"]["recent"]["form"].pop()
    with pytest.raises(ValueError, match="unequal"):
        edgar.parse_submissions(bad)


def test_ticker_map():
    c, _ = client({edgar.TICKERS_URL: (200, json.dumps({"0": {"cik_str": 320193, "ticker": "aapl", "title": "Apple Inc."}}).encode(), {})})
    assert edgar.ticker_map(c) == {"AAPL": (320193, "Apple Inc.")}


def test_fetch_is_incremental_and_refetches_corrupt_files(tmp_path):
    f = edgar.parse_submissions(SUBS)[0]
    c, t = client({f.url: (200, b"<html>10-K</html>", {})})
    assert edgar.fetch(c, [f], tmp_path) == (1, 0)
    path = edgar.local_path(tmp_path, f)
    assert path.read_bytes() == b"<html>10-K</html>"
    row = edgar.load_manifest(tmp_path)[f.accession]
    assert row["sha256"] and row["form"] == "10-K" and row["url"] == f.url
    assert UA not in edgar.manifest_path(tmp_path).read_text()
    assert edgar.fetch(c, [f], tmp_path) == (0, 1) and len(t.calls) == 1
    path.write_bytes(b"truncated")
    assert edgar.fetch(c, [f], tmp_path) == (1, 0) and len(t.calls) == 2


def test_list_filings_all_reads_older_pages_since_and_dedupes():
    recent = {k: v[:2] for k, v in SUBS["filings"]["recent"].items()}
    older = {k: v[1:] for k, v in SUBS["filings"]["recent"].items()}  # overlaps recent on one accession
    data = {"cik": "320193", "name": "Apple Inc.", "filings": {"recent": recent, "files": [
        {"name": "CIK0000320193-submissions-001.json", "filingFrom": "2010-01-01", "filingTo": "2024-08-02"},
        {"name": "CIK0000320193-submissions-002.json", "filingFrom": "2001-01-01", "filingTo": "2009-12-31"},
    ]}}
    c, t = client({
        edgar.SUBMISSIONS_URL.format(cik=320193): (200, json.dumps(data).encode(), {}),
        edgar.SUBMISSIONS_PAGE_URL.format(name="CIK0000320193-submissions-001.json"): (200, json.dumps(older).encode(), {}),
    })
    fs = edgar.list_filings_all(c, 320193, since="2015-01-01")
    assert [f.accession for f in fs] == ["0000320193-24-000123", "0000320193-24-000100", "0000320193-18-000145"]
    assert len(t.calls) == 2  # the 2001-2009 page is not read


def test_latest_annual_skips_amendments_and_refiled_periods():
    def f(acc, form, filed, period):
        return edgar.Filing(1, "X", acc, form, filed, period, "x.htm")
    fs = [f("a", "10-K", "2024-02-01", "2023-12-31"), f("b", "10-K/A", "2024-03-01", "2023-12-31"),
          f("c", "10-K", "2024-05-01", "2023-12-31"), f("d", "10-K", "2023-02-01", "2022-12-31"),
          f("e", "10-K", "2022-02-01", "2021-12-31"), f("g", "10-Q", "2024-05-01", "2024-03-31")]
    assert [x.accession for x in edgar.latest_annual(fs, 2)] == ["a", "d"]
    assert [x.accession for x in edgar.latest_annual(fs, 5)] == ["a", "d", "e"]
