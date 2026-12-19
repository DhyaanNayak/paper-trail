"""Freshness: the daily ingest over synthetic EDGAR responses (daily master index, submissions JSON, filing HTML).

No network: ``EdgarClient`` gets a fake transport that serves a dict of URLs and counts requests. Covers incremental
ingest (state file, manifest content hashes, a second run fetching nothing), a 10-K/A restating Item 8 superseding
its original (excluded from retrieval by default, still reachable explicitly), a Part III-only amendment that
supersedes nothing, holidays (no index), accessions not yet in the submissions JSON (pending, retried), duplicate
content, and the backfill guard.
"""

import datetime
import json

import numpy as np
import pytest
from conftest import FakeEmbedder

from filings_analyst import edgar
from filings_analyst.rag import access, embed, retrieve
from filings_analyst.stage2 import corpus, daily, filings

D0, D1, D2, D3 = (datetime.date(2026, 3, d) for d in (2, 3, 4, 5))  # Mon..Thu
MMM, AMD, BA, OTHER = 66740, 2488, 12927, 999999


def html(fy, period, items):
    body = "".join(
        f"<p><b>Item {n}. {title}</b></p><p>{text}</p>" for n, title, text in items
    )
    return (f"<html><body><div style='display:none'><ix:header></ix:header></div>"
            f"<p>Fiscal year <ix:nonNumeric name='dei:DocumentFiscalYearFocus'>{fy}</ix:nonNumeric> period "
            f"<ix:nonNumeric name='dei:DocumentPeriodEndDate'>{period}</ix:nonNumeric></p>{body}</body></html>").encode()


FULL = [("7", "Management's Discussion and Analysis", "Net sales were 24,575 million dollars in 2025. " * 20),
        ("8", "Financial Statements and Supplementary Data", "Consolidated net sales 24,575; net income 4,173. " * 20)]
RESTATED = [("7", "Management's Discussion and Analysis", "Restated: net sales were 24,100 million dollars in 2025. " * 20),
            ("8", "Financial Statements and Supplementary Data", "Restated consolidated net sales 24,100; net income 3,990. " * 20)]
PART3 = [("10", "Directors, Executive Officers and Corporate Governance", "Board biographies and committee charters. " * 20),
         ("11", "Executive Compensation", "Compensation tables for named executive officers. " * 20)]


def master(rows):
    head = "Description: Daily Index of EDGAR Dissemination Feed by Company Name\n\nCIK|Company Name|Form Type|Date Filed|Filename\n"
    return (head + "-" * 80 + "\n" + "".join(f"{c}|{n}|{f}|{d.strftime('%Y%m%d')}|edgar/data/{c}/{a}.txt\n"
                                            for c, n, f, d, a in rows)).encode("latin-1")


class FakeEdgar:
    """URL -> body; anything else is a 404. ``submissions`` is mutable so a later run can see a new filing."""

    def __init__(self):
        self.pages: dict[str, bytes] = {}
        self.submissions: dict[int, list[tuple[str, str, str, str, str]]] = {}  # cik -> (acc, form, filed, period, doc)
        self.requests: list[str] = []

    def add_filing(self, cik, acc, form, filed, period, doc, body, listed=True):
        f = edgar.Filing(cik, "X", acc, form, filed, period, doc)
        self.pages[f.url] = body
        if listed:
            self.submissions.setdefault(cik, []).append((acc, form, filed, period, doc))

    def __call__(self, url, headers, timeout):
        self.requests.append(url)
        for cik, rows in self.submissions.items():
            if url == edgar.SUBMISSIONS_URL.format(cik=cik):
                cols = list(zip(*rows, strict=True))
                recent = dict(zip(("accessionNumber", "form", "filingDate", "reportDate", "primaryDocument"), map(list, cols), strict=True))
                return 200, json.dumps({"cik": str(cik), "name": "X", "filings": {"recent": recent, "files": []}}).encode(), {}
        if url in self.pages:
            return 200, self.pages[url], {}
        return 404, b"", {}

    def archive_gets(self):
        return [u for u in self.requests if "/Archives/edgar/data/" in u]


def client(fake):
    return edgar.EdgarClient("test agent test@example.com", transport=fake,
                             limiter=edgar.RateLimiter(now=lambda: 0.0, sleep=lambda s: None), sleep=lambda s: None)


@pytest.fixture
def world(tmp_path):
    out, edgar_dir = tmp_path / "stage2", tmp_path / "edgar"
    out.mkdir()
    filings.write_selection(out, [])
    fake = FakeEdgar()
    fake.add_filing(MMM, "0000066740-26-000010", "10-K", "2026-03-02", "2025-12-31", "mmm-20251231.htm", html(2025, "2025-12-31", FULL))
    fake.add_filing(AMD, "0000002488-26-000011", "10-K", "2026-03-02", "2025-12-27", "amd-20251227.htm", html(2025, "2025-12-27", FULL))
    fake.add_filing(MMM, "0000066740-26-000020", "10-K/A", "2026-03-03", "2025-12-31", "mmm-a.htm", html(2025, "2025-12-31", RESTATED))
    fake.add_filing(AMD, "0000002488-26-000021", "10-K/A", "2026-03-03", "2025-12-27", "amd-a.htm", html(2025, "2025-12-27", PART3))
    fake.add_filing(BA, "0000012927-26-000030", "10-K", "2026-03-03", "2025-12-31", "ba-20251231.htm", html(2025, "2025-12-31", FULL[::-1]),
                    listed=False)  # in the index before the submissions JSON lists it
    fake.submissions[BA] = [("0000012927-25-000005", "10-K", "2025-02-03", "2024-12-31", "ba-20241231.htm")]
    fake.pages[daily.master_url(D0)] = master([
        (MMM, "3M CO", "10-K", D0, "0000066740-26-000010"), (AMD, "ADVANCED MICRO DEVICES INC", "10-K", D0, "0000002488-26-000011"),
        (OTHER, "NOT A STAGE 2 CO", "10-K", D0, "0000999999-26-000001"), (MMM, "3M CO", "8-K", D0, "0000066740-26-000012")])
    fake.pages[daily.master_url(D1)] = master([
        (MMM, "3M CO", "10-K/A", D1, "0000066740-26-000020"), (AMD, "ADVANCED MICRO DEVICES INC", "10-K/A", D1, "0000002488-26-000021"),
        (BA, "BOEING CO", "10-K", D1, "0000012927-26-000030")])
    # D2: no index (holiday). D3: an index with nothing for the stage 2 companies.
    fake.pages[daily.master_url(D3)] = master([(OTHER, "NOT A STAGE 2 CO", "10-Q", D3, "0000999999-26-000002")])
    return out, edgar_dir, fake


def test_parse_master_and_urls():
    rows = daily.parse_master(master([(MMM, "3M CO", "10-K/A", D1, "0000066740-26-000020")]).decode("latin-1"))
    assert rows == [daily.IndexRow(MMM, "3M CO", "10-K/A", "2026-03-03", "edgar/data/66740/0000066740-26-000020.txt")]
    assert rows[0].accession == "0000066740-26-000020"
    assert daily.master_url(datetime.date(2026, 11, 2)).endswith("/2026/QTR4/master.20261102.idx")
    fri, mon = datetime.date(2026, 3, 6), datetime.date(2026, 3, 9)
    assert daily.business_days(fri, mon) == [fri, mon]
    with pytest.raises(ValueError):
        daily.parse_master("no rule here")


def test_daily_ingest_incremental_amendments_pending_and_retrieval(world):
    out, edgar_dir, fake = world
    c = client(fake)

    r1 = daily.ingest(c, out, edgar_dir, until=D0, since=D0)
    assert sorted(r1["ingested"]) == ["3M_2025_10K (10-K, 0000066740-26-000010)", "AMD_2025_10K (10-K, 0000002488-26-000011)"]
    assert daily.read_state(out).last_date == D0.isoformat()
    manifest = edgar.load_manifest(edgar_dir)
    assert set(manifest) == {"0000066740-26-000010", "0000002488-26-000011"} and all(len(m["sha256"]) == 64 for m in manifest.values())

    r2 = daily.ingest(c, out, edgar_dir, until=D2)  # resumes at D1 from the state file
    assert r2["days"] == [D1.isoformat(), D2.isoformat()] and r2["no_index"] == [D2.isoformat()]
    assert sorted(r2["ingested"]) == ["3M_2025_10K_A000020 (10-K/A, 0000066740-26-000020)",
                                      "AMD_2025_10K_A000021 (10-K/A, 0000002488-26-000021)"]
    assert r2["pending"] == ["0000012927-26-000030"]
    assert r2["superseded"] == {"0000066740-26-000010": "0000066740-26-000020"}  # Part III-only AMD amendment supersedes nothing

    fake.submissions.setdefault(BA, []).append(("0000012927-26-000030", "10-K", "2026-03-03", "2025-12-31", "ba-20251231.htm"))
    assert daily.read_state(out).last_date == D1.isoformat()  # D2 had no index yet: read again next run
    r3 = daily.ingest(c, out, edgar_dir, until=D3)
    assert r3["days"] == [D2.isoformat(), D3.isoformat()] and daily.read_state(out).last_date == D3.isoformat()
    assert r3["ingested"] == ["BOEING_2025_10K (10-K, 0000012927-26-000030)"], r3
    assert daily.read_state(out).pending == []

    fetched = len(fake.archive_gets())
    r4 = daily.ingest(c, out, edgar_dir, until=D3)  # nothing new: no day to read, nothing fetched
    assert r4["days"] == [] and r4["ingested"] == [] and len(fake.archive_gets()) == fetched
    docs = corpus.read_docs(out)
    assert len(docs) == 5 and len(filings.read_selection(out)) == 5

    chunks = corpus.build_chunks(out)
    by_doc = {}
    for ch in chunks:
        by_doc.setdefault(ch.doc_name, set()).add(ch.superseded_by)
    assert by_doc["3M_2025_10K"] == {"0000066740-26-000020"}
    assert by_doc["3M_2025_10K_A000020"] == {""} and by_doc["AMD_2025_10K"] == {""} and by_doc["AMD_2025_10K_A000021"] == {""}

    emb = FakeEmbedder()
    index = embed.build_index(chunks, emb, out / "cache")
    q = "3M net sales 2025 consolidated net income"
    everything = np.ones(len(index.chunks), dtype=bool)

    def docs_for(scope):
        hits = retrieve.hybrid_search(index, None, emb.embed_query(q), q, len(index.chunks), everything, scope=scope)
        return {ch.doc_name for ch, _ in hits}

    assert "3M_2025_10K" not in docs_for(access.DEFAULT_SCOPE) and "3M_2025_10K_A000020" in docs_for(access.DEFAULT_SCOPE)
    assert "3M_2025_10K" in docs_for(access.make_scope(include_superseded=True))
    assert "3M_2025_10K" in docs_for(access.make_scope(include_superseded=["3M_2025_10K"]))


def test_dry_run_reads_the_index_only(world):
    out, edgar_dir, fake = world
    r = daily.ingest(client(fake), out, edgar_dir, until=D1, since=D0, dry_run=True)
    assert len(r["matched"]) == 5 and not fake.archive_gets()
    assert not (out / daily.STATE).exists() and filings.read_selection(out) == []


def test_identical_content_under_a_new_accession_is_not_parsed_twice(world):
    out, edgar_dir, fake = world
    c = client(fake)
    daily.ingest(c, out, edgar_dir, until=D0, since=D0)
    same = fake.pages[edgar.Filing(MMM, "X", "0000066740-26-000010", "10-K", "", "", "mmm-20251231.htm").url]
    fake.add_filing(MMM, "0000066740-26-000040", "10-K", "2026-03-05", "2025-12-31", "mmm-copy.htm", same)
    fake.pages[daily.master_url(D3)] = master([(MMM, "3M CO", "10-K", D3, "0000066740-26-000040")])
    r = daily.ingest(c, out, edgar_dir, until=D3, since=D3)
    assert r["ingested"] == [] and r["duplicates"] == ["0000066740-26-000040 = 3M_2025_10K"]
    assert len(corpus.read_docs(out)) == 2 and "0000066740-26-000040" in {s["accession"] for s in filings.read_selection(out)}


def test_next_last_date_holds_back_unpublished_trailing_days():
    days = [D0, D1, D2, D3]
    assert daily.next_last_date(days, [D1.isoformat()], None) == D3.isoformat()  # a holiday mid-range is done
    assert daily.next_last_date(days, [D2.isoformat(), D3.isoformat()], None) == D1.isoformat()
    assert daily.next_last_date([D3], [D3.isoformat()], "2026-03-04") == "2026-03-04"


def test_a_long_gap_needs_an_explicit_backfill(world):
    out, edgar_dir, fake = world
    daily.write_state(out, daily.State("2025-01-01"))
    with pytest.raises(SystemExit, match="max-days"):
        daily.ingest(client(fake), out, edgar_dir, until=D3)


def test_superseded_map_rules():
    def d(acc, form, filed, items=("Item 8",), cik=1, period="2025-12-31"):
        return {"accession": acc, "form": form, "filing_date": filed, "items": list(items), "cik": cik, "report_date": period}

    docs = [d("o", "10-K", "2026-02-01"), d("a1", "10-K/A", "2026-03-01"), d("a2", "10-K/A", "2026-04-01"),
            d("p", "10-K/A", "2026-05-01", items=("Item 10",)), d("other", "10-K", "2026-02-01", cik=2),
            d("prev", "10-K", "2025-02-01", period="2024-12-31")]
    assert corpus.superseded_map(docs) == {"o": "a2", "a1": "a2"}
    assert corpus.doc_name("3M", 2025, "10-K/A", "0000066740-26-000020") == "3M_2025_10K_A000020"
    assert corpus.doc_name("3M", 2025) == "3M_2025_10K"
