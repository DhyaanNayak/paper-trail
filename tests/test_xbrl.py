"""XBRL facts, ``get_fact`` and ``calc``. All fixtures are synthetic (invented companies and numbers).

Pure logic runs without a database; tests marked ``pg`` need ``FA_PG_DSN`` and use a throwaway schema.
"""

import datetime
import json
import os
import uuid
from decimal import Decimal
from pathlib import Path

import pytest

from filings_analyst.rag.edgar_names import Entry
from filings_analyst.xbrl import fetch
from filings_analyst.xbrl.calc import CalcError, calc
from filings_analyst.xbrl.concepts import CONCEPTS, mentioned, question_years, tags_for
from filings_analyst.xbrl.facts import Found, NotFound, get_fact, match_company, parse_period, select_fact
from filings_analyst.xbrl.load import FactRow, parse_companyfacts, upsert_facts

D = datetime.date.fromisoformat
SCHEMA = Path(__file__).resolve().parent.parent / "src" / "filings_analyst" / "xbrl" / "schema.sql"


def entry(concept_units, taxonomy="us-gaap"):
    return {taxonomy: concept_units}


def fact(val, end, start=None, fy=2022, fp="FY", form="10-K", accn="0000000001-23-000001", filed="2023-02-01", frame=None):
    out = {"end": end, "val": val, "accn": accn, "fy": fy, "fp": fp, "form": form, "filed": filed}
    if start:
        out["start"] = start
    if frame:
        out["frame"] = frame
    return out


def companyfacts(facts, cik=1234, name="Synthetic Corp"):
    return json.dumps({"cik": cik, "entityName": name, "facts": facts})


def row(tag="us-gaap:Revenues", value="100", start="2022-01-01", end="2022-12-31", unit="USD", **kw):
    taxonomy, concept = tag.split(":")
    defaults = {"fy": 2022, "fp": "FY", "form": "10-K", "accn": "0000000001-23-000001", "filed": D("2023-02-01"), "frame": None}
    defaults.update(kw)
    return FactRow(1234, taxonomy, concept, unit, Decimal(value), D(start) if start else None, D(end), **defaults)


# ---------------------------------------------------------------- parsing


def test_parse_companyfacts_keeps_decimals_and_instants():
    raw = companyfacts({
        **entry({"Revenues": {"units": {"USD": [fact(12345678901234567890, "2022-12-31", start="2022-01-01", frame="CY2022")]}}}),
        **{"dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [fact(7, "2023-02-01", fy=None, fp=None)]}}}},
        "ifrs-full": {"EarningsPerShareBasic": {"units": {"USD/shares": [fact(1.10, "2022-12-31", start="2022-01-01")]}}},
    })
    cik, name, rows = parse_companyfacts(raw)
    assert (cik, name, len(rows)) == (1234, "Synthetic Corp", 3)
    rev, shares, eps = rows
    assert rev.value == Decimal("12345678901234567890") and rev.start == D("2022-01-01") and rev.frame == "CY2022"
    assert shares.start is None and shares.fy is None and shares.tag == "dei:EntityCommonStockSharesOutstanding"
    assert eps.value == Decimal("1.1") and isinstance(eps.value, Decimal)


def test_parse_companyfacts_rejects_missing_required_field():
    bad = {"end": "2022-12-31", "val": 1, "fy": 1, "fp": "FY", "form": "10-K", "filed": "2023-02-01"}  # no accn
    with pytest.raises(KeyError):
        parse_companyfacts(companyfacts(entry({"Revenues": {"units": {"USD": [bad]}}})))


# ---------------------------------------------------------------- concepts


def test_concept_tags_and_explicit_tags():
    assert len(CONCEPTS) >= 30
    assert tags_for("revenue")[0] == "us-gaap:Revenues"
    assert tags_for("us-gaap:Revenues") == ("us-gaap:Revenues",)
    assert tags_for("not a concept") is None


def test_question_concept_guess_and_years():
    assert mentioned("What was free cash flow relative to net sales?") == ["revenue", "operating_cash_flow", "capex"]
    assert mentioned("Describe the strategy") == []
    assert question_years("compare FY2019 with fiscal 2021", 2020) == [2019, 2021]
    assert question_years("nothing here", 2020) == [2020]


# ---------------------------------------------------------------- period and fact choice


def test_parse_period():
    assert parse_period("fy2022").kind == "FY"
    p = parse_period("CY2022Q4I")
    assert (p.kind, p.year, p.quarter, p.instant) == ("CY", 2022, 4, True)
    assert parse_period("2022") is None and parse_period("FY22") is None


def test_fiscal_year_anchors_on_latest_period_in_filing_not_prior_year_values():
    # The FY2022 10-K carries FY2021 and FY2020 comparatives, all tagged fy=2022.
    rows = [
        row(value="70", start="2020-01-01", end="2020-12-31"),
        row(value="80", start="2021-01-01", end="2021-12-31"),
        row(value="90", start="2022-01-01", end="2022-12-31"),
        row(value="22", start="2022-01-01", end="2022-03-31", fp="FY"),  # a 3-month fact is not a fiscal year
    ]
    got = select_fact(rows, ["us-gaap:Revenues"], parse_period("FY2022"))
    assert isinstance(got, Found) and got.value == 90 and got.via == "fiscal"


def test_quarter_uses_discrete_quarter_not_year_to_date():
    rows = [
        row(value="55", start="2022-01-01", end="2022-06-30", fy=2022, fp="Q2"),  # six months to date
        row(value="30", start="2022-04-01", end="2022-06-30", fy=2022, fp="Q2"),
    ]
    assert select_fact(rows, ["us-gaap:Revenues"], parse_period("FY2022Q2")).value == 30


def test_instant_fact():
    rows = [
        row("us-gaap:Assets", value="500", start=None, end="2022-12-31"),
        row("us-gaap:Assets", value="450", start=None, end="2021-12-31"),
    ]
    got = select_fact(rows, ["us-gaap:Assets"], parse_period("FY2022"))
    assert got.value == 500 and got.start is None


def test_non_december_year_end_fiscal_label_differs_from_calendar_frame():
    # Year ended 2023-01-28 is the company's "fiscal 2022"; SEC frames it CY2022. The next year's filing repeats it with fy=2023.
    jan23 = dict(start="2022-01-30", end="2023-01-28")
    rows = [
        row(value="400", fy=2022, accn="A-1", frame="CY2022", **jan23),
        row(value="400", fy=2023, accn="A-2", start="2022-01-30", end="2023-01-28", filed=D("2024-03-01")),
        row(value="450", fy=2023, accn="A-2", start="2023-01-29", end="2024-02-03", filed=D("2024-03-01")),
    ]
    by_fiscal = select_fact(rows, ["us-gaap:Revenues"], parse_period("FY2022"))
    assert (by_fiscal.value, by_fiscal.end, by_fiscal.via) == (400, D("2023-01-28"), "fiscal")
    assert select_fact(rows, ["us-gaap:Revenues"], parse_period("FY2023")).end == D("2024-02-03")
    by_frame = select_fact(rows, ["us-gaap:Revenues"], parse_period("CY2022"))
    assert (by_frame.end, by_frame.via) == (D("2023-01-28"), "frame")


def test_frame_fallback_when_fiscal_label_missing():
    rows = [row(value="9", fy=None, fp=None, frame="CY2022")]
    got = select_fact(rows, ["us-gaap:Revenues"], parse_period("FY2022"))
    assert got.value == 9 and got.via == "frame"


def test_concept_fallback_order():
    rows = [row("us-gaap:SalesRevenueNet", value="1"), row("us-gaap:Revenues", value="2")]
    tags = ["us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax", "us-gaap:Revenues", "us-gaap:SalesRevenueNet"]
    got = select_fact(rows, tags, parse_period("FY2022"))
    assert (got.tag, got.value) == ("us-gaap:Revenues", 2)  # first tag in order that has the period
    assert select_fact(rows[:1], tags, parse_period("FY2022")).tag == "us-gaap:SalesRevenueNet"


def test_restatement_latest_filed_by_default_and_as_of_filing_when_given():
    original = row(value="100", accn="0000000001-23-000001", filed=D("2023-02-01"))
    restated = row(value="95", accn="0000000001-24-000009", filed=D("2024-02-01"), fy=2023)
    rows = [original, restated]
    tag = ["us-gaap:Revenues"]
    assert select_fact(rows, tag, parse_period("FY2022")).value == 95
    assert select_fact(rows, tag, parse_period("FY2022"), "0000000001-23-000001").value == 100
    assert select_fact(rows, tag, parse_period("FY2022"), "000000000123000001").value == 100  # dashes optional
    assert "not in filing" in select_fact(rows, tag, parse_period("FY2022"), "0000000001-99-000000")


def test_not_found_reasons():
    assert "no fact for that period" in select_fact([row()], ["us-gaap:Revenues"], parse_period("FY2019"))
    assert "no fact" in select_fact([], ["us-gaap:Revenues"], parse_period("FY2022"))


def test_match_company():
    companies = [(1, "ACME", "ACME CORP /DE/", "ACM"), (2, "ZED", "Zed Holdings Inc.", None)]
    assert match_company(companies, "acme") == [1]
    assert match_company(companies, "ACM") == [1]
    assert match_company(companies, "Zed Holdings") == [2]
    assert match_company(companies, 2) == [2]
    assert match_company(companies, "nobody") == []


# ---------------------------------------------------------------- fetch (no network)


def test_resolve_ciks_and_fetch_records_missing_without_guessing(tmp_path):
    entries = [Entry(1, "ACM", "Acme Corp"), Entry(2, "ZED", "Zed Inc"), Entry(3, "ZED", "Zed Inc"), Entry(4, "QQQ", "Quux Holdings")]
    names = {"ACME": {"ACME", "Acme Corporation"}, "ZED": {"ZED"}, "GHOST": {"GHOST"}, "QQQ": {"QQQ"}}
    matched, unmatched = fetch.resolve_ciks(names, entries)
    assert matched["QQQ"].cik == 4  # key is exactly one CIK's ticker
    assert set(matched) == {"ACME", "QQQ"} and unmatched == ["GHOST", "ZED"]  # ZED's title belongs to two CIKs

    class Client:
        def __init__(self):
            self.calls = []

        def get(self, url):
            self.calls.append(url)
            if "CIK0000000001" in url:
                return b'{"cik": 1, "facts": {}}'
            raise RuntimeError(f"EDGAR 404 for {url}")

    client = Client()
    manifest = fetch.fetch_all(client, matched, unmatched, tmp_path)
    assert list(manifest["files"]) == ["1"] and manifest["unmatched"] == ["GHOST", "ZED"]
    fetch.fetch_all(client, matched, unmatched, tmp_path)
    assert sum("CIK0000000001" in u for u in client.calls) == 1  # cached, not refetched
    missing = fetch.fetch_all(client, {"ACME": matched["ACME"], "NOX": Entry(9, "NOX", "No Xbrl")}, [], tmp_path)
    assert missing["no_xbrl"] == ["NOX"]


# ---------------------------------------------------------------- calc


@pytest.mark.parametrize("expression, expected", [
    ("1 + 2 * 3", "7"),
    ("(1 + 2) * 3", "9"),
    ("10 / 4", "2.5"),
    ("2 ** 10", "1024"),
    ("2 ** -2", "0.25"),
    ("-5 + +3", "-2"),
    ("round(2.675, 2)", "2.68"),
    ("round(1234.5)", "1235"),
    ("round(1234, -2)", "1.2E+3"),
    ("abs(-3.5)", "3.5"),
    ("min(3, 1, 2) + max(4, 9)", "10"),
    ("0.1 + 0.2", "0.3"),
    ("12345678901234567890.123456789 + 1", "12345678901234567891.123456789"),
])
def test_calc_correct(expression, expected):
    assert calc(expression) == Decimal(expected)


@pytest.mark.parametrize("expression, expected", [
    ("4 ** 0.5", "2"),
    ("4 ** (1/2)", "2"),
    ("8 ** (1/3) * 3", "6.0000000000000000000000000000000000000000000000000"),
    ("2 ** -0.5 * 2 ** 0.5", "1.0000000000000000000000000000000000000000000000000"),
    ("sqrt(16)", "4"),
    ("sqrt(0)", "0"),
    ("(-8) ** 3", "-512"),
])
def test_calc_fractional_powers_and_sqrt(expression, expected):
    assert abs(calc(expression) - Decimal(expected)) < Decimal("1e-40")


def test_calc_sqrt_matches_fractional_power_at_precision():
    assert calc("sqrt(2)") == calc("2 ** 0.5") == Decimal("1.4142135623730950488016887242096980785696718753769")


@pytest.mark.parametrize("expression, message", [
    ("(-8) ** (1/3)", "negative base"),
    ("sqrt(-4)", "negative"),
    ("2 ** 64.5", "exponent magnitude"),
    ("10 ** 10 ** 10", "exponent magnitude"),
    ("9 ** 0.5 ** -100", "exponent"),
    ("(10 ** 64) ** 64 ** 0.9", "Overflow"),
    ("0 ** -0.5", "not finite"),
])
def test_calc_power_guards_give_clear_errors(expression, message):
    with pytest.raises(CalcError, match=message):
        calc(expression)


def test_calc_references_use_full_precision_values():
    precise = Decimal("1.123456789012345678901234567890123456789")  # more digits than the 28-digit default context
    assert calc("#1", refs=[precise]) == precise
    assert calc("#1 - #2", refs=[precise, Decimal("0.123456789012345678901234567890123456789")]) == Decimal(1)
    assert calc("#1 + f", {"f": Decimal(1)}, refs=[Decimal(2)]) == Decimal(3)


@pytest.mark.parametrize("expression", ["#1", "#0", "#3 + 1", "# 1", "1 + #", "2#1"])
def test_calc_unknown_or_malformed_reference_is_refused(expression):
    with pytest.raises(CalcError):
        calc(expression, refs=[Decimal(1), Decimal(2)] if expression == "#0" else [])


def test_calc_named_fact_results():
    assert calc("(revenue - cogs) / revenue", {"revenue": Decimal(200), "cogs": Decimal(150)}) == Decimal("0.25")


@pytest.mark.parametrize("expression", [
    "x + 1",  # unknown name
    "__import__('os').system('x')",
    "(1).real",  # attribute
    "().__class__",
    "len([1])",  # call outside whitelist
    "round(1, 2, 3)",
    "max()",
    "round(1, 1.5)",
    "[1, 2]",
    "'a' + 'b'",
    "True + 1",
    "1 if 1 else 2",
    "lambda: 1",
    "1 < 2",
    "7 // 2",
    "7 % 2",
    "2 ** 65",  # exponent too large
    "(-8) ** 0.5",  # negative base, non-integer exponent
    "sqrt(-1)",
    "sqrt(1, 2)",
    "2 ** 64.5",
    "10 ** 10 ** 10",
    "#1 + 1",
    "1 + 2 # c",
    "5#1"
    "9 ** 9 ** 9",
    "(10 ** 64) ** 64 ** 2",
    "((10 ** 64) ** 64) ** 64",  # overflows the exponent range
    "1 / 0",
    "0x10 + 1",
    "1 +",
    "a" * 501,
    "1;2",
])
def test_calc_rejects(expression):
    with pytest.raises(CalcError):
        calc(expression)


# ---------------------------------------------------------------- Postgres (marked pg)

pg = pytest.mark.pg


@pytest.fixture
def pg_conn():
    dsn = os.environ.get("FA_PG_DSN")
    if not dsn:
        pytest.skip("FA_PG_DSN is unset: no Postgres to test against")
    import psycopg

    schema = f"t_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(f"CREATE SCHEMA {schema}")
        try:
            with psycopg.connect(dsn, options=f"-c search_path={schema}") as conn:
                conn.execute(SCHEMA.read_text(encoding="utf-8"))
                conn.execute(SCHEMA.read_text(encoding="utf-8"))  # idempotent
                conn.commit()
                yield conn
        finally:
            admin.execute(f"DROP SCHEMA {schema} CASCADE")


def _count(conn):
    return conn.execute("SELECT count(*) FROM xbrl_fact").fetchone()[0]


@pg
def test_upsert_is_idempotent_and_restatement_overwrites(pg_conn):
    rows = [row(value="100"), row("us-gaap:Assets", value="5", start=None, end="2022-12-31"), row(value="100")]  # one duplicate
    assert upsert_facts(pg_conn, rows) == 2
    assert upsert_facts(pg_conn, rows) == 2
    assert _count(pg_conn) == 2
    upsert_facts(pg_conn, [row(value="101")])  # same key, new value
    assert _count(pg_conn) == 2
    assert pg_conn.execute("SELECT value FROM xbrl_fact WHERE concept = 'Revenues'").fetchone()[0] == 101
    upsert_facts(pg_conn, [row(value="100", accn="0000000001-24-000009")])  # other filing: a new row
    assert _count(pg_conn) == 3


@pg
def test_get_fact_end_to_end(pg_conn):
    pg_conn.execute("INSERT INTO xbrl_company (cik, key, title, ticker) VALUES (1234, 'SYN', 'Synthetic Corp', 'SYN')")
    upsert_facts(pg_conn, [
        row(value="100", accn="0000000001-23-000001"),
        row(value="95", accn="0000000001-24-000009", filed=D("2024-02-01"), fy=2023),
        row("us-gaap:SalesRevenueNet", value="7", start="2019-01-01", end="2019-12-31", fy=2019),
    ])
    latest = get_fact("SYN", "revenue", "FY2022", conn=pg_conn)
    assert isinstance(latest, Found) and latest.value == 95 and latest.unit == "USD" and latest.tag == "us-gaap:Revenues"
    assert get_fact("Synthetic Corp", "revenue", "FY2022", "0000000001-23-000001", conn=pg_conn).value == 100
    assert get_fact(1234, "revenue", "FY2019", conn=pg_conn).tag == "us-gaap:SalesRevenueNet"
    for args, reason in [
        (("SYN", "revenue", "FY2018"), "no fact"),
        (("NOPE", "revenue", "FY2022"), "unknown company"),
        (("SYN", "bogus", "FY2022"), "unknown concept"),
        (("SYN", "revenue", "2022"), "unparseable period"),
    ]:
        nf = get_fact(*args, conn=pg_conn)
        assert isinstance(nf, NotFound) and reason in nf.reason


# ---------------------------------------------------------------- week 5 step 3a regressions (synthetic shapes of the DEV misses)


def test_receivable_concept_falls_back_to_notes_and_loans_tag():
    # a filer whose balance-sheet "Accounts receivable" is tagged AccountsNotesAndLoansReceivableNetCurrent (instant)
    rows = [row("us-gaap:AccountsNotesAndLoansReceivableNetCurrent", value="24506", start=None, end="2022-12-31")]
    got = select_fact(rows, tags_for("accounts_receivable"), parse_period("FY2022"))
    assert isinstance(got, Found) and (got.tag, got.value) == ("us-gaap:AccountsNotesAndLoansReceivableNetCurrent", 24506)


def test_capex_concept_falls_back_to_other_productive_assets_tag():
    # a filer whose capex line is tagged PaymentsToAcquireOtherProductiveAssets; the usual capex tags have no fact for the year
    rows = [row("us-gaap:PaymentsToAcquireProductiveAssets", value="1", start="2018-01-01", end="2018-12-31", fy=2018),
            row("us-gaap:PaymentsToAcquireOtherProductiveAssets", value="23087")]
    got = select_fact(rows, tags_for("capex"), parse_period("FY2022"))
    assert isinstance(got, Found) and (got.tag, got.value) == ("us-gaap:PaymentsToAcquireOtherProductiveAssets", 23087)
    preferred = row("us-gaap:PaymentsToAcquirePropertyPlantAndEquipment", value="5")
    assert select_fact([*rows, preferred], tags_for("capex"), parse_period("FY2022")).value == 5  # usual tags keep priority


def test_cik_override_covers_a_delisted_company_without_touching_matching():
    names = {"ACTIVISIONBLIZZARD": {"ACTIVISIONBLIZZARD", "Activision Blizzard"}, "GHOST": {"GHOST"}}
    matched, unmatched = fetch.resolve_ciks(names, [Entry(1, "ACM", "Acme Corp")])
    assert matched["ACTIVISIONBLIZZARD"].cik == 718877 and unmatched == ["GHOST"]
