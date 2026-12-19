import json

import pytest

from filings_analyst.rag import edgar_names, query, retrieve

DOCS = ["JOHNSON_JOHNSON_2022_10K", "JPMORGAN_2022_10K", "AMD_2022_10K", "BESTBUY_2023Q4_EARNINGS", "BESTBUY_2024Q2_10Q",
        "BESTBUY_2023_8K_dated-2023-04-12", "BESTBUY_2023_10K", "AES_2022_10K", "PG_2022_10K", "COCACOLA_2021_10K"]
# synthetic: company_tickers.json shape ({"0": {cik_str, ticker, title}}), invented CIKs
TICKERS = {str(i): {"cik_str": cik, "ticker": t, "title": title} for i, (cik, t, title) in enumerate([
    (1, "JPM", "JPMORGAN CHASE & CO"), (2, "JNJ", "JOHNSON & JOHNSON"), (3, "BBY", "BEST BUY CO., INC."),
    (4, "AES", "AES CORP"), (5, "COKE", "Coca-Cola Consolidated, Inc."), (6, "KO", "COCA COLA CO"),
    (7, "PGR", "PG HOLDINGS"), (8, "PG", "PG&E Corp"), (9, "ZZZ", "AMD Systems Inc"), (10, "AMD", "AMD Technologies Ltd"),
])}


def test_squash_name_strips_suffixes():
    assert query.squash_name("The Coca-Cola Company") == "cocacola"
    assert query.squash_name("Johnson & Johnson") == query.squash_name("JOHNSON AND JOHNSON") == "johnsonjohnson"
    assert query.squash_name("Acme Holdings Group, Inc.") == "acme"
    assert query.squash_name("Inc.") == ""


def test_meta_alias_and_suffix_stripped():
    al = query.company_aliases(DOCS, {"BESTBUY": ["Best Buy"], "AES": ["AES Corporation"], "PG": ["PG&E Corporation"]})
    assert query.parse("Did Best Buy grow?", al).companies == ("BESTBUY",)
    assert query.parse("AES Corporation capex", al).companies == ("AES",)
    assert query.parse("PG&E wildfire costs", al).companies == ("PG",)
    assert query.parse("Did Best Buy grow?", query.company_aliases(DOCS)).companies == ("BESTBUY",)  # docname already squashes


def test_extra_names_never_steal_an_existing_alias():
    al = query.company_aliases(DOCS, {"AES": ["PG"], "ABSENT": ["Ghost"]})
    assert al["pg"] == "PG" and "ghost" not in al


def test_ticker_standalone_uppercase_only():
    t = {"JPM": "JPMORGAN", "AMD": "AMD"}
    assert query.parse("What did JPM report?", {}, t).companies == ("JPMORGAN",)
    assert query.parse("jpm and Jpm", {}, t).companies == ()
    assert query.parse("JPMX is not it, nor xJPM", {}, t).companies == ()
    assert query.parse("an AMD-based chip", {}, t).companies == ()
    assert query.parse("(AMD)'s margin", {}, t).companies == ("AMD",)


@pytest.mark.parametrize("word", ["IT", "ALL", "ON", "A", "FL", "CEO"])
def test_common_word_tickers_rejected(word):
    assert query.parse(f"WHAT IS {word} HERE", {}, {word: "X"}).companies == ()


def test_single_letter_ticker_rejected():
    assert query.parse("Class V shares", {}, {"V": "VISA"}).companies == ()


def test_edgar_cache_offline(tmp_path, monkeypatch):
    cache = tmp_path / "company_tickers.json"
    cache.write_text(json.dumps(TICKERS), encoding="utf-8")
    monkeypatch.setattr(edgar_names.edgar, "EdgarClient", lambda *a, **k: pytest.fail("network used with a cache present"))
    entries = edgar_names.load_entries(cache)
    assert len(entries) == 10
    names = {"JPMORGAN": {"JPMorgan", "JPMORGAN"}, "JOHNSON_JOHNSON": {"Johnson & Johnson"}, "BESTBUY": {"Best Buy"},
             "AES": {"AES Corporation"}, "COCACOLA": {"Coca-Cola"}, "PG": {"PG&E Corporation"}, "AMD": {"AMD"}}
    titles, tickers = edgar_names.match_corpus(names, entries)
    assert titles["JPMORGAN"] == ["JPMORGAN CHASE & CO"]  # unique token-aligned prefix
    assert tickers["JPM"] == "JPMORGAN" and tickers["JNJ"] == "JOHNSON_JOHNSON" and tickers["BBY"] == "BESTBUY"
    assert tickers["PG"] == "PG" and "PGR" not in tickers  # exact beats prefix
    assert tickers["KO"] == "COCACOLA" and "COKE" not in tickers
    assert "AMD" not in titles and "AMD" not in tickers.values()  # two candidate companies: no confident match


def test_edgar_prefix_needs_five_chars():
    entries = [edgar_names.Entry(1, "AB", "ABCD Industries Inc"), edgar_names.Entry(2, "AC", "Wombat Industries Inc")]
    assert edgar_names.match_corpus({"ABCD": {"ABCD"}}, entries) == ({}, {})
    assert edgar_names.match_corpus({"WOMBAT": {"Wombat"}}, entries) == ({"WOMBAT": ["Wombat Industries Inc"]}, {"AC": "WOMBAT"})


def test_edgar_fetch_writes_cache(tmp_path, monkeypatch):
    calls = []

    class Client:
        def __init__(self, ua):
            calls.append(ua)

        def get(self, url):
            return json.dumps(TICKERS).encode()

    monkeypatch.setattr(edgar_names.edgar, "EdgarClient", Client)
    monkeypatch.setattr(edgar_names.edgar, "user_agent", lambda: "t t@example.com")
    cache = tmp_path / "sub" / "company_tickers.json"
    assert len(edgar_names.load_entries(cache)) == 10 and cache.exists() and len(calls) == 1
    edgar_names.load_entries(cache)
    assert len(calls) == 1


@pytest.mark.parametrize("q,types", [
    ("What was revenue in the 10-K?", ("10k",)), ("per the FY2022 annual report", ("10k",)),
    ("In the 10Q for Q2", ("10q",)), ("quarterly report margin", ("10q",)), ("per the 8-K", ("8k",)),
    ("on the earnings call", ("earnings",)), ("earnings release and the 8-K", ("8k", "earnings")),
    ("What is the operating margin for Best Buy in FY2023?", ()),
])
def test_form_cues(q, types):
    assert query.parse(q, {}).doc_types == types


def test_doc_type_from_doc_name():
    assert [query.doc_type(d) for d in ("A_2022_10K", "A_2023Q2_10Q", "A_2023_8K_dated-2023-04-12", "A_2023Q4_EARNINGS",
                                         "AMD_2022_annualreport", "X_2020")] == ["10k", "10q", "8k", "earnings", "10k", None]


def test_type_filter_restricts_only_with_cue():
    al = query.company_aliases(DOCS)
    cue = query.parse("Best Buy FY2024 10-Q", al)
    assert retrieve.allowed_docs(DOCS, cue, "company-year-type") == {"BESTBUY_2024Q2_10Q"}
    cue = query.parse("Best Buy earnings call", al)
    assert retrieve.allowed_docs(DOCS, cue, "company-year-type") == {"BESTBUY_2023Q4_EARNINGS"}
    nocue = query.parse("Best Buy FY2023", al)
    assert nocue.doc_types == ()
    assert retrieve.allowed_docs(DOCS, nocue, "company-year-type") == retrieve.allowed_docs(DOCS, nocue, "company-year")
    # a cue matching no doc is dropped, not an empty candidate set
    only10k = query.parse("Best Buy 10-K", query.company_aliases(["BESTBUY_2023Q4_EARNINGS"]))
    assert retrieve.allowed_docs(["BESTBUY_2023Q4_EARNINGS"], only10k, "company-year-type") == {"BESTBUY_2023Q4_EARNINGS"}
    # other modes ignore the cue
    assert retrieve.allowed_docs(DOCS, cue, "company-year") == retrieve.allowed_docs(DOCS, cue, "company")
