from filings_analyst.stage2 import corpus, htmlparse

FOOTER = "<p>Acme Corp 2024 Annual Report {n}</p>"


def _doc(body: str) -> bytes:
    return (
        "<?xml version='1.0' encoding='ASCII'?><html xmlns:ix='http://www.xbrl.org/2013/inlineXBRL'><head><title>x</title></head><body>"
        "<div style='display:none'><ix:header><ix:hidden><ix:nonNumeric name='dei:DocumentFiscalYearFocus'>2099</ix:nonNumeric>"
        "</ix:hidden></ix:header></div>" + body + "</body></html>"
    ).encode()


def test_table_spacer_cells_dollar_paren_and_percent_merge():
    html = _doc(
        "<table><tr><td></td><td colspan='2'>2024</td><td></td><td colspan='2'>2023</td></tr>"
        "<tr><td>Net sales</td><td>$</td><td>1,234</td><td></td><td>$</td><td>(56</td><td>)</td></tr>"
        "<tr><td>Margin</td><td>12.5</td><td>%</td><td></td><td>11.0</td><td>%</td></tr>"
        "<tr><td></td><td></td></tr></table>"
    )
    els, _ = htmlparse.parse_html(html)
    [t] = [e for e in els if e.kind == "table"]
    assert t.text.splitlines() == [
        "|  | 2024 | 2023 |", "|---|---|---|", "| Net sales | $1,234 | $(56) |", "| Margin | 12.5% | 11.0% |",
    ]


def test_hidden_header_page_numbers_and_running_footers_dropped():
    body = "".join(f"<p>Paragraph {i} " + "words " * 20 + "</p>" + FOOTER.format(n=i) + f"<p>{i}</p>" for i in range(1, 10))
    els, _ = htmlparse.parse_html(_doc(body))
    texts = [e.text for e in els]
    assert not any("2099" in t for t in texts)  # ix:header is display:none
    assert not any("Annual Report" in t for t in texts)
    assert all(not t.isdigit() for t in texts)
    assert len(texts) == 9


def test_headings_items_and_unit_numbering():
    long = "<p>" + "Revenue grew because customers bought more. " * 40 + "</p>"  # ~1,800 chars
    body = (
        "<p><span style='font-weight:700'>PART I</span></p>"
        "<p><span style='font-weight:bold'>Item 1.</span></p><p><span style='font-weight:bold'>Business</span></p>" + long
        + "<p><b>Segments</b></p><p>short</p><p><b>Competition</b></p>" + long
        + "<p><span style='font-weight:700'>Items 7 and 7A. MD&amp;A and Market Risk</span></p><p>Results discussion.</p>"
        "<p>Item 8 of Part II contains the financial statements, which are referenced here in a long sentence.</p>"
    )
    els, units = htmlparse.parse_html(_doc(body))
    heads = [(e.page, e.level, e.text) for e in els if e.kind == "heading"]
    # PART I opens unit 0; every Item heading opens a unit; "Segments" does too (unit 1 holds >= MIN_UNIT_CHARS);
    # "Competition" does not (unit 2 holds only "Segments" + "short").
    assert heads == [(1, 1, "Item 1. Business"), (2, 2, "Segments"), (2, 2, "Competition"), (3, 1, "Items 7 and 7A. MD&A and Market Risk")]
    assert [u.item for u in units] == ["", "Item 1", "Item 1", "Item 7"]
    assert all(e.kind != "heading" for e in els if e.text.startswith("PART"))
    assert units[-1].item == "Item 7" and units[-1].heading.startswith("Items 7 and 7A")
    assert [e.page for e in els] == sorted(e.page for e in els)


def test_unit_breaks_at_min_chars_and_max_chars():
    items = [("heading", 1, "Item 1. Business"), ("text", None, "a" * 1000), ("heading", 2, "Small"), ("text", None, "b" * 600),
             ("heading", 2, "Next"), ("text", None, "c" * 9000), ("text", None, "d" * 10)]
    els, units = htmlparse.number_units(items)
    assert [e.page for e in els] == [0, 0, 0, 0, 1, 1, 2]  # "Small" stays (unit < 1500), "Next" breaks, max closes unit 1
    assert [(u.unit, u.item, u.heading) for u in units] == [(0, "Item 1", "Item 1. Business"), (1, "Item 1", "Next"), (2, "Item 1", "")]


def test_layout_tables_become_text():
    els, _ = htmlparse.parse_html(_doc("<table><tr><td>Washington, D.C.</td><td>20549</td></tr></table>"))
    assert [(e.kind, e.text) for e in els] == [("text", "Washington, D.C. 20549")]


def test_cover_facts_nested_tags_and_br_separates_words():
    raw = _doc(
        "<p><ix:nonNumeric name='dei:DocumentPeriodEndDate'>June 30, <ix:nonNumeric name='dei:DocumentFiscalYearFocus'>"
        "<span>2024</span></ix:nonNumeric></ix:nonNumeric></p><table><tr><td></td><td>June 30,<br/>2024</td></tr>"
        "<tr><td>Cash</td><td>5</td></tr></table>"
    )
    cover = htmlparse.cover_facts(raw)
    assert cover["DocumentFiscalYearFocus"] == "2099"  # first occurrence (the hidden header) wins
    assert cover["DocumentPeriodEndDate"].startswith("June 30")
    els, _ = htmlparse.parse_html(raw)
    assert "June 30, 2024" in [e for e in els if e.kind == "table"][0].text


def test_cp1252_bytes_decode():
    raw = b"<html><body><p>Management\x92s Discussion</p></body></html>"
    els, _ = htmlparse.parse_html(raw)
    assert els[0].text == "Management’s Discussion"


def test_fiscal_year_prefers_dei_and_doc_chunks_carry_unit_and_template_context():
    assert corpus.fiscal_year({"DocumentFiscalYearFocus": "2025"}, "2026-01-31") == 2025
    assert corpus.fiscal_year({}, "2026-01-31") == 2026
    assert corpus.doc_name("TARGET", 2025) == "TARGET_2025_10K"
    items = [("heading", 1, "Item 7. MD&A"), ("text", None, "x " * 900), ("heading", 2, "Liquidity"), ("text", None, "y " * 400),
             ("table", None, "| | 2024 |\n|---|---|\n| Cash | 5 |")]
    els, _ = htmlparse.number_units(items)
    doc = {"doc_name": "ACME_2024_10K", "company": "Acme Corp", "fiscal_year": 2024}
    chunks = corpus.doc_chunks(doc, els)
    assert {c.page for c in chunks} == {0, 1}
    assert all(c.context.startswith("Acme Corp | FY2024 | 10-K | Item 7") for c in chunks)
    # the 30-char table is under --min-chars 300, so the frozen chunker merges it into the text before it, same unit
    assert any("| Cash | 5 |" in c.text and c.page == 1 for c in chunks)
    assert htmlparse.citation("ACME_2024_10K", 1, "Item 7") == "ACME_2024_10K u1 (Item 7)"
