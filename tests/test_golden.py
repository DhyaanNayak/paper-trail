import csv
import json

import pytest

from filings_analyst.eval import golden

EV = {"doc_name": "APPLE_2024_10K", "accession": "0000320193-24-000123", "unit": 34, "citation": "APPLE_2024_10K u34 (Item 8)",
      "quote": "Total net sales | 391,035", "header": "2024 | 2023", "url": "https://www.sec.gov/x.htm"}


def row(**kw):
    r = {"id": "s2-sf-01", "category": "single_fact", "question": "What was Apple Inc.'s total revenue for fiscal 2024, in USD millions?",
         "answer": "$391,035 million", "answerable": True, "value": "391035", "unit": "USD", "scale": "millions",
         "companies": [{"key": "APPLE", "cik": 320193, "name": "Apple Inc."}], "fiscal_years": [2024], "evidence": [EV],
         "derivation": "XBRL", "verification": {"method": "xbrl+text"}}
    r.update(kw)
    return r


def write(tmp_path, rows):
    p = tmp_path / "g.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


def test_load_and_as_questions(tmp_path):
    un = row(id="s2-un-01", category="unanswerable", answer=golden.UNANSWERABLE, answerable=False, value=None, evidence=[],
             verification={"method": "absence"})
    g = golden.load_golden(write(tmp_path, [row(), un]))
    assert [q.id for q in g] == ["s2-sf-01", "s2-un-01"]
    qs = golden.as_questions(g)
    assert qs[0].gold_pages == frozenset({("APPLE_2024_10K", 34)})
    assert qs[0].question_type == "single_fact" and qs[0].company == "Apple Inc."
    assert qs[1].gold_pages == frozenset() and qs[1].answer == golden.UNANSWERABLE


@pytest.mark.parametrize("bad, msg", [
    ({"category": "trivia"}, "unknown category"),
    ({"answerable": False}, "answerable"),
    ({"evidence": []}, "needs evidence"),
    ({"answer": "about a lot"}, "does not parse"),
    ({"verification": {"method": "vibes"}}, "verification.method"),
    ({"evidence": [{**EV, "unit": -1}]}, "unit"),
    ({"evidence": [{**EV, "doc_name": "../etc"}]}, "unsafe doc_name"),
])
def test_validation_errors(tmp_path, bad, msg):
    with pytest.raises(ValueError, match=msg):
        golden.load_golden(write(tmp_path, [row(**bad)]))


def test_duplicate_ids_and_unanswerable_gold(tmp_path):
    with pytest.raises(ValueError, match="duplicate id"):
        golden.load_golden(write(tmp_path, [row(), row()]))
    with pytest.raises(ValueError, match="UNANSWERABLE"):
        golden.load_golden(write(tmp_path, [row(category="unanswerable", answerable=False, evidence=[], answer="0")]))


def test_review_sheets(tmp_path):
    g = golden.load_golden(write(tmp_path, [row()]))
    golden.write_review_csv(g, tmp_path / "r.csv")
    with (tmp_path / "r.csv").open(encoding="utf-8-sig") as f:
        [r] = list(csv.DictReader(f))
    assert r["gold"] == "$391,035 million" and r["verdict"] == "" and r["sec_url"] == EV["url"]
    assert r["quote"] == "[2024 | 2023] Total net sales | 391,035"
    golden.write_review_html(g, tmp_path / "r.html")
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "APPLE_2024_10K u34 (Item 8)" in page and "&#x27;" in page  # question text escaped


def text_row(**kw):
    r = row(id="s2-nr-01", category="narrative", question="On what date did X close?", answer="May 2, 2023", value=None, unit=None,
            scale=None, answer_variants=["2 May 2023"], verification={"method": "reading"})
    r.update(kw)
    return r


def test_text_categories_and_free_text_gold(tmp_path):
    nt = row(id="s2-nt-01", category="notes_table", verification={"method": "reading"})
    g = golden.load_golden(write(tmp_path, [text_row(), nt]))
    assert [q.category for q in g] == ["narrative", "notes_table"]
    assert g[0].value is None and g[0].answer_variants == ("2 May 2023",) and g[1].answer_variants == ()
    qs = golden.as_questions(g)
    assert qs[0].answer == "May 2, 2023" and qs[0].gold_pages == frozenset({("APPLE_2024_10K", 34)})
    out = tmp_path / "r.html"
    golden.write_review_html(g, out)
    assert "also: 2 May 2023" in out.read_text(encoding="utf-8")


@pytest.mark.parametrize("bad, msg", [
    ({"answer": "294"}, "parses as one number"),  # would be graded numerically, never judged
    ({"answer_variants": "2 May 2023"}, "list of non-empty strings"),
    ({"answer_variants": [""]}, "list of non-empty strings"),
    ({"value": "294", "answer": "294"}, "free-text golds"),
])
def test_text_row_validation(tmp_path, bad, msg):
    with pytest.raises(ValueError, match=msg):
        golden.load_golden(write(tmp_path, [text_row(**bad)]))


_ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent
_PUBLISHED = next((p for p in (_ROOT / "eval" / "golden" / "stage2-golden.jsonl", _ROOT / "data" / "golden" / "stage2-golden.jsonl")
                   if p.is_file()), None)


@pytest.mark.skipif(_PUBLISHED is None, reason="stage 2 golden set not present (eval/golden/ or data/golden/)")
def test_published_golden_set_v4_loads_and_matches_its_documented_counts():
    rows = golden.load_golden(_PUBLISHED)
    assert len(rows) == 146
    assert sum(r.answerable for r in rows) == 124 and sum(not r.answerable for r in rows) == 22
    qs = golden.as_questions(rows)
    assert all(q.gold_pages for q, r in zip(qs, rows, strict=True) if r.answerable)
