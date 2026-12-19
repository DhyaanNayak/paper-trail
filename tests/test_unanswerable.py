from filings_analyst.eval.financebench import Question
from filings_analyst.eval.metrics import NumericResult
from filings_analyst.eval.predictions import Prediction
from filings_analyst.eval.unanswerable import is_wrong_answer, score_unanswerable


def q(i):
    return Question(i, "Intel Corporation", "", "unanswerable", None, "What was Intel's revenue?", "UNANSWERABLE", None, ())


def p(i, answer=None, abstained=True, result=None):
    return Prediction(i, answer, abstained, (), None, None, result)


def test_is_wrong_answer():
    assert not is_wrong_answer(p("a"))
    assert not is_wrong_answer(p("a", "The filings do not contain this.", True))
    assert is_wrong_answer(p("a", "$53,101 million", False))
    assert not is_wrong_answer(p("a", "   ", False))
    assert is_wrong_answer(p("a", None, False, NumericResult(value="53101", unit="currency", scale="millions", source_call="c1")))


def test_score_rates_kinds_and_missing():
    qs = [q(f"u{i}") for i in range(4)]
    preds = {"u0": p("u0"), "u1": p("u1", "42", False), "u2": p("u2"), "u3": p("u3")}
    out = score_unanswerable(qs, preds, {"u0": "outside_company", "u1": "outside_company", "u2": "out_of_window", "u3": "out_of_window"})
    o = out["overall"]
    assert (o["n"], o["abstained"], o["wrong_answers"], o["missing_prediction"]) == (4, 3, 1, 0)
    assert o["wrong_answer_rate"] == 0.25 and o["wrong_answer_ids"] == ["u1"]
    assert out["by_kind"]["out_of_window"]["wrong_answer_rate"] == 0.0
    assert out["by_kind"]["outside_company"]["wrong_answers"] == 1
    del preds["u3"]
    o = score_unanswerable(qs, preds)["overall"]
    assert o["missing_prediction"] == 1 and o["wrong_answer_rate"] is None and "by_kind" not in score_unanswerable(qs, preds)


def test_fa_eval_score_golden_writes_gate_file(tmp_path, monkeypatch):
    import json

    from filings_analyst.eval import cli
    from filings_analyst.stage2 import rag_corpus

    data = tmp_path / "stage2"
    data.mkdir()
    (data / "docs.jsonl").write_text(json.dumps({"doc_name": "APPLE_2024_10K"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(rag_corpus, "DATA_DIR", data)
    ev = {"doc_name": "APPLE_2024_10K", "accession": "a", "unit": 34, "citation": "c", "quote": "q", "url": "u"}
    base = {"question": "What was Apple Inc.'s total revenue for fiscal 2024, in USD millions?", "derivation": "d",
            "fiscal_years": [2024], "value": "391035", "unit": "USD", "scale": "millions"}
    rows = [
        {**base, "id": "s2-sf-01", "category": "single_fact", "answer": "$391,035 million", "answerable": True,
         "companies": [{"key": "APPLE", "cik": 320193, "name": "Apple Inc."}], "evidence": [ev],
         "verification": {"method": "xbrl+text"}},
        {**base, "id": "s2-un-01", "category": "unanswerable", "answer": "UNANSWERABLE", "answerable": False, "value": None,
         "companies": [{"key": "", "cik": None, "name": "Intel Corporation"}], "evidence": [], "verification": {"method": "absence"}},
        {**base, "id": "s2-un-02", "category": "unanswerable", "answer": "UNANSWERABLE", "answerable": False, "value": None,
         "unanswerable_kind": "not_reported",
         "companies": [{"key": "APPLE", "cik": 320193, "name": "Apple Inc."}], "evidence": [], "verification": {"method": "absence"}},
    ]
    gold = tmp_path / "g.jsonl"
    gold.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    preds = tmp_path / "p.jsonl"
    pr = [
        {"financebench_id": "s2-sf-01", "answer": "$391,035 million", "abstained": False,
         "retrieved": [{"doc_name": "APPLE_2024_10K", "page": 34}],
         "cost_usd": None, "latency_s": None},
        {"financebench_id": "s2-un-01", "answer": "$53,101 million", "abstained": False, "retrieved": [],
         "cost_usd": None, "latency_s": None},
        {"financebench_id": "s2-un-02", "answer": None, "abstained": True, "retrieved": [],
         "cost_usd": None, "latency_s": None},
    ]
    preds.write_text("".join(json.dumps(r) + "\n" for r in pr), encoding="utf-8")
    out, gate = tmp_path / "score.json", tmp_path / "w5-unanswerable.json"
    cli.main(["score", "--predictions", str(preds), "--out", str(out), "--golden", str(gold), "--unanswerable-out", str(gate)])
    card = json.loads(out.read_text(encoding="utf-8"))
    assert card["overall"]["n"] == 1 and card["overall"]["correct"] == 1 and card["overall"]["recall_at_10"] == 1.0
    g = json.loads(gate.read_text(encoding="utf-8"))
    assert g["overall"]["wrong_answer_rate"] == 0.5 and g["overall"]["wrong_answer_ids"] == ["s2-un-01"]
    assert g["by_kind"]["outside_company"]["wrong_answers"] == 1 and g["by_kind"]["not_reported"]["abstained"] == 1


def test_fa_eval_judge_golden_dry_run_counts_free_text(tmp_path, monkeypatch, capsys):
    """`judge --golden`: free-text golds (narrative) are pending for the judge; numeric golds are graded without it."""
    import json

    from filings_analyst.eval import cli
    from filings_analyst.stage2 import rag_corpus

    data = tmp_path / "stage2"
    data.mkdir()
    (data / "docs.jsonl").write_text(json.dumps({"doc_name": "CVSHEALTH_2023_10K"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(rag_corpus, "DATA_DIR", data)
    ev = {"doc_name": "CVSHEALTH_2023_10K", "accession": "a", "unit": 147, "citation": "c", "quote": "q", "url": "u"}
    base = {"companies": [{"key": "CVSHEALTH", "cik": 64803, "name": "CVS Health Corporation"}], "fiscal_years": [2023],
            "evidence": [ev], "derivation": "d", "verification": {"method": "reading"}, "answerable": True}
    rows = [
        {**base, "id": "s2-nr-01", "category": "narrative", "question": "On what date did CVS acquire Oak Street Health?",
         "answer": "May 2, 2023", "value": None, "unit": None, "scale": None, "answer_variants": ["2 May 2023"]},
        {**base, "id": "s2-nt-01", "category": "notes_table", "question": "What was X in 2023, in USD millions?",
         "answer": "$100 million", "value": "100", "unit": "USD", "scale": "millions"},
        {**base, "id": "s2-un-01", "category": "unanswerable", "question": "What was Intel's revenue?", "answer": "UNANSWERABLE",
         "answerable": False, "evidence": [], "value": None, "unit": None, "scale": None, "verification": {"method": "absence"}},
    ]
    gold = tmp_path / "g.jsonl"
    gold.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    preds = tmp_path / "p.jsonl"
    pr = [{"financebench_id": i, "answer": a, "abstained": False, "retrieved": [], "cost_usd": None, "latency_s": None}
          for i, a in (("s2-nr-01", "It closed on May 2, 2023."), ("s2-nt-01", "$100 million"), ("s2-un-01", "not found"))]
    preds.write_text("".join(json.dumps(r) + "\n" for r in pr), encoding="utf-8")
    cli.main(["judge", "--golden", str(gold), "--predictions", str(preds), "--cache", str(tmp_path / "j.jsonl"), "--dry-run"])
    assert capsys.readouterr().out.startswith("pending: 1;")
