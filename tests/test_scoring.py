import json
from pathlib import Path

import pytest

from filings_analyst.eval.financebench import Document, Evidence, Question, load_questions
from filings_analyst.eval.metrics import NumericResult
from filings_analyst.eval.predictions import (
    Prediction,
    load_predictions,
    oracle_predictions,
    parse_prediction,
    write_predictions,
)
from filings_analyst.eval.scoring import score_run


def q(qid, qtype, answer, page):
    return Question(qid, "Co", "d", qtype, "r", "?", answer, "j", (Evidence("d", page, "t"),))


def pred(qid, answer, pages, abstained=False, cost=None, lat=None):
    return Prediction(qid, answer, abstained, tuple(("d", p) for p in pages), cost, lat)


def test_missing_predictions_count_and_zero_recall():
    qs = [q("a", "t1", "100", 1), q("b", "t1", "Yes", 2), q("c", "t2", "5", 3)]
    card = score_run(qs, {"a": pred("a", "100", [1], cost=0.5, lat=2.0)})
    o = card.overall
    assert (o.n, o.correct, o.missing_prediction, o.n_numeric_gradable) == (3, 1, 2, 2)
    assert o.accuracy_numeric == 0.5
    assert o.recall_at_1 == pytest.approx(1 / 3)
    assert o.total_cost_usd == 0.5 and o.median_latency_s == 2.0
    assert card.by_question_type["t2"].recall_at_10 == 0.0
    assert card.by_question_type["t2"].missing_prediction == 1


def test_abstained_and_judge_counted_separately():
    qs = [q("a", "t", "100", 1), q("b", "t", "Yes", 2), q("c", "t", "7", 3)]
    card = score_run(qs, {
        "a": pred("a", None, [], abstained=True),
        "b": pred("b", "yes", [2]),
        "c": pred("c", "8", [3]),
    })
    o = card.overall
    assert (o.abstained, o.needs_judge, o.incorrect, o.correct) == (1, 1, 1, 0)
    assert o.accuracy_numeric == 0.0


def test_unknown_prediction_raises():
    with pytest.raises(ValueError):
        score_run([q("a", "t", "1", 1)], {"zzz": pred("zzz", "1", [1])})


def test_bad_prediction_rows():
    good = {"financebench_id": "a", "answer": None, "abstained": False,
            "retrieved": [{"doc_name": "d", "page": 0}], "cost_usd": None, "latency_s": None}
    parse_prediction(good, "w")
    for bad in (
        {**good, "extra": 1}, {**good, "abstained": "no"}, {**good, "retrieved": [{"doc_name": "d", "page": -1}]},
        {**good, "cost_usd": -1}, {k: v for k, v in good.items() if k != "answer"},
    ):
        with pytest.raises(ValueError):
            parse_prediction(bad, "w")


ROOT = Path(__file__).resolve().parent.parent / "data" / "financebench"


@pytest.mark.skipif(not ROOT.is_dir(), reason="data/financebench absent")
def test_oracle_on_real_data():
    qs = load_questions(ROOT)
    assert len(qs) == 150
    card = score_run(qs, {p.id: p for p in oracle_predictions(qs)})
    o = card.overall
    assert o.recall_at_5 == 1.0 and o.recall_at_1 > 0
    assert o.recall_at_10 == 1.0 and o.hit_at_10 == 1.0 and o.mrr == 1.0
    assert o.accuracy_numeric == 1.0 and o.incorrect == 0 and o.missing_prediction == 0


def _doc(name):
    return Document(name, "Co", "s", "10K", 2020, "l")


def _write(tmp_path, rows):
    f = tmp_path / "p.jsonl"
    f.write_text("".join(r if isinstance(r, str) else json.dumps(r) + "\n" for r in rows))
    return f


def _row(**kw):
    return {"financebench_id": "a", "answer": "1", "abstained": False,
            "retrieved": [{"doc_name": "d", "page": 0}], "cost_usd": None, "latency_s": None, **kw}


def test_load_predictions_gates(tmp_path):
    qs, docs = [q("a", "t", "1", 1)], [_doc("d")]
    assert set(load_predictions(_write(tmp_path, [_row()]), qs, docs)) == {"a"}
    bad = {
        "nan": '{"financebench_id": "a", "answer": null, "abstained": false, "retrieved": [], "cost_usd": NaN, "latency_s": null}\n',
        "inf": '{"financebench_id": "a", "answer": null, "abstained": false, "retrieved": [], "cost_usd": null, "latency_s": Infinity}\n',
        "ninf": '{"financebench_id": "a", "answer": null, "abstained": false, "retrieved": [], "cost_usd": -Infinity, "latency_s": null}\n',
        "huge": '{"financebench_id": "a", "answer": null, "abstained": false, "retrieved": [], "cost_usd": 1e999, "latency_s": null}\n',
        "doc": json.dumps(_row(retrieved=[{"doc_name": "zzz", "page": 0}])) + "\n",
        "empty": "",
        "blank": "\n\n",
    }
    for row in bad.values():
        with pytest.raises(ValueError):
            load_predictions(_write(tmp_path, [row]), qs, docs)


def test_unknown_doc_error_names_row(tmp_path):
    f = _write(tmp_path, [_row(), _row(financebench_id="b", retrieved=[{"doc_name": "zzz", "page": 0}])])
    with pytest.raises(ValueError, match=r":2: .*zzz"):
        load_predictions(f, [q("a", "t", "1", 1), q("b", "t", "1", 1)], [_doc("d")])


def test_cost_latency_only_when_fully_reported():
    qs = [q("a", "t", "1", 1), q("b", "t", "1", 1), q("c", "t", "1", 1)]
    part = score_run(qs, {"a": pred("a", "1", [1], cost=1.0, lat=1.0), "b": pred("b", "1", [1])}).overall
    assert (part.n_cost_reported, part.n_latency_reported) == (1, 1)
    assert part.total_cost_usd is None and part.mean_cost_usd is None
    assert part.median_latency_s is None and part.p95_latency_s is None
    full = score_run(qs, {"a": pred("a", "1", [1], cost=1.0, lat=1.0), "b": pred("b", "1", [1], cost=3.0, lat=3.0)}).overall
    assert (full.n_cost_reported, full.total_cost_usd, full.mean_cost_usd, full.median_latency_s) == (2, 4.0, 2.0, 2.0)
    none = score_run(qs, {}).overall
    assert none.total_cost_usd is None and none.n_cost_reported == 0


def test_question_unit_threaded_through_score_run():
    qs = [Question("a", "Co", "d", "t", "r", "Capex (in USD millions)?", "$1846.00", "j", (Evidence("d", 1, "t"),))]
    assert score_run(qs, {"a": pred("a", "$1.846B", [1])}).overall.correct == 1
    assert score_run(qs, {"a": pred("a", "$1,846 billion", [1])}).overall.correct == 0


def test_table_labels_numeric_accuracy():
    from filings_analyst.eval.cli import format_table
    card = score_run([q("a", "t", "1", 1)], {"a": pred("a", "1", [1])})
    table = format_table({"overall": card.overall})
    assert "acc(numeric)" in table and "nGrad" in table
    assert "accuracy_numeric" in card.to_dict()["overall"] and "n_numeric_gradable" in card.to_dict()["overall"]


def _write_data(tmp_path, q_row, root_docs=("d",)):
    (tmp_path / "data").mkdir()
    (tmp_path / "pdfs").mkdir()
    for n in root_docs:
        (tmp_path / "pdfs" / f"{n}.pdf").write_bytes(b"x")
    text = q_row if isinstance(q_row, str) else json.dumps(q_row)
    (tmp_path / "data" / "financebench_open_source.jsonl").write_text(text + "\n")


def _qrow(**kw):
    ev = {"evidence_text": "t", "doc_name": "d", "evidence_page_num": 0}
    return {"financebench_id": "a", "company": "Co", "doc_name": "d", "question_type": "t",
            "question": "?", "answer": "1", "evidence": [ev], **kw}


def test_loader_gates(tmp_path):
    _write_data(tmp_path, _qrow())
    assert len(load_questions(tmp_path)) == 1


@pytest.mark.parametrize("bad_doc", ["../x", "a/b", "a\\b", "/abs", "C:\\x", "..", "a b", "a\nb", "a;b", ""])
def test_loader_rejects_unsafe_doc_names(tmp_path, bad_doc):
    _write_data(tmp_path, _qrow(doc_name=bad_doc))
    with pytest.raises(ValueError, match="unsafe doc_name"):
        load_questions(tmp_path)
    ev = {"evidence_text": "t", "doc_name": bad_doc, "evidence_page_num": 0}
    _write_data_again = tmp_path / "data" / "financebench_open_source.jsonl"
    _write_data_again.write_text(json.dumps(_qrow(evidence=[ev])) + "\n")
    with pytest.raises(ValueError, match="unsafe doc_name"):
        load_questions(tmp_path)


def test_loader_rejects_non_list_evidence_and_duplicate_keys(tmp_path):
    _write_data(tmp_path, _qrow(evidence={"evidence_text": "t"}))
    with pytest.raises(ValueError, match="evidence must be a list"):
        load_questions(tmp_path)
    (tmp_path / "data" / "financebench_open_source.jsonl").write_text(
        json.dumps(_qrow()).replace('"answer": "1"', '"answer": "1", "answer": "2"') + "\n")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_questions(tmp_path)


def _score_cli(monkeypatch, tmp_path, extra):
    from filings_analyst.eval import cli

    qs = [q("a", "t", "1", 1), q("b", "t", "1", 1), q("c", "t", "1", 1)]
    preds = {"a": pred("a", "1", [1]), "b": pred("b", "1", [2]), "c": pred("c", "1", [1])}
    monkeypatch.setattr(cli, "load_questions", lambda root: qs)
    monkeypatch.setattr(cli, "load_documents", lambda root: {})
    monkeypatch.setattr(cli, "load_predictions", lambda path, questions, docs: preds)
    out = tmp_path / "r.json"
    cli.main(["score", "--predictions", "p", "--out", str(out), *extra])
    return json.loads(out.read_text(encoding="utf-8"))


def test_score_cli_split_file_adds_splits(monkeypatch, tmp_path):
    split = tmp_path / "s.json"
    split.write_text(json.dumps({"dev": ["a", "b"], "test": ["c"]}), encoding="utf-8")
    res = _score_cli(monkeypatch, tmp_path, ["--split-file", str(split)])
    assert res["overall"]["n"] == 3
    assert res["splits"]["dev"]["overall"]["n"] == 2
    assert res["splits"]["dev"]["overall"]["recall_at_10"] == 0.5
    assert res["splits"]["test"]["overall"]["n"] == 1
    assert res["splits"]["test"]["overall"]["recall_at_10"] == 1.0


def test_score_cli_without_split_file_unchanged(monkeypatch, tmp_path):
    assert "splits" not in _score_cli(monkeypatch, tmp_path, [])


def test_score_run_reads_result_not_prose_when_present():
    qs = [q("a", "t", "12.5%", 1), q("b", "t", "12.5%", 1)]
    good = NumericResult("12.5", "percent", "units", "t1")
    preds = {
        "a": Prediction("a", "up 3 points from 9.5 in 2021", False, (("d", 1),), None, None, good),  # prose last number is wrong
        "b": Prediction("b", "12.5%", False, (("d", 1),), None, None, NumericResult("9.5", "percent", "units", "t1")),
    }
    o = score_run(qs, preds).overall
    assert (o.correct, o.incorrect) == (1, 1)
    assert score_run(qs, {"a": pred("a", "up 3 points from 9.5 in 2021", [1])}).overall.correct == 0  # old rows: prose


def test_result_key_is_optional_validated_and_round_trips(tmp_path):
    qs, docs = [q("a", "t", "1", 1)], [_doc("d")]
    res = {"value": "12.5", "unit": "percent", "scale": "units", "source_call": "t1"}
    loaded = load_predictions(_write(tmp_path, [_row(result=res)]), qs, docs)
    assert loaded["a"].result == NumericResult("12.5", "percent", "units", "t1")
    assert load_predictions(_write(tmp_path, [_row(result=None)]), qs, docs)["a"].result is None
    assert load_predictions(_write(tmp_path, [_row()]), qs, docs)["a"].result is None
    for bad in ({**res, "unit": "dollars"}, {**res, "value": "12,5"}, {"value": "1"}, "12.5"):
        with pytest.raises(ValueError):
            load_predictions(_write(tmp_path, [_row(result=bad)]), qs, docs)
    out = tmp_path / "out.jsonl"
    write_predictions(out, list(loaded.values()))
    assert load_predictions(out, qs, docs) == loaded
    write_predictions(out, [pred("a", "1", [1])])
    assert "result" not in json.loads(out.read_text())


def test_calc_audit_rebuilds_chunks_with_the_runs_min_chars(tmp_path, monkeypatch):
    # w5 runs indexed with --min-chars 300; rebuilding with 0 split merged chunks and misclassed C1 as C2
    import argparse
    import json as _json

    from filings_analyst.eval import cli as eval_cli

    retrieval = tmp_path / "p.retrieval.jsonl"
    retrieval.write_text(_json.dumps({"financebench_id": "q", "hits": [{"chunk_id": "c"}]}) + "\n", encoding="utf-8")
    seen = {}

    def fake_build(*a):
        seen["min_chars"] = a[-1]
        return [argparse.Namespace(id="c", text="merged 29,432")]

    monkeypatch.setattr(eval_cli.corpus_build, "build_chunks", fake_build)
    args = argparse.Namespace(retrieval=retrieval, predictions=tmp_path / "p", root="r", cache=tmp_path,
                              size=1500, overlap=200, chunker="template", min_chars=300)
    assert eval_cli._chunk_texts(args, [])["q"] == ["merged 29,432"] and seen["min_chars"] == 300


def test_score_run_gold_padding_changes_numeric_verdicts_only():
    from filings_analyst.eval.financebench import Evidence, Question
    from filings_analyst.eval.predictions import Prediction
    from filings_analyst.eval.scoring import score_run

    ev = (Evidence("d", 1, "t"),)
    qs = [
        Question("n1", "Co", "d", "t", None, "Capex (in USD millions)?", "$4321.00", None, ev),
        Question("t1", "Co", "d", "t", None, "Did it grow?", "Yes, it grew.", None, ev),
    ]
    preds = {
        "n1": Prediction("n1", "$4,321.4 million", False, (("d", 1),), None, None),
        "t1": Prediction("t1", "No.", False, (("d", 1),), None, None),
    }
    strict = score_run(qs, preds, {"t1": False})
    tolerant = score_run(qs, preds, {"t1": False}, gold_padding="tolerant")
    assert (strict.overall.correct, tolerant.overall.correct) == (0, 1)
    assert strict.overall.n_judged == tolerant.overall.n_judged == 1
    assert tolerant.overall.incorrect == 1  # the judged answer keeps its verdict


def test_padding_rescore_covers_every_ablation_row_and_the_tolerant_column_is_stored():
    import json
    from pathlib import Path

    from filings_analyst.eval import padding_rescore

    doc = json.loads((Path(__file__).resolve().parent.parent / "results" / "w8-ablation.json").read_text(encoding="utf-8"))
    assert {r["id"] for r in doc["rows"]} == set(padding_rescore.RUNS)
    for r in doc["rows"]:
        assert r["tolerant"], r["id"]
        for name, block in r["tolerant"].items():  # tolerant can only add correct numeric answers
            assert block["correct"] >= round(r[name]["accuracy"] * block["n"]), (r["id"], name)
    h = doc["gold_padding_tolerant"]["headline"]
    assert h["strict"]["all"]["accuracy"] == next(r for r in doc["rows"] if r["id"] == "headline")["all"]["accuracy"]
