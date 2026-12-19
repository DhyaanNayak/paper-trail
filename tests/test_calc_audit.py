"""Calc audit classes on synthetic traces (hand-built to the trace row shape of `fa-rag run-numeric`; not captured)."""

import pytest

from filings_analyst.eval import calc_audit
from filings_analyst.eval.financebench import Evidence, Question
from filings_analyst.eval.metrics import parse_numbers
from filings_analyst.eval.predictions import Prediction
from filings_analyst.eval.scoring import score_run

CHUNKS = ["Net sales were 1,559.3 and 1,642.2 in 2019 and 2018; payment terms of 63.86 days. Rate 4.1%."]
QUESTION = "What is the ratio for FY2019 given 77 units?"


def call(cid, name, inp, value, is_error=False):
    return {"id": cid, "name": name, "input": inp, "value": value, "is_error": is_error}


def get_fact(cid, value):
    return call(cid, "get_fact", {"company": "X", "concept": "c", "period": "FY2019"}, value)


def calc(cid, expression, value):
    return call(cid, "calc", {"expression": expression}, value)


def trace(calls, cited):
    return {"calls": calls, "final": {"numeric": True, "source_tool_calls": cited}}


def run(answer, calls, cited, chunks=CHUNKS, question=QUESTION):
    return calc_audit.classify(parse_numbers(answer)[-1], question, trace(calls, cited), chunks)


def test_a_get_fact_is_the_answer():
    assert run("1559.3", [get_fact("t1", "1559300000")], ["t1"]) == "A"


def test_b_operands_from_get_fact_and_chunk():
    calls = [get_fact("t1", "1559300000"), calc("t2", "(f1 + 1642.2) / 2", "1600.75")]
    assert run("1600.75", calls, ["t2"]) == "B"


def test_b_scale_only():
    calls = [get_fact("t1", "1559300000"), calc("t2", "f1 / 1000000", "1559.3")]
    assert run("1559.3", calls, ["t2"]) == "B"


def test_b_operand_from_question_and_prior_tool_output():
    calls = [get_fact("t1", "1559300000"), calc("t2", "f1 / 1e6", "1559.3"), calc("t3", "1559.3 * 77", "120066.1")]
    assert run("120066.1", calls, ["t3"]) == "B"


def test_c1_single_literal_quoted_from_chunk():
    assert run("63.86", [calc("t1", "63.86", "63.86")], ["t1"]) == "C1"


def test_c2_single_literal_found_nowhere():
    assert run("63.9", [calc("t1", "63.9", "63.9")], ["t1"]) == "C2"


def test_c2_not_laundered_by_rounding_to_a_chunk_number():
    # exact-digit rule: 63.8 does not match the chunk's 63.86 by prefix
    assert run("63.8", [calc("t1", "63.8", "63.8")], ["t1"]) == "C2"


def test_d_arithmetic_with_untraceable_operand():
    calls = [get_fact("t1", "1559300000"), calc("t2", "(f1 + 1700.4) / 2", "1629.85")]
    assert run("1629.85", calls, ["t2"]) == "D"


def test_reference_operand_is_traced_like_a_prior_output():
    calls = [calc("t1", "1559.3 / 3", "519.7666666666666666666666666667"), calc("t2", "1642.2 / 3", "547.4"),
             calc("t3", "#1 - #2", "-27.6333333333333333333333333333")]
    assert run("-27.63", calls, ["t3"]) == "B"


def test_retyped_rounded_output_is_still_untraced():
    calls = [calc("t1", "1559.3 / 3", "519.7666666666666666666666666667"), calc("t2", "1642.2 / 3", "547.4"),
             calc("t3", "519.7667 - 547.4", "-27.6333")]
    assert run("-27.63", calls, ["t3"]) == "D"


def test_e_calc_without_literal():
    assert run("1", [calc("t1", "1", "1")], ["t1"]) == "E"


def test_e_no_cited_call_matches():
    assert run("5", [calc("t1", "1559.3", "1559.3")], ["t1"]) == "E"


def test_small_integer_and_power_of_ten_constants_are_exempt():
    # 04103 shape: operands traced, only the averaging /2 and a scale constant are not in the text
    calls = [get_fact("t1", "1559300000"), calc("t2", "365 * ((1559.3 + 1642.2) / 2) / 1000000 * 1000000", "584249.4")]
    chunks = CHUNKS + ["There are 365 days."]
    assert run("584249.4", calls, ["t2"], chunks) == "B"


def test_non_small_constant_must_be_traced():
    calls = [calc("t1", "365 * 1559.3", "569144.5")]
    assert run("569144.5", calls, ["t1"], CHUNKS) == "D"


def test_best_of_matching_cited_calls_wins():
    # 10130 shape: the real calc and a redundant calc("63.86"); with a laundered literal alongside, B still wins
    calls = [get_fact("t1", "1559300000"), calc("t2", "f1 / 1000000 * 2", "3118.6"), calc("t3", "3118.6", "3118.6")]
    assert run("3118.6", calls, ["t3", "t2"]) == "B"


def test_prior_tool_output_only_counts_if_earlier():
    calls = [calc("t1", "3118.6", "3118.6"), calc("t2", "1559.3 * 2", "3118.6")]
    assert run("3118.6", calls, ["t1"]) == "C2"


def q(qid, answer="9"):
    return Question(qid, "Co", "d", "t", "r", QUESTION, answer, "j", (Evidence("d", 0, "t"),))


def pred(qid, answer, abstained=False):
    return Prediction(qid, answer, abstained, (), None, None)


def scored(model_value):
    qs = [q("a"), q("b"), q("c")]
    preds = {"a": pred("a", "63.86"), "b": pred("b", model_value), "c": pred("c", None, abstained=True)}
    traces = {
        "a": trace([calc("t1", "63.86", "63.86")], ["t1"]),
        "b": trace([calc("t1", model_value, model_value)], ["t1"]),
        "c": {"calls": [], "final": None, "rounds": 1, "retries": 0, "outcome": "abstained"},
    }
    for t in traces.values():
        t.update(rounds=1, retries=0, outcome="answered")
    return qs, preds, traces, {qid: CHUNKS for qid in "abc"}


def test_scorecard_reports_audit_with_traces_and_chunks():
    qs, preds, traces, chunks = scored("63.9")
    card = score_run(qs, preds, None, traces, chunks)
    assert card.overall.calc_audit == {"A": 0, "B": 0, "C1": 1, "C2": 1, "D": 0, "E": 0}
    assert card.overall.model_computed_numeric == 1
    assert card.to_dict()["overall"]["model_computed_numeric"] == 1


def test_scorecard_without_traces_has_no_audit_keys():
    qs, preds, traces, chunks = scored("63.9")
    for card in (score_run(qs, preds), score_run(qs, preds, None, traces)):
        d = card.to_dict()
        assert "calc_audit" not in d["overall"] and "model_computed_numeric" not in d["overall"]
        assert all("calc_audit" not in g for g in d["by_question_type"].values())


@pytest.mark.parametrize("counts,expected", [({"C2": 0, "D": 0}, 0), ({"C2": 2, "D": 1}, 3)])
def test_model_computed_is_c2_plus_d(counts, expected):
    assert calc_audit.model_computed({**calc_audit.empty_counts(), **counts}) == expected
