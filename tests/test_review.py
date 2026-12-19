"""Review flags (rag.review), the verification call (rag.verify) and reviewer scoring (eval.review_eval). Pure; the
verifier's SDK boundary is faked."""

import json
from types import SimpleNamespace as NS

import pytest

from filings_analyst.eval import review_eval as R
from filings_analyst.eval.financebench import Evidence, Question
from filings_analyst.eval.predictions import Prediction
from filings_analyst.rag import review, verify


def call(i, name, value, expression=None, ref=None, fy=None, is_error=False, **inp):
    out = {"call_id": i, "ref": ref, "value" if name == "get_fact" else "result": value}
    if fy is not None:
        out["fy"] = fy
    return {"id": i, "name": name, "input": {"expression": expression} if expression else inp, "output": json.dumps(out),
            "is_error": is_error, "value": value, "resolved": {}}


def trace(answer, calls=(), evidence=(), numeric=False, result=None, sources=(), outcome="answered", **kw):
    return {
        "outcome": outcome, "calls": list(calls), "steps": kw.pop("steps", 2), "retries": kw.pop("retries", 0),
        "searches": kw.pop("searches", 0), "quotes_found": kw.pop("quotes_found", []), "rejections": kw.pop("rejections", []),
        "final": {"answer": answer, "abstained": outcome != "answered", "numeric": numeric, "result": result,
                  "source_tool_calls": list(sources), "evidence": list(evidence), "definition": None},
    }


def ev(quote, doc="D", page=1, tool_call=None):
    return {"quote": quote, "doc": doc, "page": page, "tool_call": tool_call}


PAGES = {("D", 1): ["Revenue was $1,200 million and net income $300 million in 2022."]}


# ---- review: helpers ----------------------------------------------------------

@pytest.mark.parametrize("expr,derived", [
    ("1234.5", False), ("#4", False), ("5466312/1000", False), ("#3*100", False), ("#1 / 1e6", False),
    ("round(#1, 2)", False), ("-23", False), ("#1/#2", True), ("(#1-#2)/#3", True), ("907-930", True),
    ("round(#1/#2, 3)", True), ("sqrt(#1)", True),
])
def test_computes_something(expr, derived):
    assert review.computes_something(expr) is derived


def test_source_chain_follows_refs_and_get_fact_names():
    calls = [
        call("g1", "get_fact", "100", ref="#1"), call("g2", "get_fact", "50", ref="#2"),
        call("c1", "calc", "2", "#1/#2", ref="#3"), call("c2", "calc", "4", "f1/25", ref="#4"),
        call("c3", "calc", "2", "#3", ref="#5"), call("x", "calc", None, "1/0", is_error=True),
    ]
    assert [c["id"] for c in review.source_chain(calls, ["c3"])] == ["g1", "g2", "c1", "c3"]
    assert [c["id"] for c in review.source_chain(calls, ["c2"])] == ["g1", "c2"]
    assert review.source_chain(calls, ["x", "nope"]) == []


def test_is_derived_through_a_restating_call():
    calls = [call("c1", "calc", "4", "1200/300", ref="#1"), call("c2", "calc", "4", "#1", ref="#2")]
    assert review.is_derived(calls, trace("x", calls, sources=["c2"])["final"])
    assert not review.is_derived(calls[1:], {"source_tool_calls": ["c2"], "evidence": []})


def test_figure_supported_allows_stated_rounding_and_scale():
    from decimal import Decimal as D
    assert review.figure_supported(D("4.3"), 1, {D("4312000000")})
    assert review.figure_supported(D("25"), 0, {D("0.2512")})  # percent of a fraction
    assert not review.figure_supported(D("4.4"), 1, {D("4312000000")})


def test_question_years_reads_years_and_fy_short_forms():
    assert review.question_years("FY22 vs fiscal 2021 and FY2023") == {2021, 2022, 2023}


# ---- review: signals ------------------------------------------------------------

def test_abstained_or_fallback_is_no_answer_and_flagged():
    for outcome in ("abstained", "fallback_token_budget", "error"):
        b = review.review_block(trace("not found", outcome=outcome), "What was revenue?", {})
        assert b["needs_careful_check"] and b["reasons"] == ["no_answer"]
    b = review.review_block({"outcome": "error", "final": None, "calls": []}, "q", {})
    assert b["signals"]["no_answer"]


def test_clean_supported_answer_is_not_flagged():
    t = trace("Revenue was $1,200 million [1].", evidence=[ev("Revenue was $1,200 million"), ev("rev", None, None, "g1")],
              calls=[call("g1", "get_fact", "1200000000", ref="#1", fy=2022)], numeric=True,
              result={"value": "1200", "unit": "currency", "scale": "millions", "source_call": "g1"}, sources=["g1"])
    b = review.review_block(t, "What was revenue in FY2022?", PAGES)
    assert not b["needs_careful_check"], b
    assert not any(b["signals"][s] for s in ("text_figure", "unsupported_calc_input", "unsupported_answer_figure",
                                             "mixed_periods", "period_not_asked", "few_citations"))


def test_text_figure_and_unsupported_calc_input():
    calls = [call("c1", "calc", "4", "1200/300", ref="#1")]
    t = trace("Ratio 4 [1][2].", calls, [ev("Revenue was $1,200 million"), ev("4", None, None, "c1")], numeric=True,
              result={"value": "4", "unit": "ratio", "scale": "units", "source_call": "c1"}, sources=["c1"])
    s = review.compute_signals(t, "q", PAGES)
    assert s["text_figure"] and not s["unsupported_calc_input"]  # 1200 and 300 are both on the cited page
    calls = [call("c1", "calc", "4.1", "1230/300", ref="#1")]
    t["calls"] = calls
    assert review.compute_signals(t, "q", PAGES)["unsupported_calc_input"]  # 1230 is nowhere


def test_unsupported_answer_figure_reads_only_cited_pages_and_tool_outputs():
    t = trace("Net income was $300 million on revenue of $1.2 billion [1].", evidence=[ev("net income"), ev("x", "D", 1)])
    assert not review.compute_signals(t, "q", PAGES)["unsupported_answer_figure"]  # both on the cited page (any scale)
    t = trace("Net income was $300 million, a 25% margin [1].", evidence=[ev("net income")])
    assert review.compute_signals(t, "q", PAGES)["unsupported_answer_figure"]  # 25% was computed in the model's head
    t["calls"] = [call("c1", "calc", "0.25", "300/1200", ref="#1")]
    assert not review.compute_signals(t, "q", PAGES)["unsupported_answer_figure"]  # a calc output supports it
    t = trace("Net income was $300 million [1].", evidence=[ev("net income", "D", 2)])
    assert review.compute_signals(t, "q", PAGES)["unsupported_answer_figure"]  # page 2 was not shown: nothing cited


def test_periods_signals():
    calls = [call("g1", "get_fact", "10", ref="#1", fy=2021), call("g2", "get_fact", "20", ref="#2", fy=2022),
             call("c1", "calc", "0.5", "#1/#2", ref="#3")]
    t = trace("Ratio 0.5 [1].", calls, [ev("0.5", None, None, "c1")], sources=["c1"])
    s = review.compute_signals(t, "What was the ratio in FY2022?", {})
    assert s["mixed_periods"] and s["period_not_asked"]
    s = review.compute_signals(t, "How did it change from 2021 to 2022?", {})
    assert not s["mixed_periods"] and not s["period_not_asked"]


def test_text_signals_hedge_caveat_verdict_ambiguous():
    t = trace("This counts only the Domestic segment; the figure is approximately 5 [1].", evidence=[ev("x"), ev("y")])
    s = review.compute_signals(t, "Does the company have a healthy quick ratio?", {})
    assert s["hedge"] and s["caveat"] and s["verdict_question"] and s["ambiguous_metric"]
    s = review.compute_signals(trace("Revenue rose [1].", evidence=[ev("x")]), "What drove revenue?", {})
    assert not (s["hedge"] or s["caveat"] or s["verdict_question"] or s["ambiguous_metric"]) and s["few_citations"]


def test_retried_ignores_definition_only_retries():
    t = trace("x [1]", evidence=[ev("x")], retries=1, rejections=["definition: missing"])
    assert not review.compute_signals(t, "q", {})["retried"]
    t["rejections"] = ["citation: no marker"]
    assert review.compute_signals(t, "q", {})["retried"]
    t["rejections"] = []  # old traces without rejections
    assert review.compute_signals(t, "q", {})["retried"]


def test_flag_signals_are_known_and_operating_points_nest():
    known = set(review.SIGNALS) | set(verify.SIGNALS)
    assert all(set(v) <= known for v in review.OPERATING_POINTS.values())
    assert set(review.CODE_ONLY) < set(review.WITH_VERIFIER) < set(review.BROAD)
    assert review.FLAG_SIGNALS == review.WITH_VERIFIER


# ---- verify ----------------------------------------------------------------------

def reply(payload, stop="end_turn"):
    return NS(stop_reason=stop, content=[NS(type="text", text=json.dumps(payload))], usage=NS(input_tokens=2000, output_tokens=60))


def test_passages_cite_pages_and_the_call_chain():
    calls = [call("g1", "get_fact", "100", ref="#1", fy=2022, company="X", concept="revenue", period="FY2022"),
             call("c1", "calc", "50", "#1/2", ref="#2")]
    t = trace("Half [1][2]", calls, [ev("Revenue was"), ev("50", None, None, "c1")], sources=["c1"])
    ps = verify.passages_for(t, PAGES)
    assert [p[0] for p in ps] == ["passage", "tool_result", "tool_result"]
    assert ps[0][2] == PAGES[("D", 1)][0] and "concept=revenue" in ps[1][2] and "calc(#1/2)" in ps[2][2]
    params = verify.build_params("q <b>", "a", ps)
    content = params["messages"][0]["content"]
    assert "q &lt;b&gt;" in content and '<passage source="D p.1">' in content
    assert params["model"] == verify.MODEL and params["output_config"]["format"]["schema"]["required"]


def test_parse_message_and_signals():
    v = verify.parse_message(reply({"supported": "partly", "answers_question": True, "problem": "p"}), "k", "q1")
    assert v.signals() == {"verify_unsupported": True, "verify_off_question": False}
    assert verify.parse_message(reply({"supported": "maybe", "answers_question": True, "problem": ""}), "k", "q") == "bad verdict payload"
    assert verify.parse_message(reply({}, stop="max_tokens"), "k", "q") == "stop_reason max_tokens"


def test_verify_one_and_add_to_review():
    client = NS(messages=NS(create=lambda **req: reply({"supported": "yes", "answers_question": False, "problem": "segment only"})))
    t = trace("Revenue was $1,200 million [1].", evidence=[ev("Revenue"), ev("r", "D", 1)])
    t["review"] = review.review_block(t, "q", PAGES)
    v, usd, err = verify.verify_one(client, "q1", "q", t, PAGES)
    assert err is None and usd > 0 and v.answers_question is False
    block = verify.add_to_review(t["review"], v, usd, err, review.FLAG_SIGNALS)
    assert block["needs_careful_check"] and "verify_off_question" in block["reasons"]
    assert block["verify"]["problem"] == "segment only"
    failed = verify.add_to_review(t["review"], None, 0.0, "APIError: x", review.FLAG_SIGNALS)
    assert failed["needs_careful_check"] and failed["verify"]["error"] == "APIError: x"


def test_verify_cache_round_trip(tmp_path):
    v = verify.parse_message(reply({"supported": "yes", "answers_question": True, "problem": ""}), "k1", "q1")
    path = tmp_path / "v.jsonl"
    verify.append_cache(path, [v])
    assert verify.load_cache(path) == {"k1": v} and verify.load_cache(tmp_path / "none.jsonl") == {}
    a = verify.verify_key("m", "q", "a", [("passage", "D p.1", "t")])
    assert a != verify.verify_key("m", "q", "a2", [("passage", "D p.1", "t")]) and len(a) == 64


# ---- review_eval -------------------------------------------------------------------

def q(i, gold, question="What was it?"):
    return Question(i, "Co", "D", "metrics-generated", None, question, gold, None, (Evidence("D", 1, "t"),))


def pred(i, answer, abstained=False):
    return Prediction(i, answer, abstained, (("D", 1),), 0.0, 0.0)


def test_unpad_gold():
    assert R.unpad_gold("$4321.00") == "$4321" and R.unpad_gold("$5.60") == "$5.6" and R.unpad_gold("0.25") == "0.25"
    assert R.unpad_gold("1,200.50 million") == "1,200.5 million"


def test_outcome_default_and_lenient():
    qs = [q("a", "$4321.00"), q("b", "12"), q("c", "free text gold"), q("d", "5"), q(next(iter(R.LENIENT_JUDGE_IDS)), "text")]
    preds = {"a": pred("a", "$4321.4"), "b": pred("b", "12"), "c": pred("c", "something"), "d": pred("d", None, True),
             qs[4].id: pred(qs[4].id, "close")}
    verdicts = {"c": True, qs[4].id: False}
    d = R.outcomes(qs, preds, verdicts)
    assert d == {"a": "wrong", "b": "correct", "c": "correct", "d": "abstained", qs[4].id: "wrong"}
    le = R.outcomes(qs, preds, verdicts, lenient=True)
    assert le["a"] == "correct" and le[qs[4].id] == "correct" and le["d"] == "abstained"
    tw = R.threeway(d, list(d))
    assert (tw["correct"], tw["abstained"], tw["wrong"]) == (2, 1, 2) and tw["confident_wrong_rate"] == 2 / 5


def test_flag_metrics_counts_abstentions_as_flagged():
    oc = {"a": "correct", "b": "wrong", "c": "abstained", "d": "correct", "e": "wrong"}
    flagged = {"a": False, "b": True, "c": False, "d": True, "e": False}
    m = R.flag_metrics(oc, flagged, list(oc))
    assert m["flagged"] == 3 and m["flag_rate"] == 0.6
    assert m["not_correct"] == 3 and m["not_correct_flagged"] == 2 and m["share_wrong_answers_flagged"] == 0.5
    assert m["unflagged"] == 2 and m["accuracy_unflagged"] == 0.5 and m["accuracy_flagged"] == 1 / 3
    assert m["unflagged_wrong_ids"] == ["e"]


def test_greedy_path_adds_the_most_precise_signal_first():
    oc = {"a": "wrong", "b": "wrong", "c": "correct", "d": "correct"}
    sig = {i: dict.fromkeys(review.SIGNALS, False) for i in oc}
    sig["a"]["hedge"] = sig["b"]["hedge"] = True
    sig["a"]["caveat"] = sig["c"]["caveat"] = True
    path = R.greedy_path(oc, sig, list(oc), start=(), candidates=("caveat", "hedge"))
    assert path[1]["signals"] == ["hedge"] and path[1]["accuracy_unflagged"] == 1.0 and len(path) == 2


def test_page_texts_from_retrieval_rows():
    pages = R.page_texts_from({"q1": ["D:1:0", "D:1:1", "missing"]}, {"D:1:0": ("D", 1, "a"), "D:1:1": ("D", 1, "b")})
    assert pages == {"q1": {("D", 1): ["a", "b"]}}


def test_definition_stats_counts_derived_answers_and_definition_retries():
    calls = [call("c1", "calc", "4", "1200/300", ref="#1")]
    with_def = trace("Ratio 4 [1]", calls, [ev("4", None, None, "c1")], sources=["c1"])
    with_def["final"]["definition"] = "ratio = revenue / net income"
    no_def = trace("Ratio 4 [1]", calls, [ev("4", None, None, "c1")], sources=["c1"], rejections=["definition: missing"])
    plain = trace("Revenue was $1,200 million [1]", evidence=[ev("Revenue")])
    qs = [q("a", "4"), q("b", "4"), q("c", "1200")]
    s = R.definition_stats(qs, {"a": with_def, "b": no_def, "c": plain})
    assert s == {"answered_derived": 2, "with_definition": 1, "questions_with_definition_retry": 1}
