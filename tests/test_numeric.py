"""Tool-using answerer: conversation loop, the numeric rule, scoring of the tool path. The SDK boundary is faked; no network or DB."""

import datetime
import json
from decimal import Decimal
from types import SimpleNamespace as NS

import pytest

from filings_analyst import budget
from filings_analyst.eval.financebench import Evidence, Question
from filings_analyst.eval.metrics import NumericResult
from filings_analyst.eval.predictions import Prediction
from filings_analyst.eval.scoring import score_run
from filings_analyst.rag import cli, numeric, numeric_check
from filings_analyst.xbrl.facts import Found, NotFound

USAGE = NS(input_tokens=1000, output_tokens=100)


def res(value, source, unit="currency", scale="units"):
    return {"value": value, "unit": unit, "scale": scale, "source_call": source}


def final(answer="", abstained=False, numeric_=False, sources=(), result=None):
    text = json.dumps({
        "answer": answer, "abstained": abstained, "numeric": numeric_, "source_tool_calls": list(sources), "result": result,
    })
    return NS(stop_reason="end_turn", content=[NS(type="text", text=text)], usage=USAGE)


def tool_use(*calls):
    return NS(stop_reason="tool_use", usage=USAGE, content=[
        NS(type="tool_use", id=i, name=n, input=a) for i, n, a in calls])


class FakeMessages:
    def __init__(self, script):
        self.script, self.requests = list(script), []

    def create(self, **req):
        self.requests.append({**req, "messages": list(req["messages"])})
        return self.script.pop(0)


def found(value="383285000000"):
    return Found(Decimal(value), "USD", datetime.date(2021, 9, 26), datetime.date(2022, 9, 24), 2022, "FY", "10-K",
                 "0000320193-22-000108", datetime.date(2022, 10, 28), "CY2022", "us-gaap:Revenues", "fiscal")


def facts_ok(company, concept, period, as_of):
    return found()


def run(script, fact_fn=facts_ok, limit=10.0):
    client = NS(messages=FakeMessages(script))
    params = numeric.build_params("What was revenue in FY2022?", [], "")
    return numeric.answer_question(client, "q1", params, fact_fn, numeric.SpendGuard(limit)), client.messages.requests


GET = ("t1", "get_fact", {"company": "AAPL", "concept": "revenue", "period": "FY2022"})
CALC = ("t2", "calc", {"expression": "f1/1000000"})


def test_tool_loop_get_fact_then_calc_then_valid_answer():
    answer = final("Revenue was $383,285 million", numeric_=True, sources=["t2"], result=res("383285", "t2", scale="millions"))
    out, reqs = run([tool_use(GET), tool_use(CALC), answer])
    assert (out.abstained, out.answer, out.trace["outcome"]) == (False, "Revenue was $383,285 million", "answered")
    assert out.result == NumericResult("383285", "currency", "millions", "t2")
    assert (out.trace["rounds"], out.trace["retries"], len(reqs)) == (2, 0, 3)
    assert [(c["id"], c["name"], c["value"]) for c in out.trace["calls"]] == [("t1", "get_fact", "383285000000"), ("t2", "calc", "383285")]
    assert json.loads(out.trace["calls"][0]["output"])["name"] == "f1"
    last = reqs[2]["messages"][-1]["content"][0]
    assert last["type"] == "tool_result" and last["tool_use_id"] == "t2" and not last["is_error"]
    assert "tool_choice" not in reqs[2]
    assert out.cost_usd > 0 and out.trace["usage"][0]["input"] == 1000


def test_prompt_caching_marks_system_tools_and_excerpts():
    p = numeric.build_params("q", [], "")
    assert p["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert p["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert p["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_calc_only_params_have_no_get_fact_tool_or_prompt_mention():
    p = numeric.build_params("q", [], "", get_fact=False)
    assert [t["name"] for t in p["tools"]] == ["calc"] and p["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    prompt = p["system"][0]["text"]
    assert "get_fact" not in prompt and numeric.PROMPT_VERSION_CALC_ONLY in prompt and "get_fact" not in json.dumps(p["tools"])
    both = numeric.build_params("q", [], "")
    assert [t["name"] for t in both["tools"]] == ["get_fact", "calc"] and both["system"][0]["text"] == numeric.SYSTEM_PROMPT
    client = NS(messages=FakeMessages([final("", abstained=True)]))
    out = numeric.answer_question(client, "q1", p, facts_ok, numeric.SpendGuard(10.0))
    assert (out.trace["tools"], out.trace["prompt_version"]) == (["calc"], numeric.PROMPT_VERSION_CALC_ONLY)


def test_thinking_blocks_are_passed_back_with_the_tool_results():
    thinking = NS(type="thinking", model_dump=lambda exclude_none: {"type": "thinking", "thinking": "hm", "signature": "sig"})
    first = tool_use(GET)
    first.content.insert(0, thinking)
    _, reqs = run([first, final("", abstained=True)])
    assert reqs[1]["messages"][-2]["content"][0] == {"type": "thinking", "thinking": "hm", "signature": "sig"}


def test_round_cap_forces_an_answer_without_tools():
    loop = [tool_use((f"t{i}", "calc", {"expression": "1+1"})) for i in range(numeric.MAX_TOOL_ROUNDS)]
    out, reqs = run([*loop, final("Two", numeric_=False)])
    assert out.trace["rounds"] == numeric.MAX_TOOL_ROUNDS and out.answer == "Two"
    assert all("tool_choice" not in r for r in reqs[:-1]) and reqs[-1]["tool_choice"] == {"type": "none"}


def test_tool_use_after_the_cap_is_an_error_not_an_answer():
    loop = [tool_use((f"t{i}", "calc", {"expression": "1+1"})) for i in range(numeric.MAX_TOOL_ROUNDS + 1)]
    out, _ = run(loop)
    assert out.error and out.abstained and out.trace["outcome"] == "error"


def test_numeric_answer_without_tool_call_is_retried_then_abstained():
    out, reqs = run([final("Revenue was 383285", numeric_=True), final("Revenue was 383285", numeric_=True)])
    assert (out.abstained, out.answer, out.trace["outcome"], out.trace["retries"]) == (True, "", "abstained_after_rejection", 1)
    retry = reqs[1]["messages"][-1]
    assert retry["role"] == "user" and "rejected: no source_tool_calls cited" in retry["content"] and "calc" in retry["content"]


def test_numeric_answer_without_result_is_retried_with_that_reason():
    out, reqs = run([
        tool_use(GET, CALC), final("Revenue was 383285", numeric_=True, sources=["t2"]),
        final("Revenue was 383285", numeric_=True, sources=["t2"], result=res("383285", "t2", scale="millions")),
    ])
    assert "rejected: no result given" in reqs[2]["messages"][-1]["content"]
    assert not out.abstained and out.trace["retries"] == 1 and out.result is not None


def test_result_source_call_must_be_cited_and_mismatch_names_the_output():
    out, reqs = run([
        tool_use(GET, CALC),
        final("383285", numeric_=True, sources=["t2"], result=res("383285", "t1", scale="millions")),
        final("383285", numeric_=True, sources=["t2"], result=res("400000", "t2", scale="millions")),
    ])
    assert "result.source_call 't1' is not one of the cited ids ['t2']" in reqs[2]["messages"][-1]["content"]
    assert out.abstained and out.trace["outcome"] == "abstained_after_rejection"
    out, reqs = run([
        tool_use(GET, CALC),
        final("400000", numeric_=True, sources=["t2"], result=res("400000", "t2", scale="millions")),
        final("383285", numeric_=True, sources=["t2"], result=res("383285", "t2", scale="millions")),
    ])
    assert "does not match the output 383285 of call 't2'" in reqs[2]["messages"][-1]["content"]
    assert not out.abstained


def test_malformed_result_is_a_bad_payload():
    out, _ = run([final("5", numeric_=True, sources=["t1"], result={"value": "5"})])
    assert out.error == "bad answer payload" and out.abstained


def test_schema_and_prompt_ask_for_result():
    assert "result" in numeric._SCHEMA["required"] and "result" in numeric.SYSTEM_PROMPT
    assert numeric.PROMPT_VERSION in numeric.SYSTEM_PROMPT


def test_retry_can_succeed_through_calc():
    out, reqs = run([
        final("Revenue was 383285", numeric_=True),
        tool_use(("t1", "calc", {"expression": "383285"})),
        final("Revenue was 383285", numeric_=True, sources=["t1"], result=res("383285", "t1", scale="millions")),
    ])
    assert (out.abstained, out.trace["retries"], out.trace["rounds"]) == (False, 1, 1)
    assert out.trace["calls"][0]["attempt"] == 1 and len(reqs) == 3


def test_answer_parsing_as_a_number_is_enforced_even_if_not_flagged():
    out, _ = run([final("383,285", numeric_=False), final("383,285", numeric_=False)])
    assert out.abstained and out.trace["outcome"] == "abstained_after_rejection"


def test_cited_id_that_does_not_exist_is_rejected():
    out, reqs = run([tool_use(GET), final("383285000000", numeric_=True, sources=["nope"], result=res("383285000000", "nope")),
                     final("383285000000", numeric_=True, sources=["t1"], result=res("383285000000", "t1"))])
    assert "cited id 'nope' is not a get_fact/calc call" in reqs[2]["messages"][-1]["content"]
    assert not out.abstained and out.trace["retries"] == 1


def test_number_not_matching_cited_output_is_rejected():
    out, reqs = run([tool_use(GET), final("Revenue was $400,000 million", numeric_=True, sources=["t1"]),
                     final("Revenue was $400,000 million", numeric_=True, sources=["t1"])])
    assert "rejected: no result given" in reqs[2]["messages"][-1]["content"]
    assert out.abstained


def test_citing_a_failed_call_is_rejected():
    bad = ("t1", "calc", {"expression": "import os"})
    out, _ = run([tool_use(bad), final("5", numeric_=True, sources=["t1"]), final("5", numeric_=True, sources=["t1"])])
    assert out.abstained and out.trace["calls"][0]["is_error"]


def test_get_fact_not_found_is_a_tool_result_not_a_crash():
    nf = lambda company, concept, period, as_of: NotFound(company, concept, period, "no fact for that period")  # noqa: E731
    out, reqs = run([tool_use(GET), final("", abstained=True)], fact_fn=nf)
    call = out.trace["calls"][0]
    assert json.loads(call["output"]) == {"status": "not_found", "reason": "no fact for that period"} and call["value"] is None
    assert reqs[1]["messages"][-1]["content"][0]["tool_use_id"] == "t1" and out.abstained and out.error is None


def test_calc_error_is_surfaced_as_tool_error():
    out, reqs = run([tool_use(("t1", "calc", {"expression": "__import__('os')"})), final("", abstained=True)])
    result = reqs[1]["messages"][-1]["content"][0]
    assert result["is_error"] and result["content"].startswith("error:") and out.trace["calls"][0]["value"] is None


def test_calc_names_come_from_successful_get_fact_calls_only():
    nf = lambda *a: NotFound("c", "k", "p", "r")  # noqa: E731
    out, _ = run([tool_use(GET, ("t2", "calc", {"expression": "f1"})), final("", abstained=True)], fact_fn=nf)
    assert out.trace["calls"][1]["is_error"] and "unknown name 'f1'" in out.trace["calls"][1]["output"]


def test_malformed_tool_input_is_a_tool_error():
    out, _ = run([tool_use(("t1", "get_fact", {"company": 3})), tool_use(("t2", "nope", {})), final("", abstained=True)])
    assert [c["is_error"] for c in out.trace["calls"]] == [True, True]


def test_non_numeric_answer_passes_without_tools():
    out, reqs = run([final("The company grew mainly through acquisitions.")])
    assert (out.abstained, out.trace["outcome"], out.trace["rounds"], out.trace["calls"], len(reqs)) == (False, "answered", 0, [], 1)


def test_refusal_and_bad_json_are_errors_not_answers():
    out, _ = run([NS(stop_reason="refusal", content=[], usage=USAGE)])
    assert out.error == "stop_reason refusal" and out.abstained
    out, _ = run([NS(stop_reason="end_turn", content=[NS(type="text", text="not json")], usage=USAGE)])
    assert out.error == "invalid JSON"


def test_spend_guard_stops_new_calls():
    guard = numeric.SpendGuard(0.0)
    guard.add(0.01)
    with pytest.raises(numeric.BudgetExceeded):
        numeric.answer_question(NS(messages=FakeMessages([])), "q", numeric.build_params("q", [], ""), facts_ok, guard)


@pytest.mark.parametrize("answer, value, ok", [
    ("$383,285 million", "383285000000", True),
    ("383,285", "383285000000", True),            # bare number in the question's unit (millions)
    ("$383.3 billion", "383285000000", True),     # rounded to the stated digits
    ("383,286 million", "383285000000", False),
    ("6.2%", "0.0623", True),
    ("6.2%", "0.0623", True),
    ("6.5%", "0.0623", False),
    ("decreased by 5.0%", "-0.05", True),
    ("$2.13", "2.13", True),
    ("$2.13", "21.3", False),
])
def test_number_matching_allows_unit_scaling(answer, value, ok):
    calls = [{"id": "t", "name": "calc", "is_error": False, "value": value}]
    assert (numeric_check.check_numeric(answer, ["t"], calls) is None) is ok


def test_build_hint_is_free_and_needs_concept_and_period():
    h = numeric.build_hint("What was the revenue of 3M in FY2018?", ("3M",))
    assert "revenue" in h and "2018" in h and "3M" in h
    assert numeric.build_hint("What was revenue?", ()) == ""
    assert numeric.build_hint("Describe the strategy in 2018.", ()) == ""


def _q(qid, answer):
    return Question(qid, "Co", "d", "t", None, "?", answer, None, (Evidence("d", 0, "t"),))


def _p(qid, answer, abstained=False):
    return Prediction(qid, answer, abstained, (("d", 0),), 0.01, 1.0)


def _trace(qid, answer, flagged, sources, calls, outcome="answered", rounds=1):
    return {"financebench_id": qid, "rounds": rounds, "retries": 0, "outcome": outcome, "calls": calls,
            "final": {"answer": answer, "abstained": False, "numeric": flagged, "source_tool_calls": sources}}


def test_numeric_tool_call_rate_and_counts():
    ok_calls = [{"id": "a", "name": "get_fact", "is_error": False, "value": "5"},
                {"id": "b", "name": "calc", "is_error": False, "value": "5"}]
    qs = [_q(i, "5") for i in "abcdef"]
    preds = {
        "a": _p("a", "5"),                    # valid: cites calc b
        "b": _p("b", "Revenue was 5 dollars"),  # flagged numeric via the trace, valid: cites get_fact a
        "c": _p("c", "7"),                    # parses as a number, cites nothing: invalid
        "d": _p("d", "text only"),            # not numeric
        "e": _p("e", "", abstained=True),     # abstained: not an answer
        # f: no prediction at all
    }
    traces = {
        "a": _trace("a", "5", False, ["b"], ok_calls, rounds=2),
        "b": _trace("b", "Revenue was 5 dollars", True, ["a"], ok_calls),
        "c": _trace("c", "7", False, [], [], rounds=0),
        "d": _trace("d", "text only", False, [], [], rounds=0),
        "e": _trace("e", "", False, [], [], outcome="abstained_after_rejection", rounds=0),
    }
    o = score_run(qs, preds, None, traces).overall
    assert (o.numeric_answers, o.numeric_with_valid_tool_call) == (3, 2)
    assert o.numeric_tool_call_rate == pytest.approx(2 / 3)
    assert (o.get_fact_calls, o.calc_calls, o.tool_rounds, o.abstained_after_rejection) == (2, 2, 3, 1)


def test_rate_is_one_when_every_numeric_answer_cites_a_matching_call_and_none_without_traces():
    calls = [{"id": "a", "name": "calc", "is_error": False, "value": "5"}]
    qs = [_q("a", "5")]
    card = score_run(qs, {"a": _p("a", "5")}, None, {"a": _trace("a", "5", True, ["a"], calls)})
    assert card.overall.numeric_tool_call_rate == 1.0 and card.by_question_type["t"].numeric_tool_call_rate == 1.0
    plain = score_run(qs, {"a": _p("a", "5")})
    assert plain.overall.numeric_tool_call_rate is None
    no_numeric = score_run([_q("a", "yes")], {"a": _p("a", "no")}, None, {"a": _trace("a", "no", False, [], [], rounds=0)})
    assert no_numeric.overall.numeric_tool_call_rate is None


def test_a_trace_cannot_vouch_for_itself():
    # the recorded final cites an id whose output is a different number: scoring recomputes and refuses it
    calls = [{"id": "a", "name": "calc", "is_error": False, "value": "9"}]
    card = score_run([_q("a", "5")], {"a": _p("a", "5")}, None, {"a": _trace("a", "5", True, ["a"], calls)})
    assert card.overall.numeric_tool_call_rate == 0.0


def test_cli_run_numeric_direct_only_dry_run_and_live(tmp_path, monkeypatch, capsys, setup_cli):
    import anthropic

    cache, out = tmp_path / "cache", tmp_path / "preds.jsonl"
    base = ["run-numeric", "--root", "r", "--cache", str(cache), "--out", str(out)]
    cli.main(["index", "--root", "r", "--cache", str(cache)])
    monkeypatch.delenv("FA_NO_BATCH", raising=False)
    with pytest.raises(SystemExit, match="FA_NO_BATCH=1"):
        cli.main(base)
    monkeypatch.setenv("FA_NO_BATCH", "1")
    monkeypatch.setattr(anthropic, "Anthropic", lambda: pytest.fail("client constructed"))
    cli.main([*base, "--dry-run"])
    assert "requests: 2 questions" in capsys.readouterr().out and not out.exists()
    with pytest.raises(SystemExit, match="--max-requests"):
        cli.main(base)
    with pytest.raises(SystemExit, match="unknown --ids"):
        cli.main([*base, "--max-requests", "2", "--ids", "zzz"])

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class Always:
        def create(self, **req):
            return final("Mostly retail.")

    monkeypatch.setattr(cli.facts, "connect", lambda: Conn())
    monkeypatch.setattr(anthropic, "Anthropic", lambda: NS(messages=Always()))
    cli.main([*base, "--max-requests", "2", "--ids", "q1,q2"])
    rows = [json.loads(line) for line in (tmp_path / "preds.jsonl.trace.jsonl").read_text().splitlines()]
    assert [r["financebench_id"] for r in rows] == ["q1", "q2"] and rows[0]["outcome"] == "answered"
    assert len(out.read_text().splitlines()) == 2
    assert [e.kind for e in budget.load()] == ["numeric-answer"] and budget.spent() > 0

    # a question whose DB connect fails is recorded as a failure; the rest of the paid run is kept in .partial
    import psycopg

    def flaky():
        if not flaky.failed:
            flaky.failed = True
            raise psycopg.OperationalError("connection timeout expired")
        return Conn()
    flaky.failed = False
    out.unlink()
    monkeypatch.setattr(cli.batches, "SYNC_WORKERS", 1)
    monkeypatch.setattr(cli.facts, "connect", flaky)
    with pytest.raises(SystemExit):
        cli.main([*base, "--max-requests", "2", "--ids", "q1,q2"])
    text = capsys.readouterr().out
    assert "failed: 1 of 2" in text and "OperationalError" in text and not out.exists()
    partial = (tmp_path / "preds.jsonl.partial.jsonl").read_text().splitlines()
    assert len(partial) == 2 and [e.kind for e in budget.load()] == ["numeric-answer", "numeric-answer"]


@pytest.mark.parametrize("answer, value, result, ok", [
    # Dates and ratio notation are allowed. Multiple candidate figures require clarification.
    ("Margin was 12.5% in 2022", "0.125", ("12.5", "percent", "units"), True),
    ("up from 9.5% to 12.5% in FY2022", "12.5", ("12.5", "percent", "units"), False),
    ("2.5:1", "2.5", ("2.5", "ratio", "units"), True),
    ("current assets 5,000 and liabilities 2,000: 2.5 to 1", "2.5", ("2.5", "ratio", "units"), False),
    ("383.3 billion (2022: 394.3)", "383285000000", ("383.3", "currency", "billions"), False),
    ("383,285 million", "383285000000", ("383285", "currency", "millions"), True),
    ("383,285 billion", "383285000000", ("383285", "currency", "billions"), False),  # declared scale is exact, not any power of ten
    ("383,285 million", "383285", ("383285", "currency", "millions"), True),  # a calc that already scaled to the declared scale
    ("12.5%", "0.0623", ("12.5", "percent", "units"), False),
    ("12.5%", "0.125", ("12.5", "percent", "units"), True),
])
def test_check_numeric_checks_result_and_display(answer, value, result, ok):
    calls = [{"id": "t", "name": "calc", "is_error": False, "value": value}]
    r = NumericResult(result[0], result[1], result[2], "t")
    assert (numeric_check.check_numeric(answer, ["t"], calls, r) is None) is ok


def test_check_numeric_result_source_call_must_be_cited():
    calls = [{"id": "a", "name": "calc", "is_error": False, "value": "5"},
             {"id": "b", "name": "calc", "is_error": False, "value": "7"}]
    r = NumericResult("7", "count", "units", "b")
    assert "not one of the cited" in numeric_check.check_numeric("7", ["a"], calls, r)
    assert numeric_check.check_numeric("7", ["a", "b"], calls, r) is None
    reason = numeric_check.check_numeric("7", ["a"], calls, NumericResult("7", "count", "units", "a"))
    assert "does not match the output 5 of call 'a'" in reason


def test_check_numeric_scale_mismatch_is_named_in_the_retry_reason():
    calls = [{"id": "t", "name": "get_fact", "is_error": False, "value": "383285000000"}]
    reason = numeric_check.check_numeric("383285", ["t"], calls, NumericResult("383285", "currency", "billions", "t"))
    assert "does not match the output 383285000000 of call 't'" in reason and "scale mismatch" in reason
    assert numeric_check.check_numeric("383285", ["t"], calls, NumericResult("383285", "currency", "millions", "t")) is None
    wrong_value = numeric_check.check_numeric("400000", ["t"], calls, NumericResult("400000", "currency", "millions", "t"))
    assert "scale mismatch" not in wrong_value


def test_prompt_versions_and_reference_instructions():
    assert (numeric.PROMPT_VERSION, numeric.PROMPT_VERSION_CALC_ONLY) == ("numeric-v4", "numeric-v4-calc-only")
    for get_fact in (True, False):
        p = numeric.build_params("q", [], "", get_fact=get_fact)
        prompt = p["system"][0]["text"]
        assert "#3" in prompt and "sqrt" in prompt and "never retype" in prompt
        assert "#n" in p["tools"][-1]["description"] and "sqrt" in p["tools"][-1]["description"]
    assert "numeric-v4" in numeric.SYSTEM_PROMPT and "numeric-v2" not in numeric.SYSTEM_PROMPT


def test_references_resolve_at_full_precision_and_trace_records_operands():
    third = [tool_use(("t1", "calc", {"expression": "1/3"})), tool_use(("t2", "calc", {"expression": "#1 * 3 + sqrt(4) ** 2"}))]
    ans = final("5", numeric_=True, sources=["t2"], result=res("5", "t2"))
    out, reqs = run([*third, ans])
    c1, c2 = out.trace["calls"]
    assert json.loads(c1["output"])["ref"] == "#1" and json.loads(c2["output"])["ref"] == "#2"
    assert c2["input"]["expression"] == "#1 * 3 + sqrt(4) ** 2"  # as written
    assert c2["value"] == "5" and c2["resolved"] == {"#1": "0." + "3" * 50} and c1["resolved"] == {}
    # the operand is the evaluator's 50-digit value, not the 28-digit text the model was shown


def test_reference_counts_successful_calls_only_and_get_fact_shares_the_numbering():
    script = [tool_use(GET), tool_use(("t2", "calc", {"expression": "1 +"})), tool_use(("t3", "calc", {"expression": "#1 + #2"})),
              tool_use(("t4", "calc", {"expression": "#1 + 1"})), final("", abstained=True)]
    out, _ = run(script)
    g, bad, unknown, ok = out.trace["calls"]
    assert json.loads(g["output"])["ref"] == "#1" and bad["is_error"]
    assert unknown["is_error"] and "unknown reference #2" in unknown["output"] and unknown["value"] is None
    assert unknown["resolved"] == {}
    assert not ok["is_error"] and ok["value"] == "383285000001" and ok["resolved"] == {"#1": "383285000000"}
    assert json.loads(ok["output"])["ref"] == "#2"


@pytest.mark.parametrize("tool, result, display, valid", [
    ("50", "-50", "-50", False),
    ("-50", "50", "50", False),
    ("50", "50", "-50", False),
    ("50", "50", "999999", False),
    ("50", "50", "999999 or 50", False),
    ("50", "50", "−50", False),
    ("50", "50", "- 50", False),
    ("-50", "-50", "($50)", True),
    ("-50", "-50", "$-50", True),
    ("50", "50", "50%", False),
    ("50", "50", "$50 million", False),
    ("50", "50", "No amount", False),
    ("-49.97", "-50", "-50", True),
])
def test_signed_display(tool, result, display, valid):
    calls = [{"id": "t", "name": "calc", "is_error": False, "value": tool}]
    r = NumericResult(result, "currency", "units", "t")
    assert (numeric_check.check_numeric(display, ["t"], calls, r) is None) == valid


def test_legacy_trace_preserves_sign():
    assert numeric_check.check_numeric("-50", ["t"], [{"id": "t", "name": "calc", "is_error": False, "value": "50"}])


def test_scoring_rejects_contradictory_prose_even_if_unflagged():
    from dataclasses import replace

    calls = [{"id": "t", "name": "calc", "is_error": False, "value": "50"}]
    pred = replace(_p("a", "999999"), result=NumericResult("50", "currency", "units", "t"))
    trace = _trace("a", "999999", False, ["t"], calls)
    stats = score_run([_q("a", "50")], {"a": pred}, None, {"a": trace}).overall
    assert (stats.numeric_answers, stats.numeric_with_valid_tool_call) == (1, 0)
