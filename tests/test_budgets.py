"""Per-question budgets (build plan, "Budgets"), the paths test_agent.py does not already cover.

Already covered there: the step cap forcing an answer on the last step, a tool request at the cap ending with the
fixed fallback, the token budget stopping a call whose projected prompt (from usage) would cross it, a retry not sent
when no step is left. Added here: the token budget also projects tool-result text not yet billed and counts cache
reads/writes; every call carries the per-call output cap; the fixed fallback is the abstained, graded answer; the
run-level spend guard stops the loop between calls; the numeric path (no token cap) is bounded in calls per question.
"""

import json
from types import SimpleNamespace as NS

import pytest
from test_numeric import FakeMessages, facts_ok, tool_use

from filings_analyst.rag import agent, numeric
from filings_analyst.rag.corpus import Chunk

HIT = (Chunk("docA", 0, 0, "Total revenue was $5.0 million in 2022."), 1.0)


def final(usage):
    return NS(stop_reason="end_turn", usage=usage, content=[NS(type="text", text=json.dumps({
        "evidence": [{"quote": "Total revenue was $5.0 million", "doc": "docA", "page": 0, "tool_call": None}],
        "answer": "Revenue was positive [1]", "abstained": False, "numeric": False, "source_tool_calls": [], "result": None}))])


def run_agent(script, search, guard=None, **kw):
    client = NS(messages=FakeMessages(script))
    params = agent.build_params("What was revenue in FY2022?", [HIT], "")
    out = agent.answer_question(client, "q1", params, [HIT], search, facts_ok, guard or numeric.SpendGuard(10.0), **kw)
    return out, client.messages.requests


def test_token_budget_projects_a_large_tool_result_before_sending_it():
    """Usage so far is small, but the search result just added (~40k tokens of text) would push the next prompt past
    the budget: the call is not sent and the question ends with the fixed fallback."""
    small = NS(input_tokens=1000, output_tokens=50)
    huge = [(Chunk("docB", i, 0, "x " * 8000), 0.5) for i in range(10)]
    first = tool_use(("s1", "search", {"query": "everything"}))
    first.usage = small
    out, reqs = run_agent([first, final(small)], lambda q, c, y: (huge, "f"), max_tokens=30_000)
    assert len(reqs) == 1
    assert (out.answer, out.abstained, out.trace["outcome"]) == (agent.FALLBACK_MESSAGE, True, "fallback_token_budget")


def test_cache_reads_and_writes_count_toward_the_token_budget():
    cached = NS(input_tokens=100, output_tokens=50, cache_creation_input_tokens=20_000, cache_read_input_tokens=15_000)
    first = tool_use(("s1", "search", {"query": "q"}))
    first.usage = cached
    out, reqs = run_agent([first, final(cached)], lambda q, c, y: ([HIT], "f"), max_tokens=60_000)
    assert out.trace["tokens"] == 35_150 and len(reqs) == 1 and out.trace["outcome"] == "fallback_token_budget"


def test_every_call_carries_the_per_call_output_cap():
    usage = NS(input_tokens=100, output_tokens=10)
    loop = [tool_use((f"s{i}", "search", {"query": f"q{i}"})) for i in range(3)]
    for m in loop:
        m.usage = usage
    _, reqs = run_agent([*loop, final(usage)], lambda q, c, y: ([HIT], "f"))
    assert len(reqs) == 4 and all(r["max_tokens"] == agent.MAX_TOKENS for r in reqs)


def test_fixed_fallback_is_an_abstention_with_its_cost_recorded():
    usage = NS(input_tokens=100, output_tokens=10)
    loop = [tool_use((f"s{i}", "search", {"query": f"q{i}"})) for i in range(agent.MAX_STEPS)]
    for m in loop:
        m.usage = usage
    out, _ = run_agent(loop, lambda q, c, y: ([HIT], "f"))
    fixed = "No answer: the step or token budget for this question ran out before the answer was supported."
    assert out.answer == agent.FALLBACK_MESSAGE == fixed
    assert out.abstained and out.result is None and out.cost_usd > 0 and out.trace["steps"] == agent.MAX_STEPS


def test_run_spend_guard_stops_the_agent_loop_between_calls():
    pricey = NS(input_tokens=2_000_000, output_tokens=0)  # $0.20 at Haiku input price
    first = tool_use(("s1", "search", {"query": "q"}))
    first.usage = pricey
    guard = numeric.SpendGuard(0.01)
    with pytest.raises(numeric.BudgetExceeded):
        run_agent([first, final(pricey)], lambda q, c, y: ([HIT], "f"), guard=guard, max_tokens=10**9)
    assert guard.total_usd > 0.01


def test_numeric_path_is_bounded_in_calls_per_question():
    """run-numeric has no token budget; its bound is MAX_TOOL_ROUNDS per attempt, MAX_RETRIES retries, one forced answer
    per attempt. A model that never stops calling tools makes at most MAX_TOOL_ROUNDS + 1 calls, then the question errs."""
    endless = [tool_use((f"t{i}", "calc", {"expression": "1+1"})) for i in range(50)]
    client = NS(messages=FakeMessages(endless))
    out = numeric.answer_question(client, "q", numeric.build_params("q?", [HIT], ""), facts_ok, numeric.SpendGuard(10.0))
    assert len(client.messages.requests) == numeric.MAX_TOOL_ROUNDS + 1 and out.abstained and out.trace["outcome"] == "error"
    worst = (numeric.MAX_TOOL_ROUNDS + 1) * (numeric.MAX_RETRIES + 1)
    assert worst == 10 and all(r["max_tokens"] == numeric.MAX_TOKENS for r in client.messages.requests)
