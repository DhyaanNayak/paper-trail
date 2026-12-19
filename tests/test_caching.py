"""Prompt caching on every paid request path (build plan, "Caching"): the system prompt and the tool definitions carry
a cache breakpoint on every request actually sent, the cached prefix is identical across questions and across the
steps of a tool loop, and no request exceeds the API's four breakpoints. The SDK boundary is faked; no key needed.
The embedding side of the control (vectors cached by content hash) is tested in test_embed_cache.py."""

import json
from types import SimpleNamespace as NS

import pytest
from test_numeric import USAGE, FakeMessages, facts_ok, tool_use

from filings_analyst.eval import judge
from filings_analyst.rag import agent, answer, context, numeric
from filings_analyst.rag.corpus import Chunk

EPHEMERAL = {"type": "ephemeral"}
HITS = [(Chunk("ACME_2022_10K", 3, 0, "Revenue was $5.0 million."), 1.0)]
JOB = context.Job(Chunk("ACME_2022_10K", 3, 0, "Revenue was $5.0 million."), "Acme | FY2022 | 10-K", "page text")

# Every function that builds a paid request (Batches or direct Messages). A new paid path must be added here.
BUILDERS = {
    "single-pass answer": lambda q: answer.build_params(q, HITS),
    "numeric (get_fact + calc)": lambda q: numeric.build_params(q, HITS, ""),
    "numeric calc-only": lambda q: numeric.build_params(q, HITS, "", get_fact=False),
    "agent loop": lambda q: agent.build_params(q, HITS, ""),
    "judge": lambda q: judge.build_params(q, "5", "5.0", "claude-haiku-5-5"),
    "context lines": lambda q: context.build_params(JOB),
}


def breakpoints(req):
    return json.dumps(req).count('"cache_control"')


@pytest.mark.parametrize("name", list(BUILDERS))
def test_system_prompt_and_tools_carry_a_cache_breakpoint(name):
    p = BUILDERS[name]("What was revenue in FY2022?")
    assert p["system"][-1]["cache_control"] == EPHEMERAL
    if p.get("tools"):
        assert p["tools"][-1]["cache_control"] == EPHEMERAL  # the last tool caches every tool definition before it
        assert all("cache_control" not in t for t in p["tools"][:-1])
    assert breakpoints(p) <= 4


@pytest.mark.parametrize("name", [n for n in BUILDERS if n != "context lines"])
def test_cached_prefix_is_identical_across_questions(name):
    a, b = BUILDERS[name]("What was revenue in FY2022?"), BUILDERS[name]("What was net income in FY2019?")
    assert json.dumps(a["system"]) == json.dumps(b["system"]) and json.dumps(a.get("tools")) == json.dumps(b.get("tools"))


def test_every_request_of_the_agent_loop_keeps_the_breakpoints():
    script = [tool_use(("s1", "search", {"query": "revenue"})), tool_use(("g1", "get_fact", {"company": "AAPL", "concept": "revenue",
              "period": "FY2022"})), tool_use(("c1", "calc", {"expression": "#1"})),
              NS(stop_reason="end_turn", usage=USAGE, content=[NS(type="text", text=json.dumps({
                  "evidence": [{"quote": "x", "doc": None, "page": None, "tool_call": "c1"}],
                  "answer": "383285000000 [1]", "abstained": False,
                  "numeric": True, "source_tool_calls": ["c1"],
                  "result": {"value": "383285000000", "unit": "currency", "scale": "units", "source_call": "c1"}}))])]
    client = NS(messages=FakeMessages(script))
    params = agent.build_params("What was revenue in FY2022?", HITS, "")
    agent.answer_question(client, "q", params, HITS, lambda q, c, y: (HITS, "f"), facts_ok, numeric.SpendGuard(1.0))
    reqs = client.messages.requests
    assert len(reqs) == 4
    for r in reqs:
        assert r["system"][-1]["cache_control"] == EPHEMERAL and r["tools"][-1]["cache_control"] == EPHEMERAL
        assert json.dumps(r["system"]) == json.dumps(reqs[0]["system"]) and json.dumps(r["tools"]) == json.dumps(reqs[0]["tools"])
        assert r["messages"][-1]["content"][-1]["cache_control"] == EPHEMERAL  # conversation prefix re-read next step
        assert breakpoints(r) <= 4


def test_every_request_of_the_numeric_loop_keeps_the_breakpoints():
    script = [tool_use(("g1", "get_fact", {"company": "AAPL", "concept": "revenue", "period": "FY2022"})),
              NS(stop_reason="end_turn", usage=USAGE, content=[NS(type="text", text=json.dumps({
                  "answer": "383285000000", "abstained": False, "numeric": True, "source_tool_calls": ["g1"],
                  "result": {"value": "383285000000", "unit": "currency", "scale": "units", "source_call": "g1"}}))])]
    client = NS(messages=FakeMessages(script))
    numeric.answer_question(client, "q", numeric.build_params("What was revenue in FY2022?", HITS, ""), facts_ok, numeric.SpendGuard(1.0))
    for r in client.messages.requests:
        assert r["system"][-1]["cache_control"] == EPHEMERAL and r["tools"][-1]["cache_control"] == EPHEMERAL
        assert breakpoints(r) <= 4
