"""Local per-stage tracing (``filings_analyst.tracing``): tokens, cost and latency per stage, in the trace files only."""

import json
from types import SimpleNamespace as NS

import pytest
from test_agent import ev, final
from test_numeric import facts_ok, tool_use

from filings_analyst import tracing
from filings_analyst.rag import agent, cli, numeric
from filings_analyst.rag.corpus import Chunk


def test_stage_tracer_accumulates_calls_latency_tokens_and_cost():
    ticks = iter([0.0, 1.5, 2.0, 2.25])
    t = tracing.StageTracer(clock=lambda: next(ticks))
    with t.span("model"):
        pass
    with t.span("model"):
        pass
    t.add_usage("model", {"input": 10, "output": 2, "cache_read": 5}, 0.001)
    t.record("retrieve", 0.4)
    s = t.stages()
    assert s["model"] == {"calls": 2, "latency_s": 1.75, "input": 10, "output": 2, "cache_write": 0, "cache_read": 5, "cost_usd": 0.001}
    assert s["retrieve"]["calls"] == 1 and s["retrieve"]["latency_s"] == 0.4


def test_agent_trace_has_per_stage_rows_that_add_up():
    a0 = Chunk("docA", 0, 0, "Total revenue was $5.0 million in 2022.")
    script = [tool_use(("s1", "search", {"query": "revenue"})), tool_use(("c1", "calc", {"expression": "5.0"})),
              final("Revenue was positive [1]", evidence=[ev()])]
    client = NS(messages=type("M", (), {"create": lambda self, **r: script.pop(0)})())
    params = agent.build_params("What was revenue in FY2022?", [(a0, 1.0)], "")
    out = agent.answer_question(client, "q", params, [(a0, 1.0)], lambda q, c, y: ([(a0, 1.0)], "f"), facts_ok, numeric.SpendGuard(1.0))
    st = out.trace["stages"]
    assert st["model"]["calls"] == out.trace["steps"] == 3 and st["search"]["calls"] == 1 and st["calc"]["calls"] == 1
    usage = out.trace["usage"]
    assert st["model"]["input"] == sum(u["input"] for u in usage) and st["model"]["output"] == sum(u["output"] for u in usage)
    assert st["model"]["cost_usd"] == pytest.approx(out.cost_usd)
    assert all(v["latency_s"] >= 0 for v in st.values())
    s = agent.summarize([out.trace])["stages"]
    assert s["model"]["questions"] == 1 and s["model"]["cost_usd_per_question"] == pytest.approx(out.cost_usd)


def test_run_agent_writes_stages_with_the_initial_retrieval(tmp_path, monkeypatch, setup_cli):
    import anthropic

    cache, out = tmp_path / "cache", tmp_path / "preds.jsonl"
    cli.main(["index", "--root", "r", "--cache", str(cache)])
    monkeypatch.setenv("FA_NO_BATCH", "1")

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(cli.batches, "SYNC_WORKERS", 1)
    monkeypatch.setattr(cli.facts, "connect", lambda: Conn())
    monkeypatch.setattr(anthropic, "Anthropic", lambda: NS(messages=NS(
        create=lambda **req: final("Mostly retail [1]", evidence=[ev("revenue was 5 million", "docA", 0)]))))
    cli.main(["run-agent", "--root", "r", "--cache", str(cache), "--out", str(out), "--max-requests", "2"])
    rows = [json.loads(line) for line in (tmp_path / "preds.jsonl.trace.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and all(set(r["stages"]) == {"retrieve", "model"} for r in rows)
    assert all(r["stages"]["retrieve"]["calls"] == 1 and r["stages"]["model"]["calls"] == 1 for r in rows)
    stats = json.loads((tmp_path / "preds.jsonl.stats.json").read_text())
    assert stats["stages"]["retrieve"]["questions"] == 2


def test_local_exporter_is_the_trace_file_format(tmp_path):
    rows = [{"financebench_id": "q1", "stages": {}}, {"financebench_id": "q2"}]
    tracing.LocalJsonlExporter(tmp_path / "t.jsonl").export(rows)
    assert [json.loads(line) for line in (tmp_path / "t.jsonl").read_text(encoding="utf-8").splitlines()] == rows


def test_no_hosted_tracer_is_a_dependency():
    """FinanceBench data must not leave the machine: no Langfuse / OpenTelemetry exporter is installed or imported."""
    import pathlib
    import tomllib

    root = pathlib.Path(__file__).resolve().parent.parent
    deps = " ".join(tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]).lower()
    assert "langfuse" not in deps and "opentelemetry" not in deps
    src = " ".join(p.read_text(encoding="utf-8") for p in (root / "src").rglob("*.py")).lower()
    assert "import langfuse" not in src and "from langfuse" not in src
