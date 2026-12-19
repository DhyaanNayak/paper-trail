"""Per-stage tracing kept on this machine: tokens, cost and latency per stage of a question, in the local trace files.

The build plan names Langfuse. It is not used: FinanceBench data is unlicensed and must not leave the machine, and a
hosted tracer would ship questions, excerpts and answers off it. Instead every question's trace row (the
``<out>.trace.jsonl`` files the runs already write) gains ``stages``: per stage (``retrieve``, ``model``, ``search``,
``get_fact``, ``calc``) the number of calls, wall-clock seconds, tokens (input, output, cache write, cache read) and
USD. Two small interfaces keep the door open: ``StageTracer`` is what the code records into, and ``TraceExporter`` is
where finished rows go; ``LocalJsonlExporter`` is the one in use. A Langfuse (or OpenTelemetry) exporter would
implement ``TraceExporter.export`` by mapping each row to a trace and each stage to a span, and should only be used
with data that may leave the machine.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

USAGE_KEYS = ("input", "output", "cache_write", "cache_read")


class StageTracer:
    """Accumulates per-stage counters for one question. ``clock`` is injectable for tests."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self.clock = clock
        self._stages: dict[str, dict[str, float]] = {}

    def _row(self, stage: str) -> dict[str, float]:
        return self._stages.setdefault(stage, {"calls": 0, "latency_s": 0.0, **dict.fromkeys(USAGE_KEYS, 0), "cost_usd": 0.0})

    @contextmanager
    def span(self, stage: str) -> Iterator[dict[str, float]]:
        """Time one call of ``stage``; the yielded row takes usage via ``add_usage``."""
        row = self._row(stage)
        start = self.clock()
        try:
            yield row
        finally:
            row["calls"] += 1
            row["latency_s"] += self.clock() - start

    def add_usage(self, stage: str, usage: dict[str, int], cost_usd: float) -> None:
        row = self._row(stage)
        for k in USAGE_KEYS:
            row[k] += usage.get(k, 0)
        row["cost_usd"] += cost_usd

    def record(self, stage: str, latency_s: float, calls: int = 1) -> None:
        """A stage timed elsewhere (e.g. the initial retrieval, done before the conversation starts)."""
        row = self._row(stage)
        row["calls"] += calls
        row["latency_s"] += latency_s

    def stages(self) -> dict[str, dict[str, float]]:
        return {k: dict(v) for k, v in self._stages.items()}


def merge_stage(trace: dict[str, Any], stage: str, latency_s: float, calls: int = 1) -> None:
    """Add a stage timed outside the conversation to a finished trace row (``stages`` is created if absent)."""
    stages = trace.setdefault("stages", {})
    row = stages.setdefault(stage, {"calls": 0, "latency_s": 0.0, **dict.fromkeys(USAGE_KEYS, 0), "cost_usd": 0.0})
    row["calls"] += calls
    row["latency_s"] += latency_s


def summarize_stages(traces: Iterable[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Per stage over a run: calls, total and mean-per-question latency, tokens and cost (rows without stages skipped)."""
    rows = [t["stages"] for t in traces if t.get("stages")]
    out: dict[str, dict[str, float]] = {}
    for st in rows:
        for stage, v in st.items():
            agg = out.setdefault(stage, {"questions": 0, "calls": 0, "latency_s": 0.0, **dict.fromkeys(USAGE_KEYS, 0), "cost_usd": 0.0})
            agg["questions"] += 1
            for k in ("calls", "latency_s", *USAGE_KEYS, "cost_usd"):
                agg[k] += v.get(k, 0)
    for agg in out.values():
        agg["latency_s_per_question"] = agg["latency_s"] / agg["questions"]
        agg["cost_usd_per_question"] = agg["cost_usd"] / agg["questions"]
    return out


class TraceExporter(Protocol):
    def export(self, traces: list[dict[str, Any]]) -> None: ...


class LocalJsonlExporter:
    """One JSON row per question, written next to the run's predictions (the format ``fa-eval score --traces`` reads)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def export(self, traces: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as f:
            for t in traces:
                f.write(json.dumps(t) + "\n")
