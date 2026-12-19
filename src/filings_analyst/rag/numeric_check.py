"""The numeric-answer rule, as pure functions over a saved trace (no IO besides ``load_traces``).

A numeric final answer is valid only if it cites at least one tool call id from its own trace, every cited id is a
successful ``calc``/``get_fact`` call in that trace, and the answer's number equals the output of one of them
(rounding to the digits stated). With a structured ``result`` the declared scale is checked exactly: value x scale
must equal the output (a get_fact/calc output in full units), or value must equal the output (a calc that already
scaled), percent also against output x 100; never an arbitrary power of ten. The ``source_call`` must be one of the
cited ids. Only the prose fallback (old traces, no ``result``) tolerates any of ``SCALE_EXPONENTS``. The answerer
enforces it before accepting an answer;
scoring recomputes it from the trace, so ``numeric_tool_call_rate`` does not trust the answerer's own bookkeeping.

Trace row (one JSON object per question): ``{"financebench_id", "calls": [{"id", "name", "is_error", "value", ...}],
"final": {"answer", "abstained", "numeric", "source_tool_calls", "result"}, "rounds", "retries", ...}``. ``value`` is the
call's numeric output as a decimal string (None for errors and not-found results).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path

from filings_analyst.eval.metrics import (
    NUMBER,
    NumericResult,
    ParsedNumber,
    parse_numbers,
    result_number,
    strip_annotations,
)

# Powers of ten between a fact (USD, a ratio) and how an answer states it: thousands/millions/billions/trillions, percent.
SCALE_EXPONENTS = (0, 2, -2, 3, -3, 6, -6, 9, -9, 12, -12)
TOOL_NAMES = ("get_fact", "calc")


def _display(answer: str) -> str:
    text = strip_annotations(answer).strip().replace("−", "-")
    text = re.sub(r"(?<!\w)-\s+(?=\$?\d)", "-", text)
    # A ratio written as 2.5:1 is a single figure. Normalise common accounting notation.
    text = re.sub(r"(?<=\d)\s*:\s*1\.?$", "", text)
    text = re.sub(r"\((\$?[\d,.]+\s*(?:%|thousand|million|billion))\)", r"-\1", text, flags=re.I)
    return re.sub(r"\$(?=-)", "", text)


def answer_number(answer: str) -> ParsedNumber | None:
    """Require one unambiguous figure after removing dates and citation markers."""
    text = _display(answer)
    numbers = parse_numbers(text)
    if not numbers or len(numbers) != 1:
        return None
    n = numbers[0]
    if re.search(r"\b(?:fell|decreased|declined|down|dropped)\s+(?:by\s+)?(?=[($\d])", text, re.I):
        n.mant = -n.mant
    return n


def is_numeric_answer(answer: str, flagged: bool) -> bool:
    """Catch a mislabelled single-figure answer, even with a prose prefix."""
    return flagged or bool(NUMBER.search(_display(answer)))


def display_matches(answer: str, result: NumericResult) -> bool:
    shown = answer_number(answer)
    expected = result_number(result)
    if shown is None or shown.is_percent != expected.is_percent:
        return False
    if "$" in answer and result.unit != "currency":
        return False
    if shown.scale is None:
        return shown.mant == expected.mant
    return shown.mant * shown.scale == expected.mant * (expected.scale or 1)


def number_matches(n: ParsedNumber, value: Decimal) -> bool:
    """stated equals value x 10^e (e in SCALE_EXPONENTS) to within half a unit of the stated last digit."""
    scale = n.scale or Decimal(1)
    stated = n.mant * scale
    half = Decimal(5) / (Decimal(10) ** (n.decimals + 1)) * scale
    if stated and value and (stated < 0) != (value < 0):
        return False
    if not stated:
        return abs(value) <= half
    return any(abs(stated - value * Decimal(10) ** e) <= half for e in SCALE_EXPONENTS)


def result_matches(r: NumericResult, output: Decimal) -> bool:
    """The declared figure equals the call output at the declared scale only: value x scale == output (full units),
    or value == output (already scaled by the call), percent also value == output x 100 (fraction); each to within
    half a unit of the stated last digit."""
    n = result_number(r)
    stated = n.mant
    half = Decimal(5) / (Decimal(10) ** (n.decimals + 1))
    if stated and output and (stated < 0) != (output < 0):
        return False
    factor = n.scale or Decimal(1)
    options = [(stated * factor, output, half * factor), (stated, output, half)]
    if n.is_percent:
        options.append((stated, output * 100, half))
    return any(abs(a - b) <= tol for a, b, tol in options)


def check_numeric(
    answer: str, source_ids: Sequence[str], calls: Sequence[dict], result: NumericResult | None = None,
) -> str | None:
    """None if the numeric answer satisfies the rule, else the reason it does not. Check both the display and its source."""
    if not source_ids:
        return "no source_tool_calls cited"
    by_id = {c["id"]: c for c in calls}
    cited = []
    for sid in source_ids:
        call = by_id.get(sid)
        if call is None or call["name"] not in TOOL_NAMES:
            return f"cited id {sid!r} is not a get_fact/calc call in this conversation"
        if call["is_error"] or call["value"] is None:
            return f"cited call {sid!r} returned no value"
        cited.append(call)
    if result is not None:
        if result.source_call not in source_ids:
            return f"result.source_call {result.source_call!r} is not one of the cited ids {list(source_ids)}"
        out = by_id[result.source_call]["value"]
        if not result_matches(result, Decimal(out)):
            reason = (f"result.value {result.value} ({result.unit}, {result.scale}) does not match the output {out} "
                      f"of call {result.source_call!r}")
            if number_matches(result_number(result), Decimal(out)):
                reason += (f": scale mismatch, the value matches only at another power of ten; state value in the scale you "
                           f"declare ({result.scale}) so that value x {result.scale} equals the output")
            return reason
        if not display_matches(answer, result):
            return "display one signed figure matching result.value, unit and scale; put operands in the definition"
        return None
    n = answer_number(answer)
    if n is None:
        return "the answer contains no number"
    if not any(number_matches(n, Decimal(c["value"])) for c in cited):
        return "the answer's number does not match the output of any cited call"
    return None


def load_traces(path: Path) -> dict[str, dict]:
    traces: dict[str, dict] = {}
    with Path(path).open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row["financebench_id"] in traces:
                raise ValueError(f"{path}:{n}: duplicate trace for {row['financebench_id']}")
            traces[row["financebench_id"]] = row
    return traces
