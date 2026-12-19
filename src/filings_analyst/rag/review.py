"""Review flags: which answers a human reviewer should check carefully. Pure functions over an agent trace row; no IO.

The system is used with a person reviewing every answer, so each answer carries a ``review`` block:
``{"needs_careful_check": bool, "reasons": [signal names that fired and are part of the flag], "signals": {...}}``.
Every signal is computed in code from the trace (``rag.agent`` trace shape) and the texts of the excerpts shown to the
model, so it can be recomputed after the fact from a saved run (``eval.review_eval``) and is computed live by the agent.

Signals (all cheap; none calls a model):
- ``no_answer``: the run abstained, hit the step or token cap, or used the fallback.
- ``text_figure``: a numeric answer whose figure does not trace back to any ``get_fact`` call (typed in from text).
- ``ambiguous_metric``: the question or answer names a derived metric with more than one common definition.
- ``unsupported_calc_input``: a literal operand of a calc behind the answer is not in any cited passage, quote, the
  question or a tool output (exact significant digits).
- ``unsupported_answer_figure``: a figure stated in the answer text matches nothing in the cited passages, quotes, the
  question or the tool outputs (to the rounding the answer states, any power of ten).
- ``mixed_periods``: the ``get_fact`` inputs behind the answer come from more than one fiscal year while the question
  names at most one year.
- ``period_not_asked``: a ``get_fact`` input behind the answer is for a fiscal year the question does not name (only
  when the question names years).
- ``few_citations``: at most one evidence item.
- ``quote_not_verbatim``: an evidence quote is not found verbatim on its page.
- ``hedge``: the answer hedges (approximately, may, unclear, not disclosed, alternatively, ...).
- ``caveat``: the answer narrows its own scope or reports missing evidence (only for one segment, the excerpts do not
  cover, did not find, rather than ...).
- ``verdict_question``: a yes/no or judgement question (is/does/did ...), whose answer is a verdict, not a figure.
- ``long_search``: the model searched two or more times or used five or more steps.
- ``retried``: an answer was rejected by a code check and retried.

``FLAG_SIGNALS`` (the signals that set ``needs_careful_check``) and the other ``OPERATING_POINTS`` were chosen on the 75
FinanceBench dev questions only (``docs/report.md``, "Use with a reviewer"; ``results/review-flags.json``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any

SIGNALS = (
    "no_answer", "text_figure", "ambiguous_metric", "unsupported_calc_input", "unsupported_answer_figure",
    "mixed_periods", "period_not_asked", "few_citations", "quote_not_verbatim", "hedge", "caveat", "verdict_question",
    "long_search", "retried",
)
# Operating points, chosen on the 75 FinanceBench dev questions of the Sonnet headline run (default scoring); the
# verify_* signals come from the optional verification call (``rag.verify``) and simply do not fire without it.
CODE_ONLY = ("no_answer", "caveat", "hedge", "retried", "unsupported_calc_input")
WITH_VERIFIER = (*CODE_ONLY, "verify_unsupported", "verify_off_question")
BROAD = (*WITH_VERIFIER, "verdict_question", "ambiguous_metric")
WIDEST = (*WITH_VERIFIER, "text_figure")
OPERATING_POINTS: dict[str, tuple[str, ...]] = {
    "code_only": CODE_ONLY, "with_verifier": WITH_VERIFIER, "broad": BROAD, "widest": WIDEST,
    "verifier_only": ("no_answer", "verify_unsupported", "verify_off_question"),
}
FLAG_SIGNALS: tuple[str, ...] = WITH_VERIFIER  # the default flag

# Derived metrics with more than one definition in common use (written from general financial-analysis practice, not
# from the benchmark golds): numerator/denominator choices, average vs year-end balances, adjusted vs reported.
AMBIGUOUS_METRICS = re.compile(
    r"\b(?:quick ratio|acid[- ]test|working capital|capital intensity|(?:inventory|receivables?|payables?|asset|"
    r"fixed asset) turnover|days (?:sales|inventory|payables?)(?: outstanding)?|\bDSO\b|\bDIO\b|\bDPO\b|"
    r"cash conversion cycle|free cash flow|\bFCF\b|EBITDA|\bEBIT\b|adjusted|non-GAAP|organic|"
    r"effective (?:income )?tax rate|return on (?:assets|equity|invested capital|capital employed)|\bROA\b|\bROE\b|"
    r"\bROIC\b|\bROCE\b|debt[- ]to[- ](?:equity|capital|assets|ebitda)|net debt|leverage ratio|interest coverage|"
    r"(?:dividend )?payout ratio|cash flow ratio|operating cash flow ratio|capital expenditure ratio|"
    r"unadjusted|average)\b",
    re.IGNORECASE,
)
HEDGE = re.compile(
    r"\b(?:approximately|roughly|likely|unlikely|may|might|could|appears?|seems?|suggests?|unclear|uncertain|"
    r"not (?:explicitly|directly|clearly|specifically)|does not (?:state|disclose|provide|break out|specify)|"
    r"not (?:disclosed|provided|stated|available)|assum(?:e|es|ed|ing|ption)|estimat(?:e|ed|es|ing)|alternatively|"
    r"depending|if (?:instead|we|one)|reasonabl[ey]|arguabl[ey]|on balance)\b",
    re.IGNORECASE,
)
CAVEAT = re.compile(
    r"\b(?:did not find|could not find|cannot (?:find|determine|confirm)|"
    r"not (?:found|shown|given|included|covered) in the (?:excerpts|filings?|passages|data)|"
    r"the (?:excerpts|filings?|passages) (?:do not|don't|only|give .{0,40} only)|(?:does|do) not cover|"
    r"only (?:for|covers?|counts?|includes?|reports?)|counts only|"
    r"not (?:for )?the (?:whole|total|consolidated|entire)|rather than|instead of)\b",
    re.IGNORECASE,
)
VERDICT = re.compile(r"^\s*(?:is|are|was|were|does|do|did|has|have|had|can|could|should|would|will)\b", re.IGNORECASE)
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_FY = re.compile(r"\bFY\s?'?(\d{2}|\d{4})\b", re.IGNORECASE)
_NUM = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)")
_REF = re.compile(r"#(\d+)")
_FNAME = re.compile(r"\bf(\d+)\b")
_MARKER = re.compile(r"\s*\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]")
_SCALE_EXPONENTS = (0, 2, -2, 3, -3, 6, -6, 9, -9, 12, -12)
# Formula constants never need a source: the integers 0-12, 100 and powers of ten (scale).
_CONSTANTS = frozenset(Decimal(x) for x in (*range(13), 100))
_OPERATOR = re.compile(r"[-+*/]|\b(?:sqrt|round|abs|min|max)\s*\(")


# ---- numbers ----------------------------------------------------------------

def significant_digits(d: Decimal) -> str:
    """Significant digits of ``d``: sign, point and scale zeros dropped (1,559.3 -> "15593")."""
    d = abs(d)
    if d == 0:
        return "0"
    return format(d.normalize(), "f").replace(".", "").lstrip("0").rstrip("0") or "0"


def numbers_in(text: str) -> list[Decimal]:
    out = []
    for m in _NUM.finditer(text or ""):
        try:
            out.append(Decimal(m.group().replace(",", "")))
        except InvalidOperation:
            continue
    return out


def _is_constant(d: Decimal) -> bool:
    d = abs(d)
    return d in _CONSTANTS or significant_digits(d) == "1"


def _is_year(token: str) -> bool:
    return bool(_YEAR.fullmatch(token.strip()))


def figure_supported(stated: Decimal, decimals: int, sources: Collection[Decimal]) -> bool:
    """``stated`` (written with ``decimals`` fraction digits) equals some source x 10^e within half a unit of its last
    digit (rounding the answer states), for e in the usual scale exponents (units, thousands, ..., percent)."""
    half = Decimal(5) / (Decimal(10) ** (decimals + 1))
    a = abs(stated)
    return any(abs(a - abs(s) * Decimal(10) ** e) <= half for s in sources for e in _SCALE_EXPONENTS)


def answer_figures(answer: str) -> list[tuple[Decimal, int]]:
    """(value, decimals) of each figure in the answer text, citation markers, years and small constants excluded."""
    text = _MARKER.sub("", answer or "")
    out = []
    for m in _NUM.finditer(text):
        token = m.group().replace(",", "")
        if _is_year(token):
            continue
        try:
            d = Decimal(token)
        except InvalidOperation:
            continue
        if _is_constant(d):
            continue
        out.append((d, len(token.split(".")[1]) if "." in token else 0))
    return out


# ---- trace helpers ------------------------------------------------------------

def call_output(call: Mapping[str, Any]) -> dict:
    try:
        out = json.loads(call.get("output") or "")
    except (TypeError, ValueError):
        return {}
    return out if isinstance(out, dict) else {}


def source_chain(calls: Sequence[dict], ids: Collection[str]) -> list[dict]:
    """The successful get_fact/calc calls behind ``ids``: those calls plus every earlier call their calc expressions
    reference (``#n`` refs and ``fN`` get_fact names), transitively, in trace order."""
    ok = [c for c in calls if c.get("name") in ("get_fact", "calc") and not c.get("is_error") and c.get("value") is not None]
    by_id = {c["id"]: c for c in ok}
    by_ref = {}
    for c in ok:
        ref = call_output(c).get("ref")
        if isinstance(ref, str):
            by_ref[ref] = c
    facts = [c for c in ok if c["name"] == "get_fact"]
    todo = [by_id[i] for i in ids if i in by_id]
    seen: dict[str, dict] = {}
    while todo:
        c = todo.pop()
        if c["id"] in seen:
            continue
        seen[c["id"]] = c
        if c["name"] != "calc":
            continue
        expr = str((c.get("input") or {}).get("expression", ""))
        for n in _REF.findall(expr):
            if f"#{n}" in by_ref:
                todo.append(by_ref[f"#{n}"])
        for n in _FNAME.findall(expr):
            if 1 <= int(n) <= len(facts):
                todo.append(facts[int(n) - 1])
    order = {c["id"]: i for i, c in enumerate(calls)}
    return sorted(seen.values(), key=lambda c: order[c["id"]])


def cited_call_ids(final: Mapping[str, Any]) -> list[str]:
    """Tool calls the answer rests on: ``source_tool_calls``, the result's ``source_call`` and tool-call evidence."""
    ids = list(final.get("source_tool_calls") or [])
    result = final.get("result")
    if isinstance(result, dict) and result.get("source_call"):
        ids.append(result["source_call"])
    ids += [e["tool_call"] for e in final.get("evidence") or [] if e.get("tool_call")]
    return list(dict.fromkeys(ids))


_SCALING = re.compile(r"^\(?\s*-?\s*(?:#\d+|f\d+|\d[\d,]*(?:\.\d+)?)\s*\)?\s*(?:[*/]\s*(?:1(?:0+|e\d+)|10\s*\*\*\s*\d+|100))*\s*$")


def computes_something(expression: str) -> bool:
    """A calc expression that derives a figure: an operator or function beyond restating one operand, possibly scaled
    by a power of ten or 100 (``1234.5``, ``#4``, ``5466312/1000``, ``#3*100`` restate; ``#1/#2``, ``a-b`` derive)."""
    expr = expression.strip()
    expr = re.sub(r"^round\((.*),\s*\d+\s*\)$", lambda m: m.group(1), expr).strip()  # rounding is not deriving
    if _SCALING.match(expr):
        return False
    return bool(_OPERATOR.search(expr.lstrip("-")))


def is_derived(calls: Sequence[dict], final: Mapping[str, Any]) -> bool:
    """The answer rests on a calc that computes something (``computes_something``), directly or through refs: a ratio
    or derived metric. A calc that only restates or rescales one figure does not count."""
    for c in source_chain(calls, cited_call_ids(final)):
        if c["name"] == "calc" and computes_something(str((c.get("input") or {}).get("expression", ""))):
            return True
    return False


def _calc_literals(expression: str) -> list[Decimal]:
    cleaned = _REF.sub(" ", _FNAME.sub(" ", expression))
    cleaned = re.sub(r"round\(([^,()]*),\s*\d+\)", r"(\1)", cleaned)  # round's digits argument is not data
    return [d for d in numbers_in(cleaned.replace("-", " ")) if not _is_constant(d)]


def question_years(question: str) -> set[int]:
    years = {int(y) for y in _YEAR.findall(question or "")}
    for m in _FY.findall(question or ""):
        years.add(int(m) if len(m) == 4 else 2000 + int(m))
    return years


# ---- signals -----------------------------------------------------------------

def compute_signals(
    trace: Mapping[str, Any], question: str, page_texts: Mapping[tuple[str, int], Sequence[str]],
) -> dict[str, bool]:
    """Every signal in ``SIGNALS`` for one trace row. ``page_texts``: (doc, page) -> texts of the excerpts shown on that
    page in the conversation (only the cited pages are read)."""
    final = trace.get("final") or None
    outcome = str(trace.get("outcome", ""))
    sig = dict.fromkeys(SIGNALS, False)
    sig["verdict_question"] = bool(VERDICT.match(question or ""))
    sig["long_search"] = int(trace.get("searches") or 0) >= 2 or int(trace.get("steps") or 0) >= 5
    # a code check rejected an answer; a retry only for the missing definition field (agent-v4) does not count
    rejections = [str(r) for r in trace.get("rejections") or []]
    sig["retried"] = int(trace.get("retries") or 0) > 0 and (
        not rejections or any(not r.startswith("definition:") for r in rejections))
    if final is None or final.get("abstained") or outcome != "answered":
        sig["no_answer"] = True
        return sig
    calls = trace.get("calls") or []
    evidence = final.get("evidence") or []
    answer = str(final.get("answer") or "")
    chain = source_chain(calls, cited_call_ids(final))
    sig["ambiguous_metric"] = bool(AMBIGUOUS_METRICS.search(question or "") or AMBIGUOUS_METRICS.search(answer))
    sig["hedge"] = bool(HEDGE.search(_MARKER.sub("", answer)))
    sig["caveat"] = bool(CAVEAT.search(_MARKER.sub("", answer)))
    sig["few_citations"] = len(evidence) <= 1
    sig["quote_not_verbatim"] = any(q is False for q in trace.get("quotes_found") or [])
    if final.get("numeric") and final.get("result") is not None:
        sig["text_figure"] = not any(c["name"] == "get_fact" for c in chain)

    # what the answer may rest on: cited pages, quotes, the question, every successful tool output
    cited_pages = {(e.get("doc"), e.get("page")) for e in evidence if e.get("tool_call") is None}
    texts = [t for key in cited_pages for t in page_texts.get(key, ())]
    texts += [str(e.get("quote") or "") for e in evidence]
    texts.append(question or "")
    sources = [d for t in texts for d in numbers_in(t)]
    outputs = []
    for c in calls:
        if c.get("name") in ("get_fact", "calc") and not c.get("is_error") and c.get("value") is not None:
            try:
                outputs.append(Decimal(str(c["value"])))
            except InvalidOperation:
                continue
    digits = {significant_digits(d) for d in sources + outputs}
    for c in chain:
        if c["name"] == "calc":
            lits = _calc_literals(str((c.get("input") or {}).get("expression", "")))
            if any(significant_digits(d) not in digits for d in lits):
                sig["unsupported_calc_input"] = True
    all_sources = set(sources + outputs)
    sig["unsupported_answer_figure"] = any(not figure_supported(v, dec, all_sources) for v, dec in answer_figures(answer))

    years = question_years(question)
    fact_years = set()
    for c in chain:
        if c["name"] == "get_fact":
            fy = call_output(c).get("fy")
            if isinstance(fy, int):
                fact_years.add(fy)
    sig["mixed_periods"] = len(fact_years) > 1 and len(years) <= 1
    sig["period_not_asked"] = bool(years) and bool(fact_years - years)
    return sig


def review_block(
    trace: Mapping[str, Any], question: str, page_texts: Mapping[tuple[str, int], Sequence[str]],
    flag_signals: Sequence[str] = FLAG_SIGNALS,
) -> dict[str, Any]:
    """``{"needs_careful_check", "reasons", "signals"}`` for one answer: flagged when any of ``flag_signals`` fires."""
    sig = compute_signals(trace, question, page_texts)
    reasons = [s for s in flag_signals if sig.get(s)]
    return {"needs_careful_check": bool(reasons), "reasons": reasons, "signals": sig}
