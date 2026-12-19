"""Calc audit: was a numeric answer computed by the tools, or did the model do the arithmetic itself? Pure, no IO.

Ported from the week 4 manual calc audit. Each valid numeric answer (its trace passes
``numeric_check.check_numeric``) is classed by the cited call(s) whose output equals the answer:

    A   get_fact value is the answer
    B   calc over operands traceable to a retrieved chunk, the question text, or an earlier tool output (including a
        ``#n`` reference to one; a retyped, rounded copy of an output is a literal and is matched by exact digits)
    C1  calc("<one literal>"), the literal quoted from a retrieved chunk / the question / a prior tool output
    C2  calc("<one literal>"), the literal found nowhere: the model computed it and laundered it through calc
    D   calc arithmetic with a literal operand found nowhere
    E   calc with no literal at all (calc("1")), or no cited call matches the answer

``model_computed_numeric`` = C2 + D.

Rules, fixed (not tuned to the week 4 result):
- Exact-digit matching: a literal is traced only when its significant digits equal a number's in the text
  (formatting-blind: 1,559.3 = 1559300000 = 15593). No prefix or rounding matches: those let a model's rounded
  figure hide behind an unrelated longer number.
- Formula constants are exempt: powers of ten (scale), the integers 0-12 and ``round`` digits. 365 is not exempt
  and must be traced (it is in the filing text or the question when the question asks for days).
- Several cited calls can match the answer: the best class wins (A < B < C1 < C2 < D < E). The answer's number
  is also a tool output, so the answer is tool-computed; a redundant ``calc("63.86")`` next to the real calc does
  not taint it.
- Borderline, decided by hand: 04103 (cash conversion cycle) has 8 operands, each equal to a get_fact output in
  millions; its only untraced literal under strict constants is the averaging ``/2`` -> B. 10130 has one matching
  call that is a bare calc("63.86") (C2 alone under exact-digit matching) next to the real calc -> B (best wins).
"""

from __future__ import annotations

import ast
import re
from collections.abc import Sequence
from decimal import Decimal

from filings_analyst.eval.metrics import ParsedNumber
from filings_analyst.rag.numeric_check import number_matches
from filings_analyst.xbrl.calc import references_to_names

CLASSES = ("A", "B", "C1", "C2", "D", "E")
SMALL = frozenset(Decimal(x) for x in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12))
_NUM = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)")
_IGNORED_NAMES = frozenset({"round", "abs", "min", "max", "sqrt"})


def empty_counts() -> dict[str, int]:
    return dict.fromkeys(CLASSES, 0)


def model_computed(counts: dict[str, int]) -> int:
    return counts["C2"] + counts["D"]


def _digits(d: Decimal) -> str:
    """Significant digits, sign/point/scale-zeros dropped."""
    d = abs(d)
    if d == 0:
        return "0"
    return format(d.normalize(), "f").replace(".", "").lstrip("0").rstrip("0") or "0"


def _text_digits(text: str) -> set[str]:
    return {_digits(Decimal(m.group().replace(",", ""))) for m in _NUM.finditer(text)}


def _literals(expression: str) -> tuple[list[Decimal], list[str]]:
    """Numeric literals (minus ``round``'s digits argument) and variable names of a calc expression."""
    src = references_to_names(expression).strip()  # a #n reference is a name: traced to the prior call it points at
    tree = ast.parse(src, mode="eval")
    nodes = list(ast.walk(tree))
    skip = {
        id(n.args[1]) for n in nodes
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "round" and len(n.args) == 2
    }
    lits = [
        Decimal(ast.get_source_segment(src, n)) for n in nodes
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool) and id(n) not in skip
    ]
    names = [n.id for n in nodes if isinstance(n, ast.Name) and n.id not in _IGNORED_NAMES]
    return lits, names


def _classify_call(call: dict, prior: Sequence[dict], known: set[str]) -> str:
    """``known``: digit strings of the retrieved chunks and the question; ``prior``: the calls before this one."""
    if call["name"] == "get_fact":
        return "A"
    lits, names = _literals(call["input"]["expression"])
    traced = known | {_digits(Decimal(c["value"])) for c in prior if c["value"] is not None and not c["is_error"]}
    core = [x for x in lits if _digits(x) != "1"]  # powers of ten are scale, not data
    if not names and not core:
        return "E"
    if not names and len(core) == 1:
        return "C1" if _digits(core[0]) in traced else "C2"
    return "D" if any(x not in SMALL and _digits(x) not in traced for x in core) else "B"


def classify(n: ParsedNumber, question: str, trace: dict, chunk_texts: Sequence[str]) -> str:
    """Class of a valid numeric answer stating ``n``. ``trace`` is the answerer's trace row (``final`` must cite calls);
    ``chunk_texts`` are the texts of the chunks retrieved for the question."""
    calls = trace["calls"]
    by_id = {c["id"]: c for c in calls}
    matching = [c for c in (by_id[s] for s in trace["final"]["source_tool_calls"]) if number_matches(n, Decimal(c["value"]))]
    if not matching:
        return "E"
    known = _text_digits(" ".join(chunk_texts)) | _text_digits(question)
    classes = [_classify_call(c, calls[:calls.index(c)], known) for c in matching]
    return min(classes, key=CLASSES.index)
