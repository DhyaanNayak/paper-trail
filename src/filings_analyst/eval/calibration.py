"""Judge calibration tooling: deliberately wrong answers, blind stratified samples, agreement stats.

Pure logic; no network. ``perturb`` builds a predictions mix of gold and wrong answers, a human labels a
sample, and ``agreement`` compares the judge's verdicts with those labels.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import TypeVar

from filings_analyst.eval import metrics
from filings_analyst.eval.financebench import Question
from filings_analyst.eval.predictions import Prediction

KINDS = ("gold", "numeric", "polarity", "swap", "truncate")
WRONG_KINDS = KINDS[1:]
GOLD_FRACTION = 0.4
NUMERIC_FACTOR = Decimal("1.25")
SMALL_INT = 10
SMALL_INT_SHIFT = 3

_YES_NO = re.compile(r"(yes|no)\b", re.IGNORECASE)
_COMPARATIVE = re.compile(
    r"\b(?:more than|less than|fewer than|greater than|over|under|above|below|at least|at most|than)$", re.IGNORECASE
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

T = TypeVar("T")


def _is_answer_figure(gold: str, m: re.Match[str]) -> bool:
    """A $ amount, a percentage or a scaled figure (not a bare count or a company name like 3M),
    and not a threshold such as "more than 20%"."""
    unit = (m["unit"] or "").strip()
    if "$" not in m.group(0) and unit != "%" and len(unit) < 2:
        return False
    return _COMPARATIVE.search(gold[: m.start()].rstrip(" (")) is None


def _bump_number(gold: str) -> str | None:
    """Change the first non-year answer figure clearly, keeping commas, decimals and surrounding symbols."""
    for m in metrics.NUMBER.finditer(gold):
        token = m["num"]
        if metrics.YEAR.fullmatch(token) or not _is_answer_figure(gold, m):
            continue
        plain = token.replace(",", "")
        value = Decimal(plain)
        decimals = len(plain.split(".")[1]) if "." in plain else 0
        new = value + SMALL_INT_SHIFT if decimals == 0 and value < SMALL_INT else value * NUMERIC_FACTOR
        new = new.quantize(Decimal(1).scaleb(-decimals))
        if new == value:
            new = value + SMALL_INT_SHIFT
        text = f"{new:,.{decimals}f}" if "," in token else f"{new:.{decimals}f}"
        start, end = m.span("num")
        return gold[:start] + text + gold[end:]
    return None


def _flip_polarity(gold: str) -> str | None:
    m = _YES_NO.match(gold)
    if m is None:
        return None
    word = m[1]
    flipped = "no" if word.lower() == "yes" else "yes"
    flipped = flipped.upper() if word.isupper() else flipped.title() if word.istitle() else flipped
    return flipped + gold[m.end():]


def _truncate(gold: str) -> str | None:
    sentences = _SENTENCE_END.split(gold.strip())
    if len(sentences) > 1:
        return sentences[0]
    words = gold.split()
    return " ".join(words[: len(words) // 2]) if len(words) >= 2 else None


_EDITS: dict[str, Callable[[str], str | None]] = {
    "numeric": _bump_number, "polarity": _flip_polarity, "truncate": _truncate,
}


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _lead(text: str) -> str | None:
    m = _YES_NO.match(text)
    return m[1].lower() if m else None


def answer_sha(text: str) -> str:
    """Short fingerprint tying a kinds/key row to the exact answer text it was made for."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _swap_candidates(gold: str, free_golds: list[str]) -> list[str]:
    lead = _lead(gold)
    return [g for g in free_golds if _normalize(g) != _normalize(gold) and (lead is None or _lead(g) != lead)]


def perturb(questions: list[Question], seed: int) -> list[tuple[Prediction, str]]:
    """One (prediction, kind) per question. Numeric golds stay gold; free-text ones get ~40% gold, the rest
    a wrong kind drawn among those that apply to that gold."""
    rng = random.Random(seed)
    free_golds = sorted({q.answer for q in questions if not metrics.is_numeric_gold(q.answer)})
    out: list[tuple[Prediction, str]] = []
    for q in questions:
        kind, answer = "gold", q.answer
        if not metrics.is_numeric_gold(q.answer) and rng.random() >= GOLD_FRACTION:
            options = {k: e for k, edit in _EDITS.items() if (e := edit(q.answer)) is not None and e != q.answer}
            swaps = _swap_candidates(q.answer, free_golds)
            if swaps:
                options["swap"] = ""
            if not options:
                raise ValueError(f"{q.id}: no wrong answer applies (no edit, no other free-text gold to swap in)")
            kind = rng.choice([k for k in WRONG_KINDS if k in options])
            answer = rng.choice(swaps) if kind == "swap" else options[kind]
        pages = tuple(dict.fromkeys(e.key for e in q.evidence))
        out.append((Prediction(id=q.id, answer=answer, abstained=False, retrieved=pages, cost_usd=None, latency_s=None), kind))
    return out


def write_kinds(path: Path, mapping: dict[str, dict[str, str]]) -> None:
    """mapping: financebench_id -> {"kind": ..., "answer_sha": ...}."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mapping, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_kinds(path: Path) -> dict[str, dict[str, str | None]]:
    """Normalised to {id: {"kind", "answer_sha"}}; the old {id: kind} shape loads with answer_sha None (unchecked)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, dict[str, str | None]] = {}
    ok = isinstance(data, dict)
    for i, v in (data.items() if ok else []):
        entry = {"kind": v, "answer_sha": None} if isinstance(v, str) else v
        ok = ok and isinstance(entry, dict) and set(entry) == {"kind", "answer_sha"} and entry["kind"] in KINDS
        out[i] = entry
    if not ok:
        raise ValueError(f"{path}: want a JSON object of financebench_id -> {{kind (one of {KINDS}), answer_sha}}")
    return out


def stratified_sample(items: Sequence[T], n: int, seed: int, key: Callable[[T], Hashable]) -> list[T]:
    """Round-robin over strata (sorted), random within each, output order shuffled. Deterministic per seed."""
    rng = random.Random(seed)
    strata: dict[Hashable, list[T]] = defaultdict(list)
    for item in items:
        strata[key(item)].append(item)
    queues = [strata[s] for s in sorted(strata)]
    for queue in queues:
        rng.shuffle(queue)
    picked: list[T] = []
    target = min(n, len(items))
    while len(picked) < target:
        for queue in queues:
            if queue and len(picked) < target:
                picked.append(queue.pop())
    rng.shuffle(picked)
    return picked


@dataclass(frozen=True)
class Agreement:
    """Judge vs human, positive class = "correct"."""

    n: int
    tp: int  # judge correct, human correct
    fp: int  # judge correct, human incorrect
    fn: int  # judge incorrect, human correct
    tn: int
    accuracy: float
    kappa: float | None
    precision: float | None
    recall: float | None


def agreement(pairs: Sequence[tuple[bool, bool]]) -> Agreement:
    n = len(pairs)
    if n == 0:
        raise ValueError("no (judge, human) pairs")
    tp = sum(j and h for j, h in pairs)
    fp = sum(j and not h for j, h in pairs)
    fn = sum(h and not j for j, h in pairs)
    tn = n - tp - fp - fn
    observed = (tp + tn) / n
    expected = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2
    return Agreement(
        n=n, tp=tp, fp=fp, fn=fn, tn=tn, accuracy=observed,
        kappa=None if expected == 1 else (observed - expected) / (1 - expected),
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
    )
