"""Pure retrieval and numeric-answer metrics. No IO."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum

from filings_analyst.eval.financebench import PageKey

K_VALUES = (1, 5, 10)


def dedupe_pages(retrieved: Iterable[PageKey]) -> list[PageKey]:
    """Drop repeated page keys, keeping first occurrence (rank order)."""
    return list(dict.fromkeys(retrieved))


def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")


def recall_at_k(gold: Collection[PageKey], retrieved: Sequence[PageKey], k: int) -> float:
    """Fraction of gold pages in the top k distinct pages. Note recall@1 is capped at
    1/|gold pages| on multi-evidence questions, so it cannot reach 1.0 there."""
    _check_k(k)
    gold_set = set(gold)
    if not gold_set:
        raise ValueError("gold page set is empty")
    top = set(dedupe_pages(retrieved)[:k])
    return len(gold_set & top) / len(gold_set)


def hit_at_k(gold: Collection[PageKey], retrieved: Sequence[PageKey], k: int) -> bool:
    _check_k(k)
    return bool(set(gold) & set(dedupe_pages(retrieved)[:k]))


def reciprocal_rank(gold: Collection[PageKey], retrieved: Sequence[PageKey]) -> float:
    """1/rank of the first gold page in the deduped list; 0.0 if none."""
    gold_set = set(gold)
    for rank, page in enumerate(dedupe_pages(retrieved), 1):
        if page in gold_set:
            return 1.0 / rank
    return 0.0


# ---- numeric answers -------------------------------------------------------

class AnswerResult(str, Enum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    NEEDS_JUDGE = "needs_judge"
    ABSTAINED = "abstained"


MIN_SIGFIGS = 3
_SCALES = {
    "thousand": Decimal(10) ** 3, "k": Decimal(10) ** 3,
    "million": Decimal(10) ** 6, "mm": Decimal(10) ** 6, "m": Decimal(10) ** 6,
    "billion": Decimal(10) ** 9, "bn": Decimal(10) ** 9, "b": Decimal(10) ** 9,
    "trillion": Decimal(10) ** 12,
}
_PERCENT_UNITS = {"%", "percent", "pp", "percentage point", "percentage points"}
_BPS_UNITS = {"bps", "basis point", "basis points"}
_WORD_END = r"(?![A-Za-z0-9_])"
NUMBER = re.compile(
    r"(?P<open>\()?\s*"
    r"(?P<neg>(?<![^\s($:])-|\u2212)?"
    r"\$?\s*"
    r"(?<![A-Za-z0-9_])(?P<num>\d+(?:,\d+)*(?:\.\d+)?|\.\d+)"
    r"\s*(?P<close>\))?"
    r"(?:\s*(?P<unit>%|(?:percentage\s+points?|percent|pp|bps|basis\s+points?|thousand|million"
    r"|billion|trillion|bn|mm|[kmb])" + _WORD_END + r"))?"
    r"(?(unit)|" + _WORD_END + r")",
    re.IGNORECASE,
)
_GOOD_COMMAS = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")
_RANGE_GAP = re.compile(r"\s*(?:-|\u2013|\u2014|to)\s*", re.IGNORECASE)  # not "and": "X and Y" are two values
_ANNOTATIONS = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"\b(?:FY|CY|Q[1-4]|H[12])\s*'?\d{2,4}\b",
    r"\b(?:in|of|for|during|since|from|by|ended?|fiscal(?:\s+year)?|year)\s+(?:19|20)\d{2}\b",
    r"\[\d+\]",
    r"\b(?:page|p\.|pg)\s*\d+\b",
    r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
))
_QUESTION_UNIT = re.compile(
    r"\b(?:in\s+(?:USD\s+|US\$\s*|\$\s*)?|USD\s+)(thousand|million|billion)s?\b", re.IGNORECASE
)
YEAR = re.compile(r"(?:19\d{2}|20\d{2}|2100)")


class ParsedNumber:
    """A stated number: signed mantissa as written, its decimals, an optional scale word, a percent flag."""

    __slots__ = ("mant", "decimals", "sigfigs", "scale", "is_percent")

    def __init__(self, mant: Decimal, decimals: int, sigfigs: int, scale: Decimal | None, is_percent: bool) -> None:
        self.mant = mant
        self.decimals = decimals
        self.sigfigs = sigfigs
        self.scale = scale
        self.is_percent = is_percent

    @property
    def value(self) -> float:
        return float(self.mant * (self.scale or 1))


def _sigfigs(token: str, strip_fraction_zeros: bool) -> int:
    digits = token.replace(",", "")
    if "." in digits and strip_fraction_zeros:
        digits = digits.rstrip("0")
    return len(digits.replace(".", "").lstrip("0"))


def _from_match(m: re.Match[str]) -> ParsedNumber | None:
    token = m["num"]
    if "," in token and not _GOOD_COMMAS.fullmatch(token):
        return None
    plain = token.replace(",", "")
    mant = Decimal(plain)
    decimals = len(plain.split(".")[1]) if "." in plain else 0
    sigfigs = _sigfigs(plain, strip_fraction_zeros=False)
    if m["neg"] or (m["open"] and m["close"]):
        mant = -mant
    unit = re.sub(r"\s+", " ", (m["unit"] or "").lower())
    if unit in _BPS_UNITS:
        return ParsedNumber(mant / 100, decimals + 2, sigfigs, None, True)
    if unit in _PERCENT_UNITS:
        return ParsedNumber(mant, decimals, sigfigs, None, True)
    return ParsedNumber(mant, decimals, sigfigs, _SCALES[unit] if unit else None, False)


def parse_numbers(text: str) -> list[ParsedNumber] | None:
    """All numbers in order; None if the text is invalid (malformed thousands comma, or a range)."""
    out: list[ParsedNumber] = []
    prev_end: int | None = None
    for m in NUMBER.finditer(text):
        n = _from_match(m)
        if n is None:
            return None
        if prev_end is not None and _RANGE_GAP.fullmatch(text[prev_end:m.start()]):
            return None
        out.append(n)
        prev_end = m.end()
    return out


def parse_single_number(text: str) -> ParsedNumber | None:
    """The number if the whole string is exactly one number (trailing '.' allowed), else None."""
    m = NUMBER.fullmatch(text.strip().rstrip("."))
    return _from_match(m) if m else None


# ---- gold padding ------------------------------------------------------------
# FinanceBench writes many integer-rounded golds with padded fraction zeros ("$4321.00", "$5.60"). The default
# ("strict") reading takes the written decimals as the gold's precision, so $4,321.4M fails against "$4321.00".
# "tolerant" (opt-in, `fa-eval score --gold-padding tolerant`) reads trailing zeros after the decimal point of a gold as
# padding, not stated precision: "$4321.00" is compared as "$4321", "$5.60" as "$5.6". Non-zero decimals are kept
# ("$5.65" stays two decimals), integer zeros are never touched ("4300" stays 4300), and the prediction side is
# unchanged. Only the numeric comparison reads this; the judge never does.
GOLD_PADDING_MODES = ("strict", "tolerant")


def check_gold_padding(mode: str) -> None:
    if mode not in GOLD_PADDING_MODES:
        raise ValueError(f"gold_padding must be one of {GOLD_PADDING_MODES}, got {mode!r}")


def unpad_gold_number(n: ParsedNumber) -> ParsedNumber:
    """``n`` with trailing zeros of its written fraction dropped from its decimals (value unchanged)."""
    if n.decimals <= 0:
        return n
    t = n.mant.as_tuple()
    fraction_digits = min(n.decimals, -t.exponent) if isinstance(t.exponent, int) else 0
    zeros = 0
    for d in reversed(t.digits):
        if d != 0 or zeros >= fraction_digits:
            break
        zeros += 1
    if not zeros:
        return n
    return ParsedNumber(n.mant, n.decimals - zeros, n.sigfigs, n.scale, n.is_percent)


def _gold_number(gold: str, gold_padding: str) -> ParsedNumber | None:
    check_gold_padding(gold_padding)
    n = parse_single_number(gold)
    if n is None or gold_padding == "strict":
        return n
    return unpad_gold_number(n)


def is_numeric_gold(answer: str) -> bool:
    return parse_single_number(answer) is not None


def question_unit(question: str | None) -> Decimal:
    """Scale of the unit the question asks the answer in ("in USD millions" -> 1e6); 1 if none."""
    m = _QUESTION_UNIT.search(question or "")
    return _SCALES[m[1].lower()] if m else Decimal(1)


def _looks_like_year(gold: str) -> bool:
    return bool(YEAR.fullmatch(gold.strip()))


def strip_annotations(text: str) -> str:
    for pattern in _ANNOTATIONS:
        text = pattern.sub(" ", text)
    return text


def _matches(pred: ParsedNumber, gold: ParsedNumber, gold_text: str, unit: Decimal) -> bool:
    """Match iff |pred - gold| < the coarser of half a unit of gold's and of pred's last digit, pred has >= min(3, gold sigfigs)
    significant figures, and units agree. Gold is in the question unit unless it states a scale."""
    if gold.is_percent:
        if pred.scale is not None:
            return False
        # Compare in percentage points; a bare unitless pred may be a fraction (0.062 for 6.2%).
        factor = Decimal(1) if pred.is_percent else Decimal(100)
        gold_factor = Decimal(1)
        gold_value = gold.mant
        pred_value = pred.mant * factor
    else:
        if pred.is_percent:
            return False
        gold_factor = gold.scale or unit
        gold_value = gold.mant * gold_factor
        pred_value = pred.mant * (pred.scale or unit)
        factor = pred.scale or unit
    if gold.mant == 0:
        return pred_value == 0
    if pred.sigfigs < min(MIN_SIGFIGS, _sigfigs(gold_text, strip_fraction_zeros=True)):
        return False
    pred_half = Decimal(5) / (Decimal(10) ** (pred.decimals + 1)) * factor
    gold_half = Decimal(5) / (Decimal(10) ** (gold.decimals + 1)) * gold_factor
    return abs(pred_value - gold_value) < max(pred_half, gold_half)


# ---- structured numeric result ----------------------------------------------

RESULT_UNITS = ("currency", "percent", "ratio", "count", "other")
RESULT_SCALES = {"units": Decimal(1), "thousands": Decimal(10) ** 3, "millions": Decimal(10) ** 6, "billions": Decimal(10) ** 9}
_PLAIN_DECIMAL = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class NumericResult:
    """A numeric answer's figure as the model states it: ``value`` (plain decimal string) in ``scale`` units, or in
    percent points when ``unit`` is "percent"; ``source_call`` is the tool call id whose output it is."""

    value: str
    unit: str
    scale: str
    source_call: str


def parse_result(obj: object, where: str) -> NumericResult:
    if not isinstance(obj, dict) or set(obj) != {"value", "unit", "scale", "source_call"}:
        raise ValueError(f"{where}: result must be an object with exactly value, unit, scale, source_call")
    if not isinstance(obj["value"], str) or not _PLAIN_DECIMAL.fullmatch(obj["value"]):
        raise ValueError(f"{where}: result.value must be a plain decimal string, got {obj['value']!r}")
    if obj["unit"] not in RESULT_UNITS:
        raise ValueError(f"{where}: result.unit must be one of {RESULT_UNITS}, got {obj['unit']!r}")
    if obj["scale"] not in RESULT_SCALES:
        raise ValueError(f"{where}: result.scale must be one of {tuple(RESULT_SCALES)}, got {obj['scale']!r}")
    if not isinstance(obj["source_call"], str):
        raise ValueError(f"{where}: result.source_call must be a string")
    return NumericResult(obj["value"], obj["unit"], obj["scale"], obj["source_call"])


def result_number(r: NumericResult) -> ParsedNumber:
    """The result as a stated number: percent points when unit is percent, else value in ``scale`` units."""
    percent = r.unit == "percent"
    return ParsedNumber(
        Decimal(r.value), len(r.value.split(".")[1]) if "." in r.value else 0, _sigfigs(r.value, strip_fraction_zeros=False),
        None if percent or r.unit == "ratio" else RESULT_SCALES[r.scale], percent,
    )


def score_result(
    gold: str, result: NumericResult, abstained: bool, question: str | None = None, gold_padding: str = "strict",
) -> AnswerResult:
    """``score_answer`` for a structured result: no prose parsing. A percent result also matches a gold written as a
    fraction (0.125) or as a bare number (12.5); the precision rule is ``_matches``. ``gold_padding``: see
    ``GOLD_PADDING_MODES``."""
    if abstained:
        return AnswerResult.ABSTAINED
    gold_num = _gold_number(gold, gold_padding)
    if gold_num is None:
        return AnswerResult.NEEDS_JUDGE
    gold_text = re.sub(r"[^0-9.]", "", gold.replace(",", ""))
    n = result_number(result)
    candidates = [n]
    if n.is_percent and not gold_num.is_percent:
        candidates = [
            ParsedNumber(n.mant / 100, n.decimals + 2, n.sigfigs, None, False),
            ParsedNumber(n.mant, n.decimals, n.sigfigs, None, False),
        ]
    unit = question_unit(question)
    ok = any(_matches(c, gold_num, gold_text, unit) for c in candidates)
    return AnswerResult.CORRECT if ok else AnswerResult.INCORRECT


def score_answer(
    gold: str, predicted: str | None, abstained: bool, question: str | None = None, gold_padding: str = "strict",
) -> AnswerResult:
    """Abstained wins; non-numeric gold needs a judge; else only the LAST number in the
    prediction (after annotation stripping and unit normalization) is compared, so put the
    final figure last. Gold is in the question's stated unit (default 1); a bare prediction
    is read in that unit too. See ``_matches`` for the precision rule and ``GOLD_PADDING_MODES`` for ``gold_padding``."""
    if abstained:
        return AnswerResult.ABSTAINED
    gold_num = _gold_number(gold, gold_padding)
    if gold_num is None:
        return AnswerResult.NEEDS_JUDGE
    if not predicted:
        return AnswerResult.INCORRECT
    text = predicted if _looks_like_year(gold) else strip_annotations(predicted)
    numbers = parse_numbers(text)
    if not numbers:
        return AnswerResult.INCORRECT
    gold_text = re.sub(r"[^0-9.]", "", gold.replace(",", ""))
    ok = _matches(numbers[-1], gold_num, gold_text, question_unit(question))
    return AnswerResult.CORRECT if ok else AnswerResult.INCORRECT
