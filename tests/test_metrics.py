import pytest

from filings_analyst.eval.metrics import (
    AnswerResult as R,
)
from filings_analyst.eval.metrics import (
    NumericResult,
    hit_at_k,
    parse_result,
    parse_single_number,
    recall_at_k,
    reciprocal_rank,
    score_answer,
    score_result,
)

A, B, C = ("d", 1), ("d", 2), ("d", 3)
QM, QB = "Capex (in USD millions)?", "Capex? Answer in USD billions"


@pytest.mark.parametrize("text,value", [
    ("$1846.00", 1846.0), ("(1,234)", -1234.0), ("12.5%", 12.5),
    ("$1.2 billion", 1.2e9), ("1200 million", 1.2e9), ("-$473 million", -473e6), ("6.25", 6.25),
])
def test_parse_single_number(text, value):
    assert parse_single_number(text).value == pytest.approx(value)


def test_parse_rejects_prose():
    assert parse_single_number("Yes, it did.") is None
    assert parse_single_number("36%. The answer assumes FY2023") is None


def test_billion_equals_million():
    assert score_answer("$1.2 billion", "1200 million", False) is R.CORRECT
    assert score_answer("1200 million", "$1.20B", False) is R.CORRECT
    assert score_answer("1200 million", "$1.2B", False) is R.INCORRECT  # < 3 sig figs


def test_unitless_gold_accepts_scaled_prediction_in_same_units():
    qm = "Capex (in USD millions)?"
    assert score_answer("$1846.00", "In FY2018 capex was $1,846 million", False, qm) is R.CORRECT
    assert score_answer("$1846.00", "$1,700 million", False, qm) is R.INCORRECT
    assert score_answer("$1846.00", "$1,846 million", False) is R.INCORRECT  # no stated unit -> 1


def test_tolerances():
    assert score_answer("1000", "1009", False) is R.INCORRECT
    assert score_answer("6.2%", "6.5%", False) is R.INCORRECT
    assert score_answer("0.2%", "0.2%", False) is R.CORRECT
    assert score_answer("0.2%", "0.26%", False) is R.INCORRECT
    assert score_answer("12.5%", "12.54%", False) is R.CORRECT
    assert score_answer("12.5%", "13%", False) is R.INCORRECT
    assert score_answer("6.2%", "0.062", False) is R.CORRECT


def test_negative_and_percent_mismatch():
    assert score_answer("(1,234)", "-1234", False) is R.CORRECT
    assert score_answer("1234", "-1234", False) is R.INCORRECT
    assert score_answer("50", "50%", False) is R.INCORRECT


def test_result_states():
    assert score_answer("Yes, it did.", "yes", False) is R.NEEDS_JUDGE
    assert score_answer("100", "100", True) is R.ABSTAINED
    assert score_answer("Yes", None, True) is R.ABSTAINED
    assert score_answer("100", None, False) is R.INCORRECT


def test_recall_hit_mrr():
    gold = {A, B}
    assert recall_at_k(gold, [C, A, A, B], 2) == 0.5  # dup A collapsed, C rank 1, A rank 2
    assert recall_at_k(gold, [C, A, A, B], 3) == 1.0
    assert recall_at_k(gold, [A], 10) == 0.5  # k larger than list
    assert recall_at_k(gold, [], 5) == 0.0
    assert hit_at_k(gold, [C, B], 1) is False and hit_at_k(gold, [C, B], 2) is True
    assert reciprocal_rank(gold, [C, C, B]) == 0.5
    assert reciprocal_rank(gold, []) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(set(), [A], 1)


def test_only_last_number_is_graded():
    assert score_answer("$1846", "Capex was $1,373M, up to $1,846M", False, QM) is R.CORRECT
    assert score_answer("$1846", "Capex was $1,846M, up from $1,373M", False, QM) is R.INCORRECT
    assert score_answer("$1846", "$1,373M vs $1,846M ... answer: $1,373M", False, QM) is R.INCORRECT
    assert score_answer("$1846", "between 1,000 and 2,000", False, QM) is R.INCORRECT
    assert score_answer("$1846", "no figure given", False, QM) is R.INCORRECT


@pytest.mark.parametrize("gold,pred,question,expected", [
    # A precision
    ("$1846.00", "1,846", None, R.CORRECT), ("$1846.00", "1846.0", None, R.CORRECT),
    ("$1846.00", "1,859", None, R.INCORRECT), ("$1846.00", "1,831", None, R.INCORRECT),
    ("$1846.00", "1,849", None, R.INCORRECT), ("$1846.00", "1.8 billion", QM, R.INCORRECT),
    ("0.2%", "0.2%", None, R.CORRECT), ("0.2%", "0.25%", None, R.INCORRECT),
    ("12.5%", "12.5%", None, R.CORRECT), ("12.5%", "12.50%", None, R.CORRECT),
    ("12.5%", "12.54%", None, R.CORRECT), ("12.5%", "13%", None, R.INCORRECT),
    ("$4.60", "$4.6 billion", QB, R.CORRECT), ("$4.60", "4,600 million", QB, R.CORRECT),
    ("0.66", "0.664", None, R.CORRECT), ("0.66", "0.666", None, R.INCORRECT),
    ("$4.60", "$4.603 billion", QB, R.CORRECT), ("$1846", "$1.85B", QM, R.CORRECT),
    ("0", "0", None, R.CORRECT), ("0", "0.001", None, R.INCORRECT), ("0", "-0.001", None, R.INCORRECT),
    ("6.2%", "0.062", None, R.CORRECT), ("6.2%", "0.063", None, R.INCORRECT),
    ("$1846.00", "1,5", None, R.INCORRECT),
    # B scale
    ("$4.60", "$4.6 million", QB, R.INCORRECT), ("$4.60", "$4.6B", QB, R.CORRECT), ("$4.60", "4.6", QB, R.CORRECT),
    ("$1846.00", "1,846 billion", QM, R.INCORRECT), ("$1846.00", "$1.846B", QM, R.CORRECT),
    ("$1846.00", "1846", QM, R.CORRECT), ("$1846.00", "$1,846 thousand", QM, R.INCORRECT),
    ("$417.00", "417", "Answer in USD thousands", R.CORRECT),
    ("$417.00", "$0.417 million", "in thousands", R.CORRECT),
    # C bps / pp
    ("12%", "12 bps", None, R.INCORRECT), ("0.12%", "12 bps", None, R.CORRECT),
    ("0.12%", "12 basis points", None, R.CORRECT), ("12%", "12 pp", None, R.CORRECT),
    ("12%", "12 percentage points", None, R.CORRECT), ("12%", "12 basis point", None, R.INCORRECT),
    # D tokenizing
    ("$1846", "SKU1846", None, R.INCORRECT), ("$1846", "abc1846", None, R.INCORRECT),
    ("$1846", "1846abc", None, R.INCORRECT),
    ("-5", "x-5", None, R.INCORRECT), ("-5", "-5", None, R.CORRECT), ("-5", "(5)", None, R.CORRECT),
    ("-5", "up: -5", None, R.CORRECT), ("-5", "$-5", None, R.CORRECT), ("-5", "\u22125", None, R.CORRECT),
    ("5", "1-5", None, R.INCORRECT), ("5", "1\u20135", None, R.INCORRECT), ("5", "1 - 5", None, R.INCORRECT),
    ("2000", "1,000 to 2,000", None, R.INCORRECT), ("2000", "1,000 and 2,000", None, R.CORRECT),
    ("1000", "1,000 and 2,000", None, R.INCORRECT),
    ("$1846", "1,84", None, R.INCORRECT), ("$1846", "1,5", None, R.INCORRECT),
    ("-1234", "(1,234)", None, R.CORRECT),
    # E annotations
    ("$1846", "$1,846M in FY2018", QM, R.CORRECT), ("$1846", "1846 in 2018", QM, R.CORRECT),
    ("$1846", "1,846 (Q4 2018)", QM, R.CORRECT), ("$1846", "1846 [1]", QM, R.CORRECT),
    ("$1846", "1846 (page 12)", QM, R.CORRECT), ("$1846", "1846 as of 12/31/2018", QM, R.CORRECT),
    ("$1846", "FY2018", QM, R.INCORRECT),  # never fall back to an earlier number
    ("$1846", "1,846 then FY2018", QM, R.CORRECT), ("$1846", "1,373 then FY2018", QM, R.INCORRECT),
    ("2018", "in 2018", None, R.CORRECT),
])
def test_scoring_probes(gold, pred, question, expected):
    assert score_answer(gold, pred, False, question) is expected


def test_min_sigfigs_unless_gold_has_fewer():
    assert score_answer("$417.00", "$0.4 billion", False, "in USD millions") is R.INCORRECT


@pytest.mark.parametrize("fn", [recall_at_k, hit_at_k])
def test_k_must_be_positive(fn):
    for k in (0, -1):
        with pytest.raises(ValueError):
            fn({A}, [A], k)


def _res(value, unit="currency", scale="units"):
    return NumericResult(value, unit, scale, "t1")


@pytest.mark.parametrize("gold,res,question,expected", [
    # percent points vs gold as percent, fraction or bare number (both directions)
    ("12.5%", _res("12.5", "percent"), None, R.CORRECT), ("12.5%", _res("13.5", "percent"), None, R.INCORRECT),
    ("0.125", _res("12.5", "percent"), None, R.CORRECT), ("0.125", _res("13.5", "percent"), None, R.INCORRECT),
    ("12.5", _res("12.5", "percent"), None, R.CORRECT),
    ("12.5%", _res("0.125", "ratio"), None, R.CORRECT),
    # scale: value is in the stated scale; "units" overrides the question's unit
    ("$1846", _res("1.846", scale="billions"), QM, R.CORRECT), ("$1846", _res("1846000000"), QM, R.CORRECT),
    ("$1846", _res("1846", scale="millions"), QM, R.CORRECT), ("$1846", _res("1846", scale="thousands"), QM, R.INCORRECT),
    ("$1846", _res("1846"), QM, R.INCORRECT),
    # precision rule and ratio / count
    ("$4.60", _res("4.6", scale="billions"), QB, R.CORRECT), ("$4.60", _res("4", scale="billions"), QB, R.INCORRECT),
    ("2.5", _res("2.5", "ratio"), None, R.CORRECT), ("0.37", _res("0.4", "ratio"), None, R.INCORRECT),
    ("1,200", _res("1200", "count"), None, R.CORRECT), ("-5", _res("-5", "other"), None, R.CORRECT),
])
def test_score_result(gold, res, question, expected):
    assert score_result(gold, res, False, question) is expected


def test_score_result_abstained_and_non_numeric_gold():
    assert score_result("12.5%", _res("12.5", "percent"), True) is R.ABSTAINED
    assert score_result("yes", _res("1"), False) is R.NEEDS_JUDGE


def test_parse_result_gates():
    ok = {"value": "-1.5", "unit": "percent", "scale": "units", "source_call": "t"}
    assert parse_result(ok, "w").value == "-1.5"
    for bad in (
        {**ok, "value": "1,234"}, {**ok, "value": "12%"}, {**ok, "value": 5}, {**ok, "unit": "dollars"},
        {**ok, "scale": "millionz"}, {**ok, "source_call": None}, {"value": "1"}, [], None,
    ):
        with pytest.raises(ValueError):
            parse_result(bad, "w")


# ---- gold padding (opt-in "tolerant" reading; "strict" is the default) ---------------------------------------------

@pytest.mark.parametrize("gold,pred,question,strict,tolerant", [
    # padded integer-rounded golds: an exact filing figure fails strict, passes tolerant
    ("$4321.00", "$4,321.4 million", QM, R.INCORRECT, R.CORRECT),
    ("$6543.00", "6,543.3", QM, R.INCORRECT, R.CORRECT),
    ("$5.60", "$5.638 billion", QB, R.INCORRECT, R.CORRECT),
    ("1.50%", "1.54%", None, R.INCORRECT, R.CORRECT),
    ("$100.0", "100.4", None, R.INCORRECT, R.CORRECT),
    # still the coarser precision of gold and prediction: a rounded prediction stays correct either way
    ("$4321.00", "4,321", QM, R.CORRECT, R.CORRECT),
    # a genuinely different number still fails
    ("$4321.00", "4,322", QM, R.INCORRECT, R.INCORRECT),
    ("$4321.00", "$4,321.6 million", QM, R.INCORRECT, R.INCORRECT),
    ("$5.60", "$5.69 billion", QB, R.INCORRECT, R.INCORRECT),
    ("$5.60", "$5.56 billion", QB, R.INCORRECT, R.CORRECT),  # within half a unit of the 5.6 gold
    ("$5.60", "$5.54 billion", QB, R.INCORRECT, R.INCORRECT),
    # meaningful non-zero decimals are kept as stated precision
    ("$5.65", "$5.638 billion", QB, R.INCORRECT, R.INCORRECT),
    ("12.25%", "12.25%", None, R.CORRECT, R.CORRECT),
    ("12.25%", "12.21%", None, R.INCORRECT, R.INCORRECT),
    ("0.105", "0.105", None, R.CORRECT, R.CORRECT),
    ("0.105", "0.1", None, R.INCORRECT, R.INCORRECT),
    # zeros before the decimal point are not padding
    ("4300", "4,321", None, R.INCORRECT, R.INCORRECT),
    ("$4300.00", "4,321", None, R.INCORRECT, R.INCORRECT),
    # zero gold, units and sign rules unchanged
    ("0.00", "0", None, R.CORRECT, R.CORRECT),
    ("0.00", "0.4", None, R.INCORRECT, R.INCORRECT),
    ("$4321.00", "4,321.4%", QM, R.INCORRECT, R.INCORRECT),
    ("-5.0", "-5.3", None, R.INCORRECT, R.CORRECT),
    ("-5.0", "5.3", None, R.INCORRECT, R.INCORRECT),
])
def test_gold_padding_strict_and_tolerant(gold, pred, question, strict, tolerant):
    assert score_answer(gold, pred, False, question) is strict  # default is strict
    assert score_answer(gold, pred, False, question, "strict") is strict
    assert score_answer(gold, pred, False, question, "tolerant") is tolerant


def test_gold_padding_applies_to_structured_results():
    r = _res("4321.4", scale="millions")
    assert score_result("$4321.00", r, False, QM) is R.INCORRECT
    assert score_result("$4321.00", r, False, QM, "tolerant") is R.CORRECT
    assert score_result("$4321.00", _res("4322", scale="millions"), False, QM, "tolerant") is R.INCORRECT
    assert score_result("$5.65", _res("5.638", scale="billions"), False, QB, "tolerant") is R.INCORRECT


def test_gold_padding_never_touches_judge_or_abstention():
    assert score_answer("yes, it grew", "yes", False, None, "tolerant") is R.NEEDS_JUDGE
    assert score_answer("$4321.00", "4321.4", True, QM, "tolerant") is R.ABSTAINED
    assert score_result("yes", _res("1"), False, None, "tolerant") is R.NEEDS_JUDGE


def test_gold_padding_mode_is_validated():
    with pytest.raises(ValueError):
        score_answer("$4321.00", "4321", False, QM, "lenient")
