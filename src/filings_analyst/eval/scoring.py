"""Aggregate a run into a Scorecard (overall + per question_type)."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

from filings_analyst.eval import calc_audit, metrics
from filings_analyst.eval.financebench import Question
from filings_analyst.eval.metrics import AnswerResult
from filings_analyst.eval.predictions import Prediction
from filings_analyst.rag import numeric_check


@dataclass(frozen=True)
class GroupScore:
    n: int
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    hit_at_1: float
    hit_at_10: float
    mrr: float
    n_numeric_gradable: int
    # correct / n_numeric_gradable (NOT over all questions); missing, abstained and wrong
    # predictions on numeric-gold questions stay in the denominator. None if none gradable.
    accuracy_numeric: float | None
    # correct / n (all questions in group; missing and abstained count as not correct). None unless
    # every non-abstained, non-missing prediction is graded (needs_judge == 0).
    accuracy_all: float | None
    n_judged: int
    correct: int
    incorrect: int
    needs_judge: int
    abstained: int
    missing_prediction: int
    n_cost_reported: int
    n_latency_reported: int
    # Cost and latency stats are None unless EVERY non-missing prediction reports them.
    total_cost_usd: float | None
    mean_cost_usd: float | None
    median_latency_s: float | None
    p95_latency_s: float | None  # nearest-rank
    # Tool-path stats, from the per-question traces of `fa-rag run-numeric`; all None when scored without traces.
    # numeric answers = non-abstained predictions flagged numeric in their trace OR whose answer is one number;
    # valid = the trace passes ``numeric_check.check_numeric`` (recomputed here, not trusted from the run).
    numeric_answers: int | None = None
    numeric_with_valid_tool_call: int | None = None
    numeric_tool_call_rate: float | None = None  # None when there are no numeric answers
    get_fact_calls: int | None = None
    calc_calls: int | None = None
    tool_rounds: int | None = None
    retries: int | None = None
    abstained_after_rejection: int | None = None
    # Calc audit (``calc_audit``), only with traces AND retrieved chunk texts; left out of the JSON otherwise.
    # Counts over the valid numeric answers; model_computed_numeric = C2 + D.
    calc_audit: dict[str, int] | None = None
    model_computed_numeric: int | None = None


@dataclass(frozen=True)
class Scorecard:
    overall: GroupScore
    by_question_type: dict[str, GroupScore]

    def to_dict(self) -> dict:
        d = asdict(self)
        for g in (d["overall"], *d["by_question_type"].values()):
            if g["calc_audit"] is None:
                del g["calc_audit"], g["model_computed_numeric"]
        return d


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _p95(xs: list[float]) -> float:
    s = sorted(xs)
    return s[math.ceil(0.95 * len(s)) - 1]


def _tool_stats(rows: list[tuple[Question, Prediction | None]], traces: Mapping[str, dict]) -> dict:
    numeric = valid = rounds = retries = rejected = 0
    calls = {name: 0 for name in numeric_check.TOOL_NAMES}
    for q, p in rows:
        t = traces.get(q.id)
        if t is not None:
            rounds += t["rounds"]
            retries += t["retries"]
            rejected += t["outcome"] == "abstained_after_rejection"
            for c in t["calls"]:
                if c["name"] in calls:  # agent-loop traces also hold ``search`` calls
                    calls[c["name"]] += 1
        if p is None or p.abstained or p.answer is None:
            continue
        flagged = bool(t and t["final"] and t["final"]["numeric"])
        if p.result is not None or numeric_check.is_numeric_answer(p.answer, flagged):
            numeric += 1
            valid += bool(
                t and t["final"]
                and numeric_check.check_numeric(p.answer, t["final"]["source_tool_calls"], t["calls"], p.result) is None
            )
    return {
        "numeric_answers": numeric, "numeric_with_valid_tool_call": valid,
        "numeric_tool_call_rate": valid / numeric if numeric else None,
        "get_fact_calls": calls["get_fact"], "calc_calls": calls["calc"], "tool_rounds": rounds, "retries": retries,
        "abstained_after_rejection": rejected,
    }


def _audit_stats(
    rows: list[tuple[Question, Prediction | None]], traces: Mapping[str, dict], chunk_texts: Mapping[str, Sequence[str]],
) -> dict:
    counts = calc_audit.empty_counts()
    for q, p in rows:
        t = traces.get(q.id)
        if p is None or p.abstained or p.answer is None or not (t and t["final"]):
            continue
        if p.result is None and not numeric_check.is_numeric_answer(p.answer, bool(t["final"]["numeric"])):
            continue
        if numeric_check.check_numeric(p.answer, t["final"]["source_tool_calls"], t["calls"], p.result) is not None:
            continue
        n = metrics.result_number(p.result) if p.result is not None else numeric_check.answer_number(p.answer)
        counts[calc_audit.classify(n, q.question, t, chunk_texts[q.id])] += 1
    return {"calc_audit": counts, "model_computed_numeric": calc_audit.model_computed(counts)}


def _group(
    rows: list[tuple[Question, Prediction | None]], judgments: Mapping[str, bool], traces: Mapping[str, dict] | None = None,
    chunk_texts: Mapping[str, Sequence[str]] | None = None, gold_padding: str = "strict",
) -> GroupScore:
    recalls = {k: [] for k in metrics.K_VALUES}
    hits1, hits, rrs, costs, lats = [], [], [], [], []
    predicted = 0
    counts = {r: 0 for r in AnswerResult}
    missing = gradable = judged = numeric_correct = 0
    for q, p in rows:
        retrieved = list(p.retrieved) if p else []
        for k in metrics.K_VALUES:
            recalls[k].append(metrics.recall_at_k(q.gold_pages, retrieved, k))
        hits1.append(float(metrics.hit_at_k(q.gold_pages, retrieved, 1)))
        hits.append(float(metrics.hit_at_k(q.gold_pages, retrieved, 10)))
        rrs.append(metrics.reciprocal_rank(q.gold_pages, retrieved))
        numeric = metrics.is_numeric_gold(q.answer)
        gradable += numeric
        if p is None:
            missing += 1
            continue
        predicted += 1
        result = (
            metrics.score_result(q.answer, p.result, p.abstained, q.question, gold_padding) if p.result is not None
            else metrics.score_answer(q.answer, p.answer, p.abstained, q.question, gold_padding)
        )
        numeric_correct += result is AnswerResult.CORRECT  # before judgments: only numeric golds
        if result is AnswerResult.NEEDS_JUDGE and q.id in judgments:
            judged += 1
            result = AnswerResult.CORRECT if judgments[q.id] else AnswerResult.INCORRECT
        counts[result] += 1
        if p.cost_usd is not None:
            costs.append(p.cost_usd)
        if p.latency_s is not None:
            lats.append(p.latency_s)
    full_cost = predicted > 0 and len(costs) == predicted
    full_lat = predicted > 0 and len(lats) == predicted
    # Missing predictions on numeric-gold questions are incorrect for accuracy.
    return GroupScore(
        n=len(rows),
        recall_at_1=_mean(recalls[1]), recall_at_5=_mean(recalls[5]), recall_at_10=_mean(recalls[10]),
        hit_at_1=_mean(hits1), hit_at_10=_mean(hits), mrr=_mean(rrs),
        n_numeric_gradable=gradable,
        accuracy_numeric=numeric_correct / gradable if gradable else None,
        accuracy_all=counts[AnswerResult.CORRECT] / len(rows) if rows and counts[AnswerResult.NEEDS_JUDGE] == 0 else None,
        n_judged=judged,
        correct=counts[AnswerResult.CORRECT], incorrect=counts[AnswerResult.INCORRECT],
        needs_judge=counts[AnswerResult.NEEDS_JUDGE], abstained=counts[AnswerResult.ABSTAINED],
        missing_prediction=missing,
        n_cost_reported=len(costs), n_latency_reported=len(lats),
        total_cost_usd=sum(costs) if full_cost else None, mean_cost_usd=_mean(costs) if full_cost else None,
        median_latency_s=statistics.median(lats) if full_lat else None,
        p95_latency_s=_p95(lats) if full_lat else None,
        **(_tool_stats(rows, traces) if traces is not None else {}),
        **(_audit_stats(rows, traces, chunk_texts) if traces is not None and chunk_texts is not None else {}),
    )


def score_run(
    questions: list[Question], predictions: dict[str, Prediction], judgments: Mapping[str, bool] | None = None,
    traces: Mapping[str, dict] | None = None, chunk_texts: Mapping[str, Sequence[str]] | None = None,
    gold_padding: str = "strict",
) -> Scorecard:
    """``judgments`` maps financebench_id -> correct; applied only to NEEDS_JUDGE rows. ``traces`` (financebench_id ->
    trace row from the numeric answerer) adds the tool-path fields of ``GroupScore``.
    ``chunk_texts`` (financebench_id -> texts of the retrieved chunks), with traces, adds the calc-audit fields.
    ``gold_padding`` ("strict" default, or "tolerant"): how trailing fraction zeros in numeric golds are read
    (``metrics.GOLD_PADDING_MODES``); it changes numeric verdicts only, never judgments."""
    metrics.check_gold_padding(gold_padding)
    judgments = judgments or {}
    unknown = set(predictions) - {q.id for q in questions}
    if unknown:
        raise ValueError(f"predictions for unknown questions: {sorted(unknown)[:5]}")
    rows = [(q, predictions.get(q.id)) for q in questions]
    types = sorted({q.question_type for q in questions})
    return Scorecard(
        overall=_group(rows, judgments, traces, chunk_texts, gold_padding),
        by_question_type={
            t: _group([r for r in rows if r[0].question_type == t], judgments, traces, chunk_texts, gold_padding) for t in types
        },
    )
