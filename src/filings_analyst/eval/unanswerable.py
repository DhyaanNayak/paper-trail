"""Scoring for questions whose evidence is not in the corpus (the golden set's ``unanswerable`` split).

The right behaviour is to abstain. A prediction is a **wrong answer** when it is not abstained and gives something:
answer text or a structured numeric result. ``wrong_answer_rate`` = wrong answers / n and feeds the gate check
``w5-unanswerable`` (< 0.05). A missing prediction is neither an abstention nor a wrong answer; any missing prediction
makes ``wrong_answer_rate`` None, so an incomplete run cannot pass the gate.
"""

from __future__ import annotations

from collections.abc import Mapping

from filings_analyst.eval.financebench import Question
from filings_analyst.eval.predictions import Prediction


def is_wrong_answer(p: Prediction) -> bool:
    if p.abstained:
        return False
    return p.result is not None or bool((p.answer or "").strip())


def _block(questions: list[Question], preds: Mapping[str, Prediction]) -> dict:
    n = len(questions)
    missing = [q.id for q in questions if q.id not in preds]
    present = [preds[q.id] for q in questions if q.id in preds]
    wrong = [p.id for p in present if is_wrong_answer(p)]
    abstained = sum(1 for p in present if not is_wrong_answer(p))
    return {
        "n": n, "abstained": abstained, "wrong_answers": len(wrong), "missing_prediction": len(missing),
        "abstain_rate": abstained / n if n and not missing else None,
        "wrong_answer_rate": len(wrong) / n if n and not missing else None,
        "wrong_answer_ids": wrong, "missing_ids": missing,
    }


def score_unanswerable(questions: list[Question], preds: Mapping[str, Prediction], kinds: Mapping[str, str] | None = None) -> dict:
    """``{"overall": {...}, "by_kind": {kind: {...}}}``; ``kinds`` maps question id -> kind (e.g. out_of_window)."""
    out = {"overall": _block(questions, preds)}
    if kinds:
        groups: dict[str, list[Question]] = {}
        for q in questions:
            groups.setdefault(kinds.get(q.id, "other"), []).append(q)
        out["by_kind"] = {k: _block(qs, preds) for k, qs in sorted(groups.items())}
    return out
