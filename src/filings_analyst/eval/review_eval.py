"""Reviewer-facing evaluation: three-way outcomes (correct / abstained / wrong) and how well the review flags
(``rag.review``) point a reviewer at the wrong answers. $0: reads saved predictions, judgments and traces.

Scoring readings (the default scorer is unchanged):
- ``default``: exactly ``scoring.score_run``'s verdicts (strict numeric scorer; judge for free text).
- ``lenient`` (clearly labelled, not the headline): also counts as correct (1) numeric answers that match a gold once
  trailing fraction zeros in the gold are read as padding ("$4321.00" -> "$4321"), and (2) the 5 headline answers the
  week 8 failure breakdown read as correct in substance but rejected by the judge (``LENIENT_JUDGE_IDS``). On the
  Sonnet headline this is exactly the 12 "correct in substance" ids of ``results/w8-ablation.json``.

Flag metrics, over all questions of a split, with an abstention or fallback counted as flagged (the reviewer sees
"no answer" and handles it): flag rate, share of wrong answers flagged (recall), accuracy of unflagged answers,
accuracy of flagged answers. Signal choice is made on dev only (``tune``).

    python -m filings_analyst.eval.review_eval threeway --out results/review-threeway.json
    python -m filings_analyst.eval.review_eval flags --out results/review-flags.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from filings_analyst.eval import judge, metrics
from filings_analyst.eval.financebench import Question
from filings_analyst.eval.metrics import AnswerResult
from filings_analyst.eval.predictions import Prediction
from filings_analyst.rag import review

CORRECT, ABSTAINED, WRONG = "correct", "abstained", "wrong"
VERIFY_SIGNALS = ("verify_unsupported", "verify_off_question")  # rag.verify.SIGNALS (kept import-light here)
LENIENT_JUDGE_IDS = frozenset({  # w8-ablation failure_breakdown_headline d2_correct_rejected_by_judge
    "financebench_id_01865", "financebench_id_00684", "financebench_id_00494", "financebench_id_00299",
    "financebench_id_00382",
})
_PADDED = re.compile(r"(\d)\.(\d*?)0+(?!\d)")


def unpad_gold(gold: str) -> str:
    """Gold with trailing fraction zeros read as padding: "$4321.00" -> "$4321", "$5.60" -> "$5.6"."""
    return _PADDED.sub(lambda m: m.group(1) + ("." + m.group(2) if m.group(2) else ""), gold)


def outcome(q: Question, p: Prediction | None, verdicts: Mapping[str, bool], lenient: bool = False) -> str:
    """correct / abstained / wrong for one question, as ``scoring`` grades it (missing prediction: abstained)."""
    if p is None or p.abstained:
        return ABSTAINED
    gold = q.answer
    if p.result is not None:
        r = metrics.score_result(gold, p.result, p.abstained, q.question)
    else:
        r = metrics.score_answer(gold, p.answer, p.abstained, q.question)
    if r is AnswerResult.NEEDS_JUDGE:
        r = AnswerResult.CORRECT if verdicts.get(q.id) else AnswerResult.INCORRECT
    if r is AnswerResult.CORRECT:
        return CORRECT
    if lenient:
        if q.id in LENIENT_JUDGE_IDS:
            return CORRECT
        padded = unpad_gold(gold)
        if padded != gold and metrics.is_numeric_gold(gold):
            r2 = (metrics.score_result(padded, p.result, False, q.question) if p.result is not None
                  else metrics.score_answer(padded, p.answer, False, q.question))
            if r2 is AnswerResult.CORRECT:
                return CORRECT
    return WRONG


def outcomes(
    questions: Sequence[Question], preds: Mapping[str, Prediction], verdicts: Mapping[str, bool], lenient: bool = False,
) -> dict[str, str]:
    return {q.id: outcome(q, preds.get(q.id), verdicts, lenient) for q in questions}


def threeway(oc: Mapping[str, str], ids: Iterable[str]) -> dict[str, Any]:
    ids = list(ids)
    n = len(ids)
    c = {k: sum(oc[i] == k for i in ids) for k in (CORRECT, ABSTAINED, WRONG)}
    answered = c[CORRECT] + c[WRONG]
    return {
        "n": n, **c,
        "accuracy": c[CORRECT] / n if n else None,
        "confident_wrong_rate": c[WRONG] / n if n else None,  # wrong answers given (not abstained) / all questions
        "wrong_among_answered": c[WRONG] / answered if answered else None,
        "wrong_ids": sorted(i for i in ids if oc[i] == WRONG),
        "abstained_ids": sorted(i for i in ids if oc[i] == ABSTAINED),
    }


def verdicts_for(questions: Sequence[Question], preds: Mapping[str, Prediction], judgments: Path | None) -> dict[str, bool]:
    if judgments is None:
        return {}
    cache = judge.load_judgments(judgments)
    return {q.id: j.verdict for q, _, j in judge.judged_items(list(questions), dict(preds), cache, judge.DEFAULT_MODEL)}


# ---- flags -------------------------------------------------------------------

def flag_metrics(oc: Mapping[str, str], flagged: Mapping[str, bool], ids: Iterable[str]) -> dict[str, Any]:
    """Flag rate, wrong caught, accuracy of unflagged / flagged answers. Abstentions count as flagged and as not correct
    (the default scorer counts them wrong): ``wrong_flagged`` covers wrong answers and abstentions together."""
    ids = list(ids)
    n = len(ids)
    fl = [i for i in ids if flagged[i] or oc[i] == ABSTAINED]
    un = [i for i in ids if i not in set(fl)]
    not_ok = [i for i in ids if oc[i] != CORRECT]
    wrong_answers = [i for i in ids if oc[i] == WRONG]
    return {
        "n": n, "flagged": len(fl), "flag_rate": len(fl) / n if n else None,
        "not_correct": len(not_ok),
        "not_correct_flagged": sum(i in set(fl) for i in not_ok),
        "share_not_correct_flagged": sum(i in set(fl) for i in not_ok) / len(not_ok) if not_ok else None,
        "wrong_answers": len(wrong_answers),
        "share_wrong_answers_flagged": sum(i in set(fl) for i in wrong_answers) / len(wrong_answers) if wrong_answers else None,
        "unflagged": len(un), "unflagged_correct": sum(oc[i] == CORRECT for i in un),
        "accuracy_unflagged": sum(oc[i] == CORRECT for i in un) / len(un) if un else None,
        "accuracy_flagged": sum(oc[i] == CORRECT for i in fl) / len(fl) if fl else None,
        "unflagged_wrong_ids": sorted(i for i in un if oc[i] != CORRECT),
    }


def flags_from(signals: Mapping[str, Mapping[str, bool]], chosen: Sequence[str]) -> dict[str, bool]:
    return {i: any(s.get(k) for k in chosen) for i, s in signals.items()}


def signal_table(oc: Mapping[str, str], signals: Mapping[str, Mapping[str, bool]], ids: Sequence[str]) -> dict[str, Any]:
    """Per signal on ``ids``: how many answers it fires on, how many of those are not correct."""
    out = {}
    for name in review.SIGNALS:
        fired = [i for i in ids if signals[i].get(name)]
        bad = sum(oc[i] != CORRECT for i in fired)
        out[name] = {"fires": len(fired), "not_correct": bad, "correct": len(fired) - bad}
    return out


def greedy_path(
    oc: Mapping[str, str], signals: Mapping[str, Mapping[str, bool]], ids: Sequence[str], start: Sequence[str] = ("no_answer",),
    candidates: Sequence[str] = review.SIGNALS,
) -> list[dict[str, Any]]:
    """Forward selection on ``ids``: each step adds the signal that catches the most not-correct answers per correct
    answer newly flagged (ties: more caught). Returns the path of operating points."""
    chosen = list(start)
    path = [{"signals": list(chosen), **flag_metrics(oc, flags_from(signals, chosen), ids)}]
    left = [s for s in candidates if s not in chosen]
    while left:
        cur = flags_from(signals, chosen)

        def gain(s: str, cur: Mapping[str, bool] = cur) -> tuple[float, int]:
            new = [i for i in ids if signals[i].get(s) and not cur[i] and oc[i] != ABSTAINED]
            bad = sum(oc[i] != CORRECT for i in new)
            good = len(new) - bad
            return (bad / (good + 1), bad)

        best = max(left, key=gain)
        if gain(best)[1] == 0:
            break
        chosen.append(best)
        left.remove(best)
        path.append({"signals": list(chosen), **flag_metrics(oc, flags_from(signals, chosen), ids)})
    return path


def page_texts_from(
    retrieval_rows: Mapping[str, Sequence[str]], chunk_text: Mapping[str, tuple[str, int, str]],
) -> dict[str, dict[tuple[str, int], list[str]]]:
    """qid -> (doc, page) -> texts of the excerpts shown, from ``<run>.retrieval.jsonl`` chunk ids."""
    out: dict[str, dict[tuple[str, int], list[str]]] = {}
    for qid, ids in retrieval_rows.items():
        pages: dict[tuple[str, int], list[str]] = {}
        for cid in ids:
            if cid in chunk_text:
                doc, page, text = chunk_text[cid]
                pages.setdefault((doc, page), []).append(text)
        out[qid] = pages
    return out


def read_retrieval(path: Path) -> dict[str, list[str]]:
    with Path(path).open(encoding="utf-8") as f:
        return {r["financebench_id"]: [h["chunk_id"] for h in r["hits"]] for r in map(json.loads, filter(str.strip, f))}


def signals_for_run(
    questions: Sequence[Question], traces: Mapping[str, dict], pages: Mapping[str, Mapping[tuple[str, int], Sequence[str]]],
) -> dict[str, dict[str, bool]]:
    out = {}
    for q in questions:
        t = traces.get(q.id)
        if t is None:
            out[q.id] = {**dict.fromkeys(review.SIGNALS, False), "no_answer": True}
        else:  # live review blocks are recomputed too, so saved and live runs are scored the same way
            out[q.id] = review.compute_signals(t, q.question, pages.get(q.id, {}))
    return out


# ---- run loading (IO) ----------------------------------------------------------

def load_fb_run(pred: Path, judgments: Path | None, with_pages: bool = True, only_predicted: bool = False) -> dict[str, Any]:
    """FinanceBench run: questions, predictions, verdicts, traces and page texts. ``only_predicted`` keeps the
    questions the run has predictions for (a partial run)."""
    from filings_analyst.eval.cli import DEFAULT_ROOT
    from filings_analyst.eval.financebench import load_documents, load_questions
    from filings_analyst.eval.predictions import load_predictions
    from filings_analyst.rag import context, corpus_build
    from filings_analyst.rag.numeric_check import load_traces

    questions = load_questions(DEFAULT_ROOT)
    preds = load_predictions(pred, questions, load_documents(DEFAULT_ROOT))
    traces = load_traces(Path(str(pred) + ".trace.jsonl"))
    all_questions = questions
    if only_predicted:
        questions = [q for q in questions if q.id in preds]
    pages: dict = {}
    if with_pages:
        chunks = corpus_build.build_chunks(DEFAULT_ROOT, Path("data/rag-cache"), all_questions, 1500, 200, "template",
                                           context.DEFAULT_MODEL, 300)
        chunk_text = {c.id: (c.doc_name, c.page, c.text) for c in chunks}
        pages = page_texts_from(read_retrieval(Path(str(pred) + ".retrieval.jsonl")), chunk_text)
    return {"questions": questions, "preds": preds, "verdicts": verdicts_for(questions, preds, judgments),
            "traces": traces, "pages": pages}


def load_golden_run(pred: Path, judgments: Path | None, with_pages: bool = True) -> dict[str, Any]:
    from filings_analyst.eval import golden
    from filings_analyst.eval.predictions import load_predictions
    from filings_analyst.rag.numeric_check import load_traces
    from filings_analyst.stage2 import rag_corpus

    every = golden.as_questions(golden.load_golden(golden.DEFAULT_PATH))
    preds = load_predictions(pred, every, rag_corpus.documents())
    traces = load_traces(Path(str(pred) + ".trace.jsonl"))
    answerable = [q for q in every if q.gold_pages]
    pages: dict = {}
    if with_pages:
        chunk_text = {c.id: (c.doc_name, c.page, c.text) for c in rag_corpus.chunks()}
        pages = page_texts_from(read_retrieval(Path(str(pred) + ".retrieval.jsonl")), chunk_text)
    return {"questions": every, "answerable": answerable, "unanswerable": [q for q in every if not q.gold_pages],
            "preds": preds, "verdicts": verdicts_for(answerable, preds, judgments), "traces": traces, "pages": pages}


def golden_outcomes(run: Mapping[str, Any]) -> dict[str, str]:
    """Answerable: as ``outcome``; unanswerable: abstaining is correct, any answer is wrong."""
    oc = outcomes(run["answerable"], run["preds"], run["verdicts"])
    for q in run["unanswerable"]:
        p = run["preds"].get(q.id)
        oc[q.id] = CORRECT if p is None or p.abstained else WRONG
    return oc


def split_ids(path: Path = Path("docs/splits/financebench-dev-test.json")) -> dict[str, list[str]]:
    from filings_analyst.eval.split import load_split

    s = load_split(path)
    return {"dev": list(s["dev"]), "test": list(s["test"])}


FB_RUNS = {  # name -> (predictions, judgments)
    "sonnet_headline": ("data/runs/w5-sonnet-check-fb.jsonl", "data/runs/w5-sonnet-check-fb.judgments.jsonl"),
    "haiku_agent": ("data/runs/rag/w5-agent-loop-v3.jsonl", "data/runs/rag/w5-agent-loop-v3.judgments.jsonl"),
}
GOLDEN_RUNS = {
    "sonnet_golden_v4": ("data/runs/w5-sonnet-check-golden-v4.jsonl", "data/runs/w5-sonnet-check-golden-v4.judgments.jsonl"),
    "haiku_golden_v4": ("data/runs/w5-golden-haiku-v4.jsonl", "data/runs/w5-golden-haiku-v4.judgments.jsonl"),
}


def _by_split(fn: Callable[[Iterable[str]], dict], splits: Mapping[str, Sequence[str]], all_ids: Sequence[str]) -> dict:
    return {"dev": fn(splits["dev"]), "test": fn(splits["test"]), "all": fn(all_ids)}


def cmd_threeway(args: argparse.Namespace) -> None:
    splits = split_ids()
    out: dict[str, Any] = {
        "note": ("Three-way re-scoring of saved runs, $0. correct / abstained / wrong per question; confident_wrong_rate = "
                 "wrong answers given (not abstained) / all questions. 'default' = the unchanged scorer; 'lenient' = "
                 "clearly labelled second reading (padded-zero golds read as padding + the 5 judge-rejected answers read "
                 "as correct in substance; on the Sonnet headline exactly the 12 'correct in substance' ids). Golden: "
                 "answerable questions as scored; unanswerable abstained = correct, answered = wrong."),
        "fb": {}, "golden": {},
    }
    for name, (pred, judg) in FB_RUNS.items():
        run = load_fb_run(Path(pred), Path(judg), with_pages=False)
        ids = [q.id for q in run["questions"]]
        row = {"predictions": pred, "judgments": judg}
        for reading in ("default", "lenient"):
            oc = outcomes(run["questions"], run["preds"], run["verdicts"], lenient=reading == "lenient")
            row[reading] = _by_split(lambda s, oc=oc: threeway(oc, s), splits, ids)
        out["fb"][name] = row
        d, le = row["default"]["all"], row["lenient"]["all"]
        print(f"{name}: default {d['correct']}/{d['abstained']}/{d['wrong']} cw {d['confident_wrong_rate']:.3f}; "
              f"lenient {le['correct']}/{le['abstained']}/{le['wrong']} cw {le['confident_wrong_rate']:.3f}")
    for name, (pred, judg) in GOLDEN_RUNS.items():
        run = load_golden_run(Path(pred), Path(judg), with_pages=False)
        oc = golden_outcomes(run)
        row = {"predictions": pred, "judgments": judg,
               "answerable": threeway(oc, [q.id for q in run["answerable"]]),
               "unanswerable": threeway(oc, [q.id for q in run["unanswerable"]])}
        out["golden"][name] = row
        print(f"{name}: answerable {row['answerable']['correct']}/{row['answerable']['abstained']}/{row['answerable']['wrong']}; "
              f"unanswerable wrong {row['unanswerable']['wrong']}")
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


def verify_cache_path(name: str) -> Path:
    return Path("data/runs/review") / f"{name}.verify.jsonl"


def load_any_run(name: str, with_pages: bool = True) -> dict[str, Any]:
    if name in FB_RUNS:
        pred, judg = FB_RUNS[name]
        return load_fb_run(Path(pred), Path(judg), with_pages)
    if name in GOLDEN_RUNS:
        pred, judg = GOLDEN_RUNS[name]
        run = load_golden_run(Path(pred), Path(judg), with_pages)
        return run
    raise SystemExit(f"unknown run {name!r}; known: {sorted(FB_RUNS) + sorted(GOLDEN_RUNS)}")


def verify_items(run: Mapping[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    """(key, question id, params) for every answered question of a run."""
    from filings_analyst.rag import verify

    items = []
    for q in run["questions"]:
        t = run["traces"].get(q.id)
        if not t or not t.get("final") or t["final"].get("abstained") or t.get("outcome") != "answered":
            continue
        passages = verify.passages_for(t, run["pages"].get(q.id, {}))
        answer = verify.answer_text(t)
        items.append((verify.verify_key(verify.MODEL, q.question, answer, passages), q.id,
                      verify.build_params(q.question, answer, passages)))
    return items


def cmd_verify(args: argparse.Namespace) -> None:
    from filings_analyst import batches, budget
    from filings_analyst.rag import verify

    run = load_any_run(args.run)
    cache_path = args.cache or verify_cache_path(args.run)
    cache = verify.load_cache(cache_path)
    items = [it for it in verify_items(run) if it[0] not in cache]
    usd = verify.estimate_usd([p for _, _, p in items])
    print(f"{args.run}: {len(items)} pending verification calls; estimated ${usd:.4f} (estimate)")
    if args.dry_run or not items:
        return
    if usd > args.max_usd:
        raise SystemExit(f"estimate ${usd:.4f} exceeds --max-usd {args.max_usd}")
    budget.check(usd)
    client = batches.make_client()
    created: list[str] = []
    verdicts, failures = verify.run_requests(client, items, created.append)
    verify.append_cache(cache_path, verdicts)
    spent = sum(verify.cost_usd(v) for v in verdicts)
    budget.record("review-verify", str(cache_path), spent, created[0] if created else None)
    print(f"verified {len(verdicts)}; failed {len(failures)}; cost ${spent:.4f} (logged to the ledger)")
    for f in failures:
        print(f"  {f}")


def run_signals(name: str, run: Mapping[str, Any], cache_path: Path | None = None) -> tuple[dict[str, dict[str, bool]], dict]:
    """Code signals for every question plus the verifier's signals from its cache (answered questions only; a
    missing verdict counts as not run: verify signals False, reported in ``verify``)."""
    from filings_analyst.rag import verify

    sig = signals_for_run(run["questions"], run["traces"], run["pages"])
    cache = verify.load_cache(cache_path or verify_cache_path(name))
    items = verify_items(run)
    found = [cache[k] for k, _, _ in items if k in cache]
    live, live_cost = 0, 0.0
    for k, qid, _ in items:
        lv = ((run["traces"].get(qid) or {}).get("review") or {}).get("verify")
        if isinstance(lv, dict) and lv.get("supported") is not None:  # verified live in the run
            live += 1
            live_cost += float(lv.get("cost_usd") or 0.0)
            sig[qid].update({"verify_unsupported": lv["supported"] != "yes", "verify_off_question": not lv["answers_question"]})
        elif isinstance(lv, dict) and lv.get("error"):
            sig[qid].update(dict.fromkeys(verify.SIGNALS, True))
        else:
            sig[qid].update(cache[k].signals() if k in cache else dict.fromkeys(verify.SIGNALS, False))
    for s in sig.values():
        for v in verify.SIGNALS:
            s.setdefault(v, False)
    from filings_analyst import pricing

    # direct-call price (the verification calls were sent with FA_NO_BATCH=1); estimate_usd applies the current discount
    cost = pricing.estimate_usd(verify.MODEL, sum(v.input_tokens for v in found), sum(v.output_tokens for v in found)) / pricing.discount()
    info = {"answered": len(items), "verified_from_cache": len(found), "verified_live": live,
            "live_cost_usd": live_cost, "live_cost_per_answer": live_cost / live if live else None,
            "cost_usd_direct_price": cost, "cost_per_answer_direct_price": cost / len(found) if found else None,
            "input_tokens_mean": sum(v.input_tokens for v in found) / len(found) if found else None}
    return sig, info


def fb_flag_report(name: str, run: Mapping[str, Any], splits: Mapping[str, Sequence[str]], tune: bool) -> dict[str, Any]:
    sig, info = run_signals(name, run)
    ids = [q.id for q in run["questions"]]
    out: dict[str, Any] = {"verify": info, "readings": {}}
    for reading in ("default", "lenient"):
        oc = outcomes(run["questions"], run["preds"], run["verdicts"], lenient=reading == "lenient")
        r: dict[str, Any] = {"operating_points": {
            op: _by_split(lambda s, chosen=chosen, oc=oc: flag_metrics(oc, flags_from(sig, chosen), s), splits, ids)
            for op, chosen in review.OPERATING_POINTS.items()
        }}
        if tune:
            r["dev_signal_table"] = signal_table(oc, sig, splits["dev"])
            r["dev_greedy_path"] = greedy_path(oc, sig, splits["dev"], candidates=(*review.SIGNALS, *VERIFY_SIGNALS))
        out["readings"][reading] = r
    out["signal_rates_all"] = {s: sum(v.get(s, False) for v in sig.values()) / len(sig) for s in next(iter(sig.values()))}
    return out


def golden_flag_report(name: str, run: Mapping[str, Any]) -> dict[str, Any]:
    sig, info = run_signals(name, run)
    oc = golden_outcomes(run)
    ans = [q.id for q in run["answerable"]]
    una = [q.id for q in run["unanswerable"]]
    answered = [i for i in ans if oc[i] != ABSTAINED]
    ops = {}
    for op, chosen in review.OPERATING_POINTS.items():
        fl = flags_from(sig, chosen)
        ops[op] = {
            "answerable": flag_metrics(oc, fl, ans),
            "flag_rate_answered_only": sum(fl[i] for i in answered) / len(answered) if answered else None,
            "unanswerable_answered_and_unflagged": sum(oc[i] == WRONG and not fl[i] for i in una),
        }
    return {"verify": info, "unanswerable_wrong_answers": sum(oc[i] == WRONG for i in una), "n_unanswerable": len(una),
            "operating_points": ops}


def cmd_flags(args: argparse.Namespace) -> None:
    splits = split_ids()
    fb_runs = dict(FB_RUNS)
    for spec in args.fb_run or []:
        name, rest = spec.split("=", 1)
        pred, judg = rest.split(",", 1)
        fb_runs[name] = (pred, judg)
    out: dict[str, Any] = {
        "note": ("Review flags (rag.review, rag.verify) scored against saved runs, $0 beyond the logged verification calls. "
                 "Signals and operating points were chosen on the 75 dev questions of the Sonnet headline run (default "
                 "scoring) only; test, all-150 and the golden set are read, not tuned. Metrics over all questions of a "
                 "split; an abstention or fallback counts as flagged and as not correct. 'lenient' as in "
                 "review-threeway.json. Golden: answerable questions; unanswerable reported separately."),
        "operating_points": {k: list(v) for k, v in review.OPERATING_POINTS.items()},
        "default_flag": list(review.FLAG_SIGNALS),
        "fb": {}, "golden": {},
    }
    for name, (pred, judg) in fb_runs.items():
        FB_RUNS.setdefault(name, (pred, judg))
        run = load_fb_run(Path(pred), Path(judg))
        out["fb"][name] = fb_flag_report(name, run, splits, tune=name == "sonnet_headline")
        for reading in ("default", "lenient"):
            for op in review.OPERATING_POINTS:
                m = out["fb"][name]["readings"][reading]["operating_points"][op]
                print(f"{name:18s} {reading:8s} {op:14s} " + "  ".join(
                    f"{sp}: flag {m[sp]['flag_rate']:.2f} caught {m[sp]['share_not_correct_flagged']:.2f} "
                    f"unfl acc {m[sp]['accuracy_unflagged'] or 0:.3f}" for sp in ("dev", "test", "all")))
    for name in GOLDEN_RUNS:
        run = load_golden_run(Path(GOLDEN_RUNS[name][0]), Path(GOLDEN_RUNS[name][1]))
        out["golden"][name] = g = golden_flag_report(name, run)
        for op, m in g["operating_points"].items():
            print(f"{name:18s} {op:14s} flag {m['answerable']['flag_rate']:.2f} (answered only "
                  f"{m['flag_rate_answered_only']:.2f}) unanswerable wrong {g['unanswerable_wrong_answers']}")
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


BUDGET_FALLBACK_IDS = ("financebench_id_01079", "financebench_id_00476", "financebench_id_00669", "financebench_id_00206")


def definition_stats(questions: Sequence[Question], traces: Mapping[str, dict]) -> dict[str, Any]:
    """agent-v4 definition field: answers resting on a derived calc, how many carry a definition, definition retries."""
    derived = with_def = def_retries = 0
    for q in questions:
        t = traces.get(q.id) or {}
        f = t.get("final")
        def_retries += any(str(r).startswith("definition:") for r in t.get("rejections") or [])
        if not f or f.get("abstained") or t.get("outcome") != "answered":
            continue
        if review.is_derived(t.get("calls") or [], f):
            derived += 1
            with_def += bool((f.get("definition") or "").strip())
    return {"answered_derived": derived, "with_definition": with_def, "questions_with_definition_retry": def_retries}


def cmd_live(args: argparse.Namespace) -> None:
    """A live run of the final build (partial runs allowed): three-way, flags as the run wrote them and as recomputed,
    paired comparison with a baseline run on the same questions, the definition field, the budget cases."""
    splits = split_ids()
    run = load_fb_run(args.predictions, args.judgments, only_predicted=True)
    ids = [q.id for q in run["questions"]]
    present = set(ids)
    sp = {k: [i for i in v if i in present] for k, v in splits.items()}
    base_pred, base_judg = FB_RUNS[args.baseline]
    base = load_fb_run(Path(base_pred), Path(base_judg), with_pages=False)
    base_q = [q for q in base["questions"] if q.id in present]
    sig, info = run_signals("live", run, cache_path=Path("data/runs/review/none.verify.jsonl"))
    live_flag = {i: bool(((run["traces"].get(i) or {}).get("review") or {}).get("needs_careful_check")) for i in ids}
    recomputed = flags_from(sig, review.FLAG_SIGNALS)
    out: dict[str, Any] = {
        "note": ("Final build (agent-v4 definition field, live review block with the Haiku verification call), Sonnet "
                 "5.5, frozen retrieval, token cap 150K. Partial run when n < 150: see 'scope'. Flag metrics as in "
                 "review-flags.json; 'flags_live' = needs_careful_check as the run wrote it. Baseline = the headline run "
                 "on the same questions."),
        "predictions": str(args.predictions), "scope": {k: len(v) for k, v in sp.items()}, "n": len(ids),
        "verify": info, "definition": definition_stats(run["questions"], run["traces"]),
        "flags_live_equal_recomputed": sum(live_flag[i] == recomputed[i] for i in ids),
        "readings": {},
    }
    groups = {k: v for k, v in sp.items() if v}
    groups["all_run"] = ids
    for reading in ("default", "lenient"):
        le = reading == "lenient"
        oc = outcomes(run["questions"], run["preds"], run["verdicts"], lenient=le)
        boc = outcomes(base_q, base["preds"], base["verdicts"], lenient=le)
        out["readings"][reading] = {
            "threeway": {k: threeway(oc, v) for k, v in groups.items()},
            "baseline_threeway": {k: threeway(boc, v) for k, v in groups.items()},
            "paired_vs_baseline": {k: {"gained": sorted(i for i in v if oc[i] == CORRECT and boc[i] != CORRECT),
                                       "lost": sorted(i for i in v if oc[i] != CORRECT and boc[i] == CORRECT)}
                                   for k, v in groups.items()},
            "flags_live": {k: flag_metrics(oc, live_flag, v) for k, v in groups.items()},
            "operating_points": {op: {k: flag_metrics(oc, flags_from(sig, chosen), v) for k, v in groups.items()}
                                 for op, chosen in review.OPERATING_POINTS.items()},
        }
    one = outcomes(run["questions"], run["preds"], run["verdicts"])
    out["budget_cases"] = {
        i: {k: (run["traces"].get(i) or {}).get(k) for k in ("outcome", "steps", "tokens")} | {"scored": one[i]}
        for i in args.budget_ids.split(",") if i in present
    }
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for reading, r in out["readings"].items():
        for k, tw in r["threeway"].items():
            b, m, pv = r["baseline_threeway"][k], r["flags_live"][k], r["paired_vs_baseline"][k]
            print(f"{reading:8s} {k:8s} n {tw['n']:3d} acc {tw['accuracy']:.3f} (baseline {b['accuracy']:.3f}) "
                  f"cw {tw['confident_wrong_rate']:.3f} gained {len(pv['gained'])} lost {len(pv['lost'])} | live flag "
                  f"{m['flag_rate']:.2f} caught {m['share_not_correct_flagged']} unflagged acc {m['accuracy_unflagged']}")
    print("definition:", out["definition"], "| live == recomputed:", out["flags_live_equal_recomputed"], "/", len(ids))
    print("budget cases:", out["budget_cases"])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="review-eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("threeway", help="three-way re-scoring of the saved runs")
    p.add_argument("--out", type=Path, default=Path("results/review-threeway.json"))
    p.set_defaults(func=cmd_threeway)
    p = sub.add_parser("verify", help="the optional Haiku verification call over a saved run's answers (paid, cached)")
    p.add_argument("--run", required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--max-usd", type=float, default=0.50)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_verify)
    p = sub.add_parser("flags", help="flag metrics per operating point on the saved runs (dev tuning, test/all/golden read)")
    p.add_argument("--out", type=Path, default=Path("results/review-flags.json"))
    p.add_argument("--fb-run", action="append", help="extra FinanceBench run: name=predictions,judgments")
    p.set_defaults(func=cmd_flags)
    p = sub.add_parser("live", help="score a live run of the final build against a saved baseline run")
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--judgments", type=Path, required=True)
    p.add_argument("--baseline", default="sonnet_headline")
    p.add_argument("--budget-ids", default=",".join(BUDGET_FALLBACK_IDS), help="the headline's budget-fallback questions")
    p.add_argument("--out", type=Path, default=Path("results/review-sonnet.json"))
    p.set_defaults(func=cmd_live)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
