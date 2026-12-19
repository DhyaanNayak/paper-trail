"""fa-eval: score a run, write an oracle run, validate the dataset."""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import random
from pathlib import Path

from pypdf import PdfReader

from filings_analyst import budget, pricing
from filings_analyst.env import load_env_var
from filings_analyst.eval import calibration, judge, metrics
from filings_analyst.eval.financebench import load_documents, load_questions, pdf_path
from filings_analyst.eval.predictions import load_predictions, oracle_predictions, write_predictions
from filings_analyst.eval.scoring import GroupScore, score_run
from filings_analyst.eval.split import load_split
from filings_analyst.rag import chunking, context, corpus_build
from filings_analyst.rag.numeric_check import load_traces

DEFAULT_ROOT = Path("data/financebench")


def _fmt(v: float | None, digits: int = 3) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def format_table(card_groups: dict[str, GroupScore]) -> str:
    head = f"{'group':<20}{'n':>5}{'R@1':>7}{'R@5':>7}{'R@10':>7}{'hit@1':>7}{'hit@10':>8}{'MRR':>7}{'nGrad':>6}{'acc(numeric)':>13}"
    head2 = (
        f"{'ok':>5}{'bad':>5}{'judge':>6}{'abst':>5}{'miss':>5}{'cost$':>9}{'nCost':>6}"
        f"{'p50s':>7}{'p95s':>7}{'judged':>7}{'acc(all)':>9}"
    )
    lines = [head + head2]
    for name, g in card_groups.items():
        lines.append(
            f"{name:<20}{g.n:>5}{_fmt(g.recall_at_1):>7}{_fmt(g.recall_at_5):>7}"
            f"{_fmt(g.recall_at_10):>7}{_fmt(g.hit_at_1):>7}{_fmt(g.hit_at_10):>8}{_fmt(g.mrr):>7}{g.n_numeric_gradable:>6}{_fmt(g.accuracy_numeric):>13}"
            f"{g.correct:>5}{g.incorrect:>5}{g.needs_judge:>6}{g.abstained:>5}{g.missing_prediction:>5}"
            f"{_fmt(g.total_cost_usd, 4):>9}{g.n_cost_reported:>6}{_fmt(g.median_latency_s):>7}{_fmt(g.p95_latency_s):>7}"
            f"{g.n_judged:>7}{_fmt(g.accuracy_all):>9}"
        )
    return "\n".join(lines)


def _chunk_texts(args: argparse.Namespace, questions: list) -> dict[str, list[str]]:
    """financebench_id -> texts of the chunks the run retrieved (``<predictions>.retrieval.jsonl``), for the calc audit."""
    path = args.retrieval or args.predictions.with_name(args.predictions.name + ".retrieval.jsonl")
    with path.open(encoding="utf-8") as f:
        hits = {r["financebench_id"]: [h["chunk_id"] for h in r["hits"]] for r in map(json.loads, filter(str.strip, f))}
    if getattr(args, "golden", None):
        from filings_analyst.stage2 import rag_corpus

        rag_corpus.check_chunking(args.chunker, args.min_chars, args.size, args.overlap)
        chunks = rag_corpus.chunks()
    else:
        chunks = corpus_build.build_chunks(
            args.root, args.cache, questions, args.size, args.overlap, args.chunker, context.DEFAULT_MODEL, args.min_chars,
        )
    text = {c.id: c.text for c in chunks}
    missing = sorted({i for ids in hits.values() for i in ids} - text.keys())
    if missing:
        raise SystemExit(f"{path}: chunk ids not produced by --chunker {args.chunker} (size/overlap?): {missing[:5]}")
    return {qid: [text[i] for i in ids] for qid, ids in hits.items()}


def _golden_inputs(args: argparse.Namespace) -> tuple[list, dict, dict]:
    """(answerable questions, predictions for them, unanswerable block) for ``score --golden``."""
    from filings_analyst.eval import golden, unanswerable
    from filings_analyst.stage2 import rag_corpus

    if args.split_file:
        raise SystemExit("--split-file is the FinanceBench split; the stage 2 golden set has none")
    rows = golden.load_golden(args.golden)
    questions = golden.as_questions(rows)
    preds = load_predictions(args.predictions, questions, rag_corpus.documents())
    unans = [q for q in questions if not q.gold_pages]
    kinds = {
        g.id: g.unanswerable_kind or ("outside_company" if not g.companies[0].get("key") else "out_of_window")
        for g in rows if not g.answerable
    }
    block = unanswerable.score_unanswerable(unans, preds, kinds)
    answerable = [q for q in questions if q.gold_pages]
    return answerable, {i: p for i, p in preds.items() if i in {q.id for q in answerable}}, block


def _cmd_score(args: argparse.Namespace) -> None:
    unans_block = None
    if args.golden:
        questions, preds, unans_block = _golden_inputs(args)
    else:
        questions = load_questions(args.root)
        preds = load_predictions(args.predictions, questions, load_documents(args.root))
    verdicts = {}
    if args.judgments:
        cache = judge.load_judgments(args.judgments)
        verdicts = {q.id: j.verdict for q, _, j in judge.judged_items(questions, preds, cache, args.model)}
    traces = load_traces(args.traces) if args.traces else None
    chunk_texts = _chunk_texts(args, questions) if traces is not None else None
    card = score_run(questions, preds, verdicts, traces, chunk_texts, args.gold_padding)
    if args.gold_padding != "strict":
        print(f"gold padding: {args.gold_padding} (trailing fraction zeros in numeric golds read as padding; not the default)")
    print(format_table({"overall": card.overall, **card.by_question_type}))
    out = card.to_dict()
    if args.gold_padding != "strict":  # strict output files stay byte-identical to before the flag existed
        out = {"gold_padding": args.gold_padding, **out}
    if traces is not None:
        o = card.overall
        print(f"numeric answers: {o.numeric_answers}; with a valid tool call: {o.numeric_with_valid_tool_call}; "
              f"numeric_tool_call_rate: {_fmt(o.numeric_tool_call_rate)}; "
              f"get_fact {o.get_fact_calls}, calc {o.calc_calls}, rounds {o.tool_rounds}")
        print(f"calc audit: {o.calc_audit}; model_computed_numeric (C2 + D): {o.model_computed_numeric}")
    if args.split_file:
        split = load_split(args.split_file)
        out["splits"] = {}
        for name in ("dev", "test"):
            ids = set(split[name])
            subset = score_run(
                [q for q in questions if q.id in ids],
                {i: p for i, p in preds.items() if i in ids},
                {i: v for i, v in verdicts.items() if i in ids},
                {i: t for i, t in traces.items() if i in ids} if traces is not None else None,
                {i: t for i, t in chunk_texts.items() if i in ids} if chunk_texts is not None else None,
                args.gold_padding,
            )
            print(f"-- {name}")
            print(format_table({"overall": subset.overall, **subset.by_question_type}))
            out["splits"][name] = subset.to_dict()
    if unans_block is not None:
        o = unans_block["overall"]
        print(f"unanswerable: n {o['n']}; abstained {o['abstained']}; wrong answers {o['wrong_answers']}; "
              f"missing {o['missing_prediction']}; wrong_answer_rate {_fmt(o['wrong_answer_rate'])}")
        out["unanswerable"] = unans_block
        if args.unanswerable_out:
            args.unanswerable_out.parent.mkdir(parents=True, exist_ok=True)
            doc = {"predictions": str(args.predictions), "golden": str(args.golden), **unans_block}
            args.unanswerable_out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def _golden_answerable(path: Path, predictions: Path) -> tuple[list, dict]:
    """Answerable golden-set questions and their predictions (free-text golds, e.g. the narrative category, need the judge)."""
    from filings_analyst.eval import golden
    from filings_analyst.stage2 import rag_corpus

    every = golden.as_questions(golden.load_golden(path))  # a run holds predictions for the unanswerable split too
    preds = load_predictions(predictions, every, rag_corpus.documents())
    questions = [q for q in every if q.gold_pages]
    keep = {q.id for q in questions}
    return questions, {i: p for i, p in preds.items() if i in keep}


def _cmd_judge(args: argparse.Namespace) -> None:
    pricing.require_priced(args.model)
    if args.golden:
        questions, preds = _golden_answerable(args.golden, args.predictions)
    else:
        questions = load_questions(args.root)
        preds = load_predictions(args.predictions, questions, load_documents(args.root))
    items = judge.pending(questions, preds, judge.load_judgments(args.cache), args.model)
    if args.dry_run:
        chars = sum(len(judge.SYSTEM_PROMPT) + len(q.question) + len(q.answer) + len(p.answer) for q, p, _ in items)
        print(f"pending: {len(items)}; ~{chars // 4} input tokens (chars/4)")
        return
    sidecar = args.cache.with_name(args.cache.name + ".batch")
    if args.discard_pending_batch:
        sidecar.unlink(missing_ok=True)
    elif sidecar.exists() and not args.resume_batch:
        raise SystemExit(
            f"{sidecar} exists: a batch was created but not collected ({sidecar.read_text(encoding='utf-8').strip()}). "
            "Pass --resume-batch ID to collect it, or --discard-pending-batch to abandon it."
        )
    if not args.resume_batch and len(items) > args.max_requests:
        raise SystemExit(f"{len(items)} pending exceeds --max-requests {args.max_requests}")
    if not items:
        print("nothing pending")
        return
    if not args.resume_batch:
        chars = sum(len(judge.SYSTEM_PROMPT) + len(q.question) + len(q.answer) + len(p.answer) for q, p, _ in items)
        budget.check(judge.estimate_request_usd(args.model, chars // 4, len(items)))
    import anthropic

    load_env_var("ANTHROPIC_API_KEY")
    client = anthropic.Anthropic()
    created: list[str] = []
    if args.resume_batch:
        created.append(args.resume_batch)
        judgments, failures = judge.resume_batch(client, args.resume_batch, items, args.model)
    else:
        def record(batch_id: str) -> None:
            created.append(batch_id)
            args.cache.parent.mkdir(parents=True, exist_ok=True)
            sidecar.write_text(json.dumps({
                "batch_id": batch_id, "model": args.model, "effort": args.effort,
                "created": datetime.datetime.now(datetime.UTC).isoformat(), "n": len(items),
            }) + "\n", encoding="utf-8")

        judgments, failures = judge.run_batch(client, items, args.model, args.effort, on_created=record)
    judge.append_judgments(args.cache, judgments)
    sidecar.unlink(missing_ok=True)
    print(f"judged: {len(judgments)}; failed: {len(failures)}")
    for f in failures:
        print(f"  {f}")
    usd = judge.estimate_cost_usd(judgments)
    budget.record("judge", str(args.cache), usd, created[0] if created else None)
    print(f"estimated cost: ${usd:.4f}")


def _cmd_judge_sample(args: argparse.Namespace) -> None:
    if args.stratify == "kind" and not args.kinds:
        raise SystemExit("--stratify kind requires --kinds")
    kinds = calibration.load_kinds(args.kinds) if args.kinds else None
    questions = load_questions(args.root)
    preds = load_predictions(args.predictions, questions, load_documents(args.root))
    items = judge.judged_items(questions, preds, judge.load_judgments(args.cache), args.model)
    if kinds is not None:
        missing = sorted(q.id for q, _, _ in items if q.id not in kinds)
        if missing:
            raise SystemExit(f"{args.kinds}: no kind for {', '.join(missing)}")
        stale = sorted(
            q.id for q, p, _ in items
            if kinds[q.id]["answer_sha"] not in (None, calibration.answer_sha(p.answer))
        )
        if stale:
            raise SystemExit(f"{args.kinds}: answer changed since perturb for {', '.join(stale)}")
    if args.stratify == "none":
        items = random.Random(args.seed).sample(items, min(args.n, len(items)))
    else:
        by = (lambda it: it[2].verdict) if args.stratify == "verdict" else (lambda it: kinds[it[0].id]["kind"])
        items = calibration.stratified_sample(items, args.n, args.seed, by)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    verdict = lambda j: "correct" if j.verdict else "incorrect"  # noqa: E731
    with args.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if args.blind:
            w.writerow(["id", "question", "gold", "answer", "human_verdict"])
            for q, p, _ in items:
                w.writerow([q.id, q.question, q.answer, p.answer, ""])
        else:
            w.writerow(["id", "question", "gold", "answer", "judge_verdict", "human_verdict"] + (["kind"] if kinds else []))
            for q, p, j in items:
                w.writerow([q.id, q.question, q.answer, p.answer, verdict(j), ""] + ([kinds[q.id]["kind"]] if kinds else []))
    if args.blind:
        key_path = args.out.with_name(args.out.stem + ".key.csv")
        with key_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "judge_verdict", "answer_sha"] + (["kind"] if kinds else []))
            for q, p, j in items:
                w.writerow([q.id, verdict(j), calibration.answer_sha(p.answer)] + ([kinds[q.id]["kind"]] if kinds else []))
        print(f"wrote key to {key_path}")
    print(f"wrote {len(items)} rows to {args.out}")


def _read_key(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def _cmd_calibrate(args: argparse.Namespace) -> None:
    with args.labels.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if "judge_verdict" not in (reader.fieldnames or []) and not args.key:
            raise SystemExit(f"{args.labels} has no judge_verdict column (blind sample): pass --key <labels>.key.csv")
        all_rows = [{**r, "human_verdict": r["human_verdict"].strip().lower()} for r in reader]
    rows = [r for r in all_rows if r["human_verdict"] in ("correct", "incorrect")]
    skipped = sum(1 for r in all_rows if r["human_verdict"]) - len(rows)
    if skipped:
        print(f"skipped {skipped} rows with unrecognized human_verdict")
    if not rows:
        raise SystemExit(f"{args.labels}: no rows with human_verdict in {{correct, incorrect}}")
    if args.key:
        key = _read_key(args.key)
        missing = [r["id"] for r in rows if r["id"] not in key]
        if missing:
            raise SystemExit(f"{args.key}: missing ids {', '.join(missing)}")
        stale = [r["id"] for r in rows if key[r["id"]]["answer_sha"] != calibration.answer_sha(r["answer"])]
        if stale:
            raise SystemExit(f"{args.key}: answer differs from {args.labels} for {', '.join(stale)}")
        rows = [{**r, **{k: v for k, v in key[r["id"]].items() if k not in ("id", "answer_sha")}} for r in rows]
    bad = sorted({r["judge_verdict"] for r in rows} - {"correct", "incorrect"})
    if bad:
        raise SystemExit(f"judge_verdict must be correct|incorrect, got {bad}")
    pairs = [(r["judge_verdict"] == "correct", r["human_verdict"] == "correct") for r in rows]
    a = calibration.agreement(pairs)
    print(f"labelled: {a.n}; agreement: {a.accuracy:.3f}")
    for (j, h), n in {("correct", "correct"): a.tp, ("correct", "incorrect"): a.fp,
                      ("incorrect", "correct"): a.fn, ("incorrect", "incorrect"): a.tn}.items():
        print(f"  judge={j:<9} human={h:<9} {n}")
    print(f"kappa: {_fmt(a.kappa)}; judge precision(correct): {_fmt(a.precision)}; recall(correct): {_fmt(a.recall)}")
    if all(r.get("kind") for r in rows):
        print(f"  {'kind':<10}{'n':>4}{'agree':>8}{'prec':>7}{'rec':>7}")
        for kind in sorted({r["kind"] for r in rows}):
            k = calibration.agreement([pr for r, pr in zip(rows, pairs, strict=True) if r["kind"] == kind])
            print(f"  {kind:<10}{k.n:>4}{_fmt(k.accuracy):>8}{_fmt(k.precision):>7}{_fmt(k.recall):>7}")


def _cmd_perturb(args: argparse.Namespace) -> None:
    results = calibration.perturb(load_questions(args.root), args.seed)
    write_predictions(args.out, [p for p, _ in results])
    kinds_path = args.out.with_name(args.out.name + ".kinds.json")
    calibration.write_kinds(kinds_path, {
        p.id: {"kind": kind, "answer_sha": calibration.answer_sha(p.answer)} for p, kind in results
    })
    counts = {k: sum(kind == k for _, kind in results) for k in calibration.KINDS}
    print(f"wrote {len(results)} predictions to {args.out} and kinds to {kinds_path}")
    print("  " + ", ".join(f"{k}: {n}" for k, n in counts.items()))


def _cmd_oracle(args: argparse.Namespace) -> None:
    preds = oracle_predictions(load_questions(args.root))
    write_predictions(args.out, preds)
    print(f"wrote {len(preds)} oracle predictions to {args.out}")


def _cmd_validate(args: argparse.Namespace) -> None:
    questions = load_questions(args.root)
    documents = load_documents(args.root)
    names = {d.doc_name for d in documents}
    errors = [f"{q.id}: doc {q.doc_name} not in document info" for q in questions if q.doc_name not in names]
    page_counts: dict[str, int] = {}
    wanted = {q.doc_name for q in questions} | {e.doc_name for q in questions for e in q.evidence}
    for name in sorted(wanted):
        page_counts[name] = len(PdfReader(pdf_path(args.root, name)).pages)
    for q in questions:
        for e in q.evidence:
            if e.page >= page_counts[e.doc_name]:
                errors.append(f"{q.id}: page {e.page} out of range for {e.doc_name} ({page_counts[e.doc_name]} pages)")
    if errors:
        raise SystemExit("validation failed:\n" + "\n".join(errors))
    print(f"ok: {len(questions)} questions, {len(documents)} documents, {len(page_counts)} PDFs opened")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fa-eval")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="FinanceBench checkout")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("score", help="score a predictions JSONL")
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--judgments", type=Path, help="judgment cache JSONL (see `judge`)")
    p.add_argument("--model", default=judge.DEFAULT_MODEL, help="model the judgments were made with")
    p.add_argument("--split-file", type=Path, help="dev/test split JSON; adds per-split scorecards under `splits`")
    p.add_argument("--traces", type=Path,
                   help="<predictions>.trace.jsonl from `run-numeric`; adds numeric_tool_call_rate and the calc audit")
    p.add_argument("--retrieval", type=Path, help="<predictions>.retrieval.jsonl (default) read with --traces for the calc audit")
    p.add_argument("--cache", type=Path, default=Path("data/rag-cache"), help="parse cache, to rebuild chunk texts for the calc audit")
    p.add_argument("--chunker", choices=chunking.CHUNKERS, default="tables", help="chunker of the run being audited")
    p.add_argument("--size", type=int, default=1500, help="chunk size in characters of that run")
    p.add_argument("--overlap", type=int, default=200, help="chunk overlap in characters of that run")
    p.add_argument("--min-chars", type=int, default=0, help="--min-chars of that run (chunks are rebuilt exactly as the run indexed them)")
    p.add_argument("--golden", type=Path, help="score a stage 2 golden-set run (data/golden/stage2-golden.jsonl): answerable questions "
                   "in the scorecard, the unanswerable split under `unanswerable`")
    p.add_argument("--unanswerable-out", type=Path, help="with --golden: also write the unanswerable block here")
    p.add_argument("--gold-padding", choices=metrics.GOLD_PADDING_MODES, default="strict",
                   help="strict (default, the headline): a numeric gold's written decimals are its precision; tolerant: "
                   "trailing zeros after the decimal point of a gold are padding ($4321.00 read as $4321). Numeric "
                   "comparison only; judge verdicts are unchanged")
    p.set_defaults(func=_cmd_score)
    p = sub.add_parser("judge", help="grade needs_judge answers with the Batches API")
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--model", default=judge.DEFAULT_MODEL)
    p.add_argument("--effort", choices=judge.EFFORTS, default="low")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-requests", type=int, default=200)
    p.add_argument("--resume-batch", metavar="ID", help="collect a previously created batch instead of creating one")
    p.add_argument("--discard-pending-batch", action="store_true", help="delete the <cache>.batch sidecar and continue")
    p.add_argument("--golden", type=Path, help="judge a stage 2 golden-set run (answerable questions) instead of FinanceBench")
    p.set_defaults(func=_cmd_judge)
    p = sub.add_parser("judge-sample", help="write a CSV sample of judged items for hand labelling")
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--model", default=judge.DEFAULT_MODEL)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stratify", choices=("none", "verdict", "kind"), default="none")
    p.add_argument("--kinds", type=Path, help="<predictions>.kinds.json from `perturb`; adds a kind column")
    p.add_argument("--blind", action="store_true", help="hide judge_verdict; write it to <out stem>.key.csv")
    p.set_defaults(func=_cmd_judge_sample)
    p = sub.add_parser("calibrate", help="judge vs human agreement from a labelled CSV")
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--key", type=Path, help="key CSV from a --blind judge-sample (judge_verdict[, kind] by id)")
    p.set_defaults(func=_cmd_calibrate)
    p = sub.add_parser("perturb", help="write predictions mixing gold and deliberately wrong answers")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_perturb)
    p = sub.add_parser("oracle", help="write gold-evidence/gold-answer predictions")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=_cmd_oracle)
    p = sub.add_parser("validate", help="check dataset and PDFs")
    p.set_defaults(func=_cmd_validate)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
