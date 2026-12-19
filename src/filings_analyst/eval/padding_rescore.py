"""Re-score every row of the week 8 ablation table under both gold-padding readings. $0: no model calls.

The strict scorer (``metrics.GOLD_PADDING_MODES[0]``) is the default and the headline. This module re-reads each row's
saved predictions and judgments, checks that the strict reading reproduces the row's recorded accuracy exactly, then
scores the same answers with ``gold_padding="tolerant"`` (trailing fraction zeros in numeric golds read as padding)
and stores the result as a second column, ``tolerant``, on each row of ``results/w8-ablation.json``. Judge verdicts
are reused unchanged; only numeric verdicts can move.

    python -m filings_analyst.eval.padding_rescore            # print strict vs tolerant per row
    python -m filings_analyst.eval.padding_rescore --write    # also update results/w8-ablation.json

Needs the FinanceBench checkout (``data/financebench``) and the saved runs under ``data/runs`` (both local only).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from filings_analyst.eval import judge
from filings_analyst.eval.financebench import load_documents, load_questions
from filings_analyst.eval.predictions import load_predictions
from filings_analyst.eval.scoring import score_run
from filings_analyst.eval.split import load_split

ABLATION = Path("results/w8-ablation.json")
SPLIT_FILE = Path("docs/splits/financebench-dev-test.json")
# Saved predictions behind each ablation row (judgments: same stem + .judgments.jsonl).
RUNS = {
    "w1-naive": "data/runs/rag/naive-k10",
    "w1-filter": "data/runs/rag/dense-cy-k10",
    "w2-section": "data/runs/rag/w2-section",
    "w2-tables": "data/runs/rag/w2-tables",
    "w2-template": "data/runs/rag/w2-template",
    "w2-llm": "data/runs/rag/w2-llm",
    "w3-frozen": "data/runs/rag/w3-hybrid-rerank",
    "w4-numeric": "data/runs/rag/w4-numeric",
    "w5-calc-only": "data/runs/rag/w5-calc-only",
    "w5-numeric": "data/runs/rag/w5-xbrl-v3",
    "w5-agent": "data/runs/rag/w5-agent-loop-v3",
    "w8-agent-newret": "data/runs/w8-agent-newret-haiku",
    "w8-agent-newret-k20": "data/runs/w8-agent-newret-k20-dev-haiku",
    "w8-agent-newret-concise": "data/runs/w8-agent-newret-concise-dev-haiku",
    "w3-sonnet": "data/runs/rag/w3-sonnet-check",
    "w8-sonnet-newret": "data/runs/w8-sonnet-newret",
    "headline": "data/runs/w5-sonnet-check-fb",
}
NOTE = (
    "Second column, not the headline. 'tolerant' = the same saved predictions and judgments re-scored with "
    "`fa-eval score --gold-padding tolerant` (trailing zeros after the decimal point of a numeric gold read as padding: "
    "\"$4321.00\" as \"$4321\"); judge verdicts unchanged. Computed by `python -m filings_analyst.eval.padding_rescore "
    "--write`, which first checks that the strict reading reproduces each row's recorded accuracy. $0, no model calls."
)


def _block(card) -> dict:
    o = card.overall
    return {
        "n": o.n, "correct": o.correct, "accuracy": round(o.accuracy_all, 4) if o.accuracy_all is not None else None,
        "numeric_accuracy": round(o.accuracy_numeric, 4) if o.accuracy_numeric is not None else None,
    }


def rescore(root: Path = Path("data/financebench")) -> tuple[dict, list[str]]:
    """({row id: {mode: {split: block}}}, mismatches between the strict reading and the recorded row)."""
    questions = load_questions(root)
    docs = load_documents(root)
    split = load_split(SPLIT_FILE)
    rows = json.loads(ABLATION.read_text(encoding="utf-8"))["rows"]
    out: dict[str, dict] = {}
    problems: list[str] = []
    for row in rows:
        stem = RUNS[row["id"]]
        preds = load_predictions(Path(stem + ".jsonl"), questions, docs)
        cache = judge.load_judgments(Path(stem + ".judgments.jsonl"))
        verdicts = {q.id: j.verdict for q, _, j in judge.judged_items(questions, preds, cache, judge.DEFAULT_MODEL)}
        res: dict[str, dict] = {"strict": {}, "tolerant": {}}
        for name in ("dev", "test", "all"):
            ids = {q.id for q in questions} if name == "all" else set(split[name])
            if name == "all" and not ids <= set(preds):
                continue  # dev-only rows have no all-150 figure
            if not ids & set(preds):
                continue
            qs = [q for q in questions if q.id in ids]
            p = {i: x for i, x in preds.items() if i in ids}
            v = {i: x for i, x in verdicts.items() if i in ids}
            for mode in ("strict", "tolerant"):
                res[mode][name] = _block(score_run(qs, p, v, gold_padding=mode))
            recorded = (row.get(name) or {}).get("accuracy")
            if recorded is not None and res["strict"][name]["accuracy"] != round(recorded, 4):
                problems.append(f"{row['id']} {name}: strict {res['strict'][name]['accuracy']} != recorded {recorded}")
        if row["id"] == "headline":
            strict_ok = {q.id for q in questions if _correct(q, preds, verdicts, "strict")}
            tol_ok = {q.id for q in questions if _correct(q, preds, verdicts, "tolerant")}
            res["changed_ids"] = sorted(tol_ok - strict_ok)
            res["lost_ids"] = sorted(strict_ok - tol_ok)
        res["predictions"], res["judgments"] = stem + ".jsonl", stem + ".judgments.jsonl"
        out[row["id"]] = res
    return out, problems


def _correct(q, preds, verdicts, mode: str) -> bool:
    p = preds.get(q.id)
    if p is None:
        return False
    card = score_run([q], {q.id: p}, {q.id: verdicts[q.id]} if q.id in verdicts else {}, gold_padding=mode)
    return card.overall.correct == 1


def write(results: dict) -> None:
    doc = json.loads(ABLATION.read_text(encoding="utf-8"))
    for row in doc["rows"]:
        r = results[row["id"]]
        row["rescore_inputs"] = {"predictions": r["predictions"], "judgments": r["judgments"]}
        row["tolerant"] = r["tolerant"]
    h = results["headline"]
    doc["gold_padding_tolerant"] = {
        "note": NOTE,
        "headline": {"strict": h["strict"], "tolerant": h["tolerant"]},
        "headline_ids_correct_only_under_tolerant": h["changed_ids"],
        "headline_ids_correct_only_under_strict": h["lost_ids"],
    }
    ABLATION.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")  # the file's existing layout


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m filings_analyst.eval.padding_rescore", description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path("data/financebench"))
    ap.add_argument("--write", action="store_true", help=f"store the tolerant column in {ABLATION}")
    args = ap.parse_args(argv)
    results, problems = rescore(args.root)
    for rid, r in results.items():
        cells = []
        for name in ("dev", "test", "all"):
            if name in r["strict"]:
                cells.append(f"{name} {r['strict'][name]['accuracy']:.3f} -> {r['tolerant'][name]['accuracy']:.3f}")
        print(f"{rid:26} " + "  ".join(cells))
    changed = results["headline"]["changed_ids"]
    print("headline ids correct only under tolerant:", ", ".join(i.removeprefix("financebench_id_") for i in changed))
    if problems:
        raise SystemExit("strict re-score does not reproduce the recorded rows:\n" + "\n".join(problems))
    if args.write:
        write(results)
        print(f"wrote {ABLATION}")


if __name__ == "__main__":
    main()
