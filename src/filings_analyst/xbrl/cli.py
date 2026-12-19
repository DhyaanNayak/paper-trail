"""fa-xbrl: apply the schema, fetch and load EDGAR company facts, measure coverage of the numeric-gold questions."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from filings_analyst import edgar
from filings_analyst.eval import split
from filings_analyst.eval.cli import DEFAULT_ROOT
from filings_analyst.eval.financebench import load_documents, load_questions
from filings_analyst.eval.metrics import is_numeric_gold
from filings_analyst.rag import edgar_names
from filings_analyst.rag.query import company_key
from filings_analyst.xbrl import fetch, load
from filings_analyst.xbrl.concepts import mentioned, question_years
from filings_analyst.xbrl.facts import Found, connect, get_fact

SCHEMA = Path(__file__).with_name("schema.sql")


def _cmd_init(args: argparse.Namespace) -> None:
    with connect() as conn:
        conn.execute(SCHEMA.read_text(encoding="utf-8"))
    print("schema applied")


def _cmd_fetch(args: argparse.Namespace) -> None:
    questions = load_questions(args.root)
    company_by_doc = {d.doc_name: d.company for d in load_documents(args.root)}
    names = fetch.corpus_names(sorted({q.doc_name for q in questions}), company_by_doc)
    matched, unmatched = fetch.resolve_ciks(names, edgar_names.load_entries())
    manifest = fetch.fetch_all(edgar.EdgarClient(edgar.user_agent()), matched, unmatched, args.out, args.refresh)
    print(f"companies in corpus: {len(names)}; matched to a CIK: {len(matched)}; unmatched: {unmatched}")
    print(f"companyfacts cached: {len(manifest['files'])}; no XBRL (404): {manifest['no_xbrl']}")


def _cmd_load(args: argparse.Namespace) -> None:
    with connect() as conn:
        loaded, skipped, rows = load.load_all(conn, args.out)
        total = conn.execute("SELECT count(*) FROM xbrl_fact").fetchone()[0]
    print(f"files loaded {loaded}, unchanged {skipped}; rows upserted {rows}; xbrl_fact total {total}")


def _cmd_coverage(args: argparse.Namespace) -> None:
    """Per numeric-gold question: are all the concepts the question seems to need available for its fiscal year(s)?
    Counts only; per-question lines (id, concept names) are printed for the dev split alone."""
    sp = split.load_split(split.DEFAULT_PATH)
    dev = set(sp["dev"])
    year_by_doc = {d.doc_name: d.doc_period for d in load_documents(args.root)}
    manifest = fetch.read_manifest(args.out)
    cik_by_key = {k: c["cik"] for k, c in manifest["companies"].items() if str(c["cik"]) in manifest["files"]}
    counts: dict[str, Counter] = {"all": Counter(), "dev": Counter(), "test": Counter()}
    missing: Counter = Counter()
    with connect() as conn:
        for q in load_questions(args.root):
            if not is_numeric_gold(q.answer):
                continue
            cik = cik_by_key.get(company_key(q.doc_name))
            needs = mentioned(q.question)
            gaps: list[str] = []
            if cik is None:
                status = "no_xbrl_company"
            elif not needs:
                status = "no_concept_recognised"
            else:
                for concept in needs:
                    for year in question_years(q.question, year_by_doc[q.doc_name]):
                        if not isinstance(get_fact(cik, concept, f"FY{year}", conn=conn), Found):
                            gaps.append(f"{concept}@FY{year}")
                status = "missing_input" if gaps else "all_inputs"
            part = "dev" if q.id in dev else "test"
            for c in (counts["all"], counts[part]):
                c[status] += 1
            if part == "dev":
                missing.update(g.split("@")[0] for g in gaps)
                print(f"dev {q.id}: {status} needs={needs} gaps={gaps}")
    for name, c in counts.items():
        statuses = ("all_inputs", "missing_input", "no_concept_recognised", "no_xbrl_company")
        print(f"{name}: numeric-gold {sum(c.values())}; " + ", ".join(f"{k} {c[k]}" for k in statuses))
    print(f"dev missing concepts: {dict(missing)}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="fa-xbrl", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="apply schema.sql (idempotent)").set_defaults(run=_cmd_init)
    for name, fn, help_ in (("fetch", _cmd_fetch, "download companyfacts for the corpus companies"),
                            ("load", _cmd_load, "upsert cached companyfacts into Postgres"),
                            ("coverage", _cmd_coverage, "numeric-gold questions whose inputs are all available as facts")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--out", type=Path, default=fetch.DEFAULT_DIR)
        p.set_defaults(run=fn)
        if name != "load":
            p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="FinanceBench checkout")
        if name == "fetch":
            p.add_argument("--refresh", action="store_true", help="re-download cached files")
    args = ap.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
