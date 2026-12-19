"""Stage 2 corpus commands: select and fetch 10-Ks, parse the HTML, fetch companyfacts, build chunks and the index.

Run as ``python -m filings_analyst.stage2 <cmd>`` from the repository root.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from filings_analyst import edgar
from filings_analyst.stage2 import corpus, filings


def _cmd_select(args: argparse.Namespace) -> None:
    rows = filings.select_all(edgar.EdgarClient(edgar.user_agent()))
    filings.write_selection(args.out, rows)
    print(f"selected {len(rows)} filings from {len({r['key'] for r in rows})} companies -> {filings.selection_path(args.out)}")


def _cmd_fetch(args: argparse.Namespace) -> None:
    rows = filings.read_selection(args.out)
    got, skipped = edgar.fetch(edgar.EdgarClient(edgar.user_agent()), [filings.as_filing(r) for r in rows], args.edgar_dir)
    print(f"downloaded {got}, skipped {skipped} (manifest {edgar.manifest_path(args.edgar_dir)})")


def _cmd_parse(args: argparse.Namespace) -> None:
    docs, failed = corpus.parse_all(args.out, args.edgar_dir)
    print(f"parsed {len(docs)} filings -> {corpus.elements_dir(args.out)}; failed {len(failed)}")
    for acc, err in failed:
        print(f"  FAILED {acc}: {err}")
    thin = [d["doc_name"] for d in docs if d["tables"] < 20 or len(d["items"]) < 10]
    print(f"elements {sum(d['elements'] for d in docs)}, units {sum(d['units'] for d in docs)}, tables {sum(d['tables'] for d in docs)}")
    print(f"filings with < 20 tables or < 10 Item headings (check by hand): {thin}")


def _cmd_chunks(args: argparse.Namespace) -> None:
    chunks = corpus.build_chunks(args.out)
    tables = sum(c.kind == "table" for c in chunks)
    print(f"{len(chunks)} chunks ({tables} tables) over {len({c.doc_name for c in chunks})} filings; "
          f"mean {sum(len(c.text) for c in chunks) / max(1, len(chunks)):.0f} chars")


def _cmd_index(args: argparse.Namespace) -> None:
    import time

    from filings_analyst.rag import embed
    from filings_analyst.stage2.gpu_embed import CheckedGpuEmbedder

    start = time.monotonic()
    chunks = corpus.build_chunks(args.out)
    embedder = CheckedGpuEmbedder(args.embed_model)
    index = embed.build_index(chunks, embedder, args.cache)
    path = embed.index_path(chunks, args.embed_model, args.cache)
    size = path.stat().st_size + path.with_suffix(".chunks.jsonl").stat().st_size
    print(f"index: {len(index.chunks)} chunks x {index.matrix.shape[1]} dims -> {path} ({size / 1e6:.0f} MB with chunks file); "
          f"providers {embedder.providers or 'not loaded (cache hit)'}; OOM waits {embedder.oom_waits}; "
          f"elapsed {time.monotonic() - start:.0f}s")


def _cmd_xbrl_fetch(args: argparse.Namespace) -> None:
    from filings_analyst.stage2 import xbrl_coverage

    manifest = xbrl_coverage.fetch_companyfacts(edgar.EdgarClient(edgar.user_agent()), args.xbrl_dir)
    print(f"companyfacts cached: {len(manifest['files'])} files in {args.xbrl_dir}; no XBRL (404): {manifest['no_xbrl']}")


def _cmd_xbrl_coverage(args: argparse.Namespace) -> None:
    from filings_analyst.stage2 import xbrl_coverage
    from filings_analyst.xbrl.facts import connect

    with connect() as conn:
        report = xbrl_coverage.coverage(conn, corpus.read_docs(args.out))
    print(xbrl_coverage.format_report(report))


def _cmd_golden_review(args: argparse.Namespace) -> None:
    from collections import Counter

    from filings_analyst.eval import golden

    g = golden.load_golden(args.golden)
    out = args.golden.parent
    golden.write_review_csv(g, out / "review.csv")
    golden.write_review_html(g, out / "review.html")
    print(f"{len(g)} questions {dict(Counter(q.category for q in g))}; verification {dict(Counter(q.verification['method'] for q in g))}")
    print(f"review sheets: {out / 'review.csv'} and {out / 'review.html'}")


def _cmd_daily_ingest(args: argparse.Namespace) -> None:
    import datetime

    from filings_analyst.stage2 import daily

    day = datetime.date.fromisoformat
    report = daily.ingest(edgar.EdgarClient(edgar.user_agent()), args.out, args.edgar_dir, until=day(args.until) if args.until else None,
                          since=day(args.since) if args.since else None, max_days=args.max_days, dry_run=args.dry_run)
    print(daily.format_report(report))
    if args.index and report.get("ingested") and not args.dry_run:
        _cmd_index(args)  # re-embeds only new chunks (content-hash cache)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m filings_analyst.stage2", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, help_ in (
        ("select", _cmd_select, "list the five latest 10-Ks per company into data/stage2/filings.jsonl"),
        ("fetch", _cmd_fetch, "download the selected filings into data/edgar (content-hashed manifest)"),
        ("parse", _cmd_parse, "parse the fetched HTML into elements with citation units (data/stage2/elements)"),
        ("chunks", _cmd_chunks, "build the frozen template/min-chars-300 chunks and print counts ($0, no GPU)"),
        ("xbrl-fetch", _cmd_xbrl_fetch, "download companyfacts for the stage 2 companies into data/xbrl (then `fa-xbrl load`)"),
        ("xbrl-coverage", _cmd_xbrl_coverage, "which mapped concepts resolve per company and fiscal year (needs Postgres)"),
        ("golden-review", _cmd_golden_review, "validate the golden set and write review.csv / review.html next to it"),
        ("index", _cmd_index, "embed the chunks into data/stage2/cache/index (GPU with FA_EMBED_DEVICE=cuda)"),
        ("daily-ingest", _cmd_daily_ingest, "read EDGAR's daily index; ingest new 10-K / 10-K/A filings of the stage 2 companies"),
    ):
        p = sub.add_parser(name, help=help_)
        p.set_defaults(run=fn)
        p.add_argument("--out", type=Path, default=filings.DEFAULT_DIR, help="stage 2 data directory")
        p.add_argument("--edgar-dir", type=Path, default=edgar.DEFAULT_DIR)
        p.add_argument("--xbrl-dir", type=Path, default=Path("data/xbrl"))
        if name == "golden-review":
            p.add_argument("--golden", type=Path, default=Path("data/golden/stage2-golden.jsonl"))
        if name == "daily-ingest":
            p.add_argument("--since", help="first day to read (ISO date; default: the day after the last run)")
            p.add_argument("--until", help="last day to read (ISO date; default: today)")
            p.add_argument("--max-days", type=int, default=31, help="refuse a longer gap unless raised (backfills are explicit)")
            p.add_argument("--dry-run", action="store_true", help="read the index and list matches; fetch and write nothing")
            p.add_argument("--index", action="store_true", help="rebuild the index afterwards (only new chunks are embedded)")
        if name in ("index", "daily-ingest"):
            from filings_analyst.rag import embed

            p.add_argument("--cache", type=Path, default=filings.DEFAULT_DIR / "cache", help="index cache directory")
            p.add_argument("--embed-model", default=embed.MODEL_NAME, help="fastembed model (frozen config: the default)")
    args = ap.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
