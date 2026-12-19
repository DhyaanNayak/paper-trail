"""``fa-rag context``: argument checks, job building and the unparsed-docs estimate; ``context.run_context`` does the rest."""

from __future__ import annotations

import argparse

from filings_analyst import batches, pricing
from filings_analyst.eval.financebench import load_questions, pdf_path
from filings_analyst.rag import context, corpus_build, parse


def cmd_context(args: argparse.Namespace) -> None:
    """Write an LLM context line per ``tables`` chunk via the Batches API; cached lines (same input) are skipped."""
    model = args.context_model
    pricing.require_priced(model)
    if args.salvage_batch and (args.resume or args.dry_run):
        raise SystemExit("--salvage-batch cannot be combined with --resume or --dry-run")
    if args.resume and args.dry_run:
        raise SystemExit("--dry-run cannot be combined with --resume")
    if not args.dry_run and not args.salvage_batch and (args.max_usd is None or args.max_requests is None):
        raise SystemExit("live runs require --max-usd and --max-requests")
    names = corpus_build.doc_names(load_questions(args.root))
    metas = corpus_build.load_metas(args.root, names)
    jobs: list[context.Job] = []
    missing: list[str] = []
    for name in names:
        if not parse.elements_path(args.cache, name).exists():
            missing.append(name)
            continue
        jobs.extend(context.build_jobs(name, parse.load_cached_elements(name, args.cache), metas[name], args.size, args.overlap))
    if missing and not args.dry_run:
        raise SystemExit(f"no Docling elements for {len(missing)} docs (e.g. {missing[0]}): run `fa-rag parse` first")
    scale = None
    if missing:
        from pypdf import PdfReader

        done_pages = len({(j.chunk.doc_name, j.chunk.page) for j in jobs})
        missing_pages = sum(len(PdfReader(pdf_path(args.root, n)).pages) for n in missing)
        scale = 1 + missing_pages / max(done_pages, 1)
        print(f"{len(missing)} docs not parsed yet ({missing_pages} pages; {done_pages} pages parsed)")
        print("missing: " + ", ".join(missing[:5]) + (f", ... ({len(missing) - 5} more)" if len(missing) > 5 else ""))
    if args.salvage_batch:
        client = batches.make_client()
        for batch_id in args.salvage_batch:
            context.salvage_batch(client, batch_id, jobs, model, args.cache)
        return
    context.run_context(
        jobs, model, args.cache, resume=args.resume, dry_run=args.dry_run,
        max_usd=args.max_usd, max_requests=args.max_requests, scale=scale,
    )
