"""fa-rag: build the naive RAG index and run the baseline into a predictions JSONL."""

from __future__ import annotations

import argparse
import dataclasses
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from filings_analyst import batches, budget, pricing, tracing
from filings_analyst.eval import split as split_mod
from filings_analyst.eval.cli import DEFAULT_ROOT
from filings_analyst.eval.financebench import Question, load_documents, load_questions, pdf_path
from filings_analyst.eval.judge import DEFAULT_MODEL, EFFORTS
from filings_analyst.eval.metrics import hit_at_k, recall_at_k, reciprocal_rank
from filings_analyst.eval.predictions import Prediction, write_predictions
from filings_analyst.rag import (
    access,
    agent,
    answer,
    chunking,
    context,
    context_cmd,
    corpus,
    corpus_build,
    edgar_names,
    embed,
    numeric,
    parse,
    query,
    rerank,
    retrieve,
    review,
    tenants,
    verify,
)
from filings_analyst.rag.sparse import BM25
from filings_analyst.stage2 import rag_corpus as stage2_corpus
from filings_analyst.xbrl import facts

DEFAULT_CACHE = Path("data/rag-cache")
RETRIEVERS = ("dense", "bm25", "hybrid")
FILTERS = ("none", "company", "company-year", "company-year-type")
ALIAS_SOURCES = ("docname", "meta", "edgar")  # cumulative: each adds to the ones before


def _offsets(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split(","))


def _make_embedder(model_name: str) -> embed.Embedder:
    return embed.FastEmbedder(model_name)


def _questions(args: argparse.Namespace) -> list[Question]:
    """FinanceBench questions, or with ``--corpus stage2`` the golden set (``--golden``)."""
    if getattr(args, "corpus", "financebench") == "stage2":
        return stage2_corpus.questions(args.golden)
    return load_questions(args.root)


def _chunks(args: argparse.Namespace, questions: list[Question]) -> list[corpus.Chunk]:
    """The corpus chunks, plus each ``--notes`` file's private tenant notes (``rag.tenants``) when given."""
    if getattr(args, "corpus", "financebench") == "stage2":
        stage2_corpus.check_chunking(args.chunker, args.min_chars, args.size, args.overlap)
        chunks = stage2_corpus.chunks()
    else:
        chunks = corpus_build.build_chunks(
            args.root, args.cache, questions, args.size, args.overlap, args.chunker, args.context_model, args.min_chars,
        )
    for path in getattr(args, "notes", None) or ():
        chunks = [*chunks, *tenants.load_notes(path)]
    return chunks


def scope_of(args: argparse.Namespace) -> access.Scope:
    """Who is asking (``--tenant``, ``--groups``, ``--include-superseded``); the default is the public scope."""
    return access.make_scope(
        getattr(args, "tenant", access.PUBLIC_TENANT), getattr(args, "groups", "") or "",
        getattr(args, "include_superseded", None) or False,
    )


def _cmd_parse(args: argparse.Namespace) -> None:
    """Docling-parse every referenced PDF into ``<cache>/docling``; cached docs are skipped, so reruns resume."""
    names = corpus_build.doc_names(load_questions(args.root))
    jobs = [(pdf_path(args.root, n), n) for n in names]
    total_s = total_pages = 0
    for n, (name, converted, secs, pages, rss_mb) in enumerate(parse.parse_docs(jobs, args.cache, args.workers), 1):
        if converted:
            total_s += secs
            total_pages += pages
        print(f"[{n}/{len(names)}] {name}: " + (
            f"{pages} pages, {secs:.1f}s ({secs / pages:.2f} s/page), worker peak RSS {rss_mb:.0f} MB" if converted else "cached"))
    if total_pages:
        print(f"parsed {total_pages} pages in {total_s:.1f}s of worker time ({total_s / total_pages:.2f} s/page/worker)")


def _cmd_index(args: argparse.Namespace) -> None:
    start = time.monotonic()
    questions = _questions(args)
    chunks = _chunks(args, questions)
    embedder = _make_embedder(args.embed_model)
    embed.build_index(chunks, embedder, args.cache)
    path = embed.index_path(chunks, embedder.model_name, args.cache)
    print(f"chunks: {len(chunks)}; index: {path}; elapsed: {time.monotonic() - start:.1f}s")


def _build_aliases(args: argparse.Namespace, doc_names: set[str]) -> tuple[dict[str, str], dict[str, str]]:
    """(name aliases, ticker aliases) for ``--aliases``: docname < meta (FinanceBench ``company``) < edgar."""
    level = ALIAS_SOURCES.index(getattr(args, "aliases", "docname"))
    extra: dict[str, set[str]] = {}
    tickers: dict[str, str] = {}
    if level >= 1 and getattr(args, "corpus", "financebench") == "stage2":
        extra = stage2_corpus.extra_names(doc_names)
    elif level >= 1:
        for d in load_documents(args.root):
            if d.doc_name in doc_names:
                extra.setdefault(query.company_key(d.doc_name), set()).add(d.company)
    if level >= 2:
        names = {key: {*extra.get(key, ()), key} for key in {query.company_key(n) for n in doc_names}}
        titles, tickers = edgar_names.match_corpus(names, edgar_names.load_entries())
        for key, ts in titles.items():
            extra.setdefault(key, set()).update(ts)
    return query.company_aliases(doc_names, extra), tickers


def _retrieve_rows(
    args: argparse.Namespace, questions: list[Question], index: embed.Index, embedder: embed.Embedder,
    timings: list[float] | None = None,
) -> tuple[list[tuple[str, list[tuple[corpus.Chunk, float]]]], list[query.ParsedQuery]]:
    """Per-question hits under ``--retriever``/``--filter``. Only the question text feeds retrieval. ``timings``, when
    given, receives each question's retrieval seconds (query embedding, search and rerank)."""
    aliases, tickers = _build_aliases(args, {c.doc_name for c in index.chunks})
    if getattr(args, "recall_config", None):
        return _recall_rows(args, questions, index, embedder, aliases, tickers, timings)
    bm25 = BM25([c.embedded_text for c in index.chunks]) if args.retriever != "dense" else None
    rerank_model = getattr(args, "rerank", None)  # absent on hand-built namespaces that predate --rerank
    reranker = _make_reranker(rerank_model) if rerank_model else None
    pool = max(args.rerank_depth, args.k_chunks) if reranker else args.k_chunks
    scope = scope_of(args)
    rows, parsed = [], []
    for q in questions:
        t0 = time.perf_counter()
        pq = query.parse(q.question, aliases, tickers)
        mask = retrieve.allowed_mask(index.chunks, pq, args.filter, args.year_window)
        hits = retrieve.hybrid_search(
            index, bm25, embedder.embed_query(q.question), q.question, pool, mask, retriever=args.retriever,
            fusion=args.fusion, dense_weight=args.dense_weight, bm25_stopwords=args.bm25_stopwords, scope=scope,
        )
        if reranker:
            hits = reranker.rerank(q.question, hits, args.k_chunks)
        if timings is not None:
            timings.append(time.perf_counter() - t0)
        rows.append((q.id, hits))
        parsed.append(pq)
    return rows, parsed


def _recall_rows(
    args: argparse.Namespace, questions: list[Question], index: embed.Index, embedder: embed.Embedder,
    aliases: dict[str, str], tickers: dict[str, str], timings: list[float] | None,
) -> tuple[list[tuple[str, list[tuple[corpus.Chunk, float]]]], list[query.ParsedQuery]]:
    """``--recall-config NAME``: a named configuration from ``eval.recall_exp`` (pool, cross-encoder or ensemble,
    selection) replaces ``--retriever``/``--rerank``/``--rerank-depth``; ``--filter``, ``--year-window`` and the
    access scope still form the mask. Cross-encoder scores are cached per (question id, chunk id) in
    ``<cache>/recall-exp``. ``--k-chunks`` overrides the config's k."""
    from filings_analyst.eval import recall_exp

    cfg = dataclasses.replace(recall_exp.CONFIGS[args.recall_config], k=args.k_chunks)
    if cfg.initialisms:
        raise SystemExit(f"--recall-config {args.recall_config}: initialisms are harness-only (eval.recall_exp)")
    env = recall_exp.make_env(questions, index, embedder, aliases, tickers)
    scorer = recall_exp.make_scorer(cfg, env, args.cache)
    scope = scope_of(args)
    rows, parsed = [], []
    for q in questions:
        t0 = time.perf_counter()
        pq = query.parse(q.question, aliases, tickers)
        mask = access.restrict(retrieve.allowed_mask(index.chunks, pq, args.filter, args.year_window), index.chunks, scope)
        hits, _, _ = recall_exp.retrieve_units(env, cfg, scorer, q.id, q.question, mask)
        if timings is not None:
            timings.append(time.perf_counter() - t0)
        rows.append((q.id, hits))
        parsed.append(pq)
    return rows, parsed


def _make_reranker(model_name: str) -> rerank.Reranker:
    return rerank.Reranker(model_name)


def _load_cached_index(args: argparse.Namespace, questions: list[Question]) -> tuple[embed.Index, embed.Embedder]:
    chunks = _chunks(args, questions)
    embedder = _make_embedder(args.embed_model)
    index = embed.load_index(chunks, embedder.model_name, args.cache)
    if index is None:
        raise SystemExit(f"no index in {args.cache}: run `fa-rag index --root {args.root} --cache {args.cache}` first")
    return index, embedder


def _ks(text: str) -> tuple[int, ...]:
    ks = tuple(sorted({int(x) for x in text.split(",")}))
    if not ks or ks[0] < 1:
        raise argparse.ArgumentTypeError("--ks must be positive integers")
    return ks


def _cmd_retrieve(args: argparse.Namespace) -> None:
    """Retrieval-only run: no client, no spend. Gold doc fields are used only for the diagnostics."""
    all_questions = _questions(args)
    index, embedder = _load_cached_index(args, all_questions)  # index is always built over all questions
    questions = all_questions
    if getattr(args, "corpus", "financebench") == "stage2":
        if args.split != "all":
            raise SystemExit("--split dev/test is the FinanceBench split; the stage 2 golden set has none")
        questions = [q for q in questions if q.gold_pages]  # unanswerable questions have no evidence to recall
        print(f"stage 2 golden set: {len(questions)} answerable of {len(all_questions)} questions")
    if args.split != "all":
        keep = set(split_mod.load_split(split_mod.DEFAULT_PATH)[args.split])
        questions = [q for q in all_questions if q.id in keep]
    if args.rerank:  # the reranked list is a subset of the depth-N pool: R@k for k > depth is undefined
        dropped = [k for k in args.ks if k > args.rerank_depth]
        args.ks = tuple(k for k in args.ks if k <= args.rerank_depth)
        if dropped:
            print(f"--rerank-depth {args.rerank_depth}: skipping k={dropped} (beyond the reranked pool)")
        if not args.ks:
            raise SystemExit("every --ks value exceeds --rerank-depth")
    kmax = max(args.ks)
    rows, parsed = _retrieve_rows(argparse.Namespace(**{**vars(args), "k_chunks": max(kmax, args.k_chunks)}), questions, index, embedder)
    preds, rrs = [], []
    rec = {k: [] for k in args.ks}
    hit = {k: [] for k in args.ks}
    with_company = company_ok = gold_allowed = false_match = 0
    doc_names = {c.doc_name for c in index.chunks}
    for q, (_, hits), pq in zip(questions, rows, parsed, strict=True):
        pages = tuple(retrieve.retrieved_pages(hits[: args.k_chunks]))
        preds.append(Prediction(q.id, None, True, pages, None, None))
        for k in args.ks:  # pages of the top k CHUNKS (not the first k distinct pages of a longer list)
            kpages = retrieve.retrieved_pages(hits[:k])
            rec[k].append(recall_at_k(q.gold_pages, kpages, k))
            hit[k].append(hit_at_k(q.gold_pages, kpages, k))
        rrs.append(reciprocal_rank(q.gold_pages, pages))
        with_company += bool(pq.companies)
        company_ok += query.company_key(q.doc_name) in pq.companies
        false_match += any(c != query.company_key(q.doc_name) for c in pq.companies)
        if pq.companies:
            gold_allowed += q.doc_name in retrieve.allowed_docs(doc_names, pq, args.filter, args.year_window)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_predictions(args.out, preds)
    n = len(questions)
    print(f"retriever: {args.retriever}; filter: {args.filter}; split: {args.split}; questions: {n}; MRR {sum(rrs) / n:.3f}")
    print("  ".join(f"R@{k} {sum(rec[k]) / n:.3f} hit@{k} {sum(hit[k]) / n:.3f}" for k in args.ks))
    print(f"parse: company parsed {with_company / n:.1%}; gold company among parsed {company_ok / n:.1%}; "
          f"false-match questions (a parsed company is not gold) {false_match}; "
          f"{args.filter} mask contains gold doc {gold_allowed}/{with_company} "
          f"({gold_allowed / max(with_company, 1):.1%}, questions with a parsed company); year window {args.year_window}; out: {args.out}")
    flags = [bool(pq.companies) for pq in parsed]
    report = {
        "retriever": args.retriever, "filter": args.filter, "split": args.split, "chunker": args.chunker, "n": n,
        "rerank": args.rerank, "rerank_depth": args.rerank_depth if args.rerank else None,
        "fusion": args.fusion, "dense_weight": args.dense_weight, "bm25_stopwords": args.bm25_stopwords,
        "aliases": getattr(args, "aliases", "docname"), "no_company_share": 1 - with_company / n,
        "false_match_questions": false_match,
        "recall": {str(k): sum(rec[k]) / n for k in args.ks},
        "recall_by_company": {
            name: {"n": flags.count(want), **{
                str(k): sum(r for r, f in zip(rec[k], flags, strict=True) if f == want) / max(flags.count(want), 1)
                for k in args.ks
            }}
            for name, want in (("parsed", True), ("not_parsed", False))
        },
        f"gold_not_in_top_{kmax}": hit[kmax].count(False),
    }
    by_company = report["recall_by_company"]
    print(f"ceiling: no company parsed {report['no_company_share']:.1%}; "
          f"gold page not in top {kmax}: {report[f'gold_not_in_top_{kmax}']}/{n}; "
          + "; ".join(f"R@{k} parsed {by_company['parsed'][str(k)]:.3f} (n={by_company['parsed']['n']}) "
                      f"not-parsed {by_company['not_parsed'][str(k)]:.3f} (n={by_company['not_parsed']['n']})"
                      for k in args.ks))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


def _write_retrieval(path: Path, rows: list[tuple[str, list[tuple[corpus.Chunk, float]]]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for qid, hits in rows:
            f.write(json.dumps({
                "financebench_id": qid, "hits": [{"chunk_id": c.id, "score": s} for c, s in hits],
            }) + "\n")


def _write_run(
    out: Path, sidecar: Path, model: str, ids: dict[str, str], retrieved: dict[str, list[list]], messages: dict, failures: list[str],
    batch_id: str,
) -> None:
    """Zero failures: write ``out`` and drop the sidecar. Otherwise write only ``.partial``/``.failures`` and keep it.
    The measured cost goes to the spend ledger either way (idempotent on batch_id)."""
    preds = []
    for cid, qid in ids.items():
        pages = tuple((d, p) for d, p in retrieved[qid])
        message = messages.get(cid)
        parsed = answer.parse_answer(message) if message is not None else None
        cost = answer.message_cost_usd(message, model) if message is not None else None
        if isinstance(parsed, tuple):
            preds.append(Prediction(qid, parsed[0], parsed[1], pages, cost, None))
            continue
        if parsed is not None:
            failures.append(f"{cid}: {parsed}")
        preds.append(Prediction(qid, None, True, pages, cost, None))
    cost = sum(p.cost_usd or 0.0 for p in preds)
    budget.record("rag-answer", str(out), cost, batch_id)
    if not failures:
        write_predictions(out, preds)
        sidecar.unlink(missing_ok=True)
        out.with_name(out.name + ".partial.jsonl").unlink(missing_ok=True)
        out.with_name(out.name + ".failures.txt").unlink(missing_ok=True)
        print(f"predictions: {len(preds)}; failed: 0; cost: ${cost:.4f}; out: {out}")
        return
    partial = out.with_name(out.name + ".partial.jsonl")
    write_predictions(partial, preds)
    out.with_name(out.name + ".failures.txt").write_text("\n".join(failures) + "\n", encoding="utf-8")
    print(f"failed: {len(failures)} of {len(preds)}; cost: ${cost:.4f}; {out} NOT written (inspect {partial})")
    for f in failures:
        print(f"  {f}")
    print(f"sidecar kept; retry collection with: fa-rag run --out {out} --resume-batch {batch_id}")
    raise SystemExit(1)


def _cmd_run(args: argparse.Namespace) -> None:
    sidecar = args.out.with_name(args.out.name + ".batch.json")
    pricing.require_priced(args.model)
    if args.resume_batch and args.dry_run:
        raise SystemExit("--dry-run cannot be combined with --resume-batch")
    if args.resume_batch:
        if not sidecar.exists():
            raise SystemExit(f"{sidecar} not found: cannot resume without the sidecar written when the batch was created")
        meta = batches.read_pending(sidecar)[0]
        client = None
        if meta["batch_id"] is None:  # crashed between the intent record and the create call
            client = batches.make_client()
            resolved = batches.resolve_pending(client, sidecar)
            if not resolved:
                raise SystemExit(f"the batch in {sidecar} was never created: rerun `fa-rag run` without --resume-batch")
            meta = resolved[0]
        if meta["batch_id"] != args.resume_batch:
            raise SystemExit(f"{sidecar} is for batch {meta['batch_id']}, not {args.resume_batch}")
        pricing.require_priced(meta["model"])
        client = client or batches.make_client()
        batches.wait(client, args.resume_batch)
        messages, failures = batches.results(client, args.resume_batch, meta["ids"])
        _write_run(args.out, sidecar, meta["model"], meta["ids"], meta["retrieved"], messages, failures, args.resume_batch)
        return
    if not args.dry_run and args.max_requests is None:
        raise SystemExit("live runs require --max-requests")
    if sidecar.exists() and not args.dry_run:
        raise SystemExit(
            f"{sidecar} exists: a batch was created but not collected. Pass --resume-batch ID to collect it, "
            "or delete the file to abandon it."
        )
    questions = _questions(args)
    index, embedder = _load_cached_index(args, questions)
    rows, _ = _retrieve_rows(args, questions, index, embedder)
    requests = [
        batches.Request(custom_id=q.id, params=answer.build_params(q.question, hits, args.model, args.effort))
        for q, (_, hits) in zip(questions, rows, strict=True)
    ]
    tokens_in, usd = answer.estimate_cost(args.model, [r["params"] for r in requests])
    print(f"requests: {len(requests)}; ~{tokens_in} input tokens (chars/4); estimated cost ~${usd:.4f} (estimate)")
    if args.dry_run:
        return
    if len(requests) > args.max_requests:
        raise SystemExit(f"{len(requests)} requests exceeds --max-requests {args.max_requests}")
    if usd > args.max_usd:
        raise SystemExit(f"estimated ${usd:.4f} exceeds --max-usd {args.max_usd}")
    budget.check(usd)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _write_retrieval(args.out.with_name(args.out.name + ".retrieval.jsonl"), rows)
    ids = {r["custom_id"]: q.id for r, q in zip(requests, questions, strict=True)}
    retrieved = {qid: [list(k) for k in retrieve.retrieved_pages(hits)] for qid, hits in rows}
    client = batches.make_client()
    batch_id = batches.submit_tracked(client, requests, sidecar, {
        "model": args.model, "effort": args.effort, "retriever": args.retriever, "filter": args.filter,
        "year_window": list(args.year_window), "ids": ids, "retrieved": retrieved,
    })
    batches.wait(client, batch_id)
    messages, failures = batches.results(client, batch_id, ids)
    _write_run(args.out, sidecar, args.model, ids, retrieved, messages, failures, batch_id)


def _write_trace(path: Path, traces: list[dict]) -> None:
    tracing.LocalJsonlExporter(path).export(traces)  # local files only; see ``tracing`` for why not Langfuse


def _cmd_run_numeric(args: argparse.Namespace) -> None:
    """Tool-using answerer (``get_fact`` + ``calc``): one direct Messages conversation per question. Needs FA_NO_BATCH=1
    (a multi-round conversation cannot be a batch, and the cost arithmetic must use full price)."""
    import anthropic

    pricing.require_priced(args.model)
    if not batches.no_batch():
        raise SystemExit("run-numeric makes direct Messages calls at full price: set FA_NO_BATCH=1")
    if not args.dry_run and args.max_requests is None:
        raise SystemExit("live runs require --max-requests")
    all_questions = questions = _questions(args)
    if args.ids:
        wanted = args.ids.split(",")
        unknown = sorted(set(wanted) - {q.id for q in questions})
        if unknown:
            raise SystemExit(f"unknown --ids: {unknown}")
        questions = [q for q in questions if q.id in set(wanted)]
    index, embedder = _load_cached_index(args, all_questions)
    rows, parsed = _retrieve_rows(args, questions, index, embedder)
    hints = [numeric.build_hint(q.question, pq.companies) for q, pq in zip(questions, parsed, strict=True)]
    params = [
        numeric.build_params(q.question, hits, h, args.model, args.effort, get_fact=not args.no_get_fact)
        for q, (_, hits), h in zip(questions, rows, hints, strict=True)
    ]
    tokens_in, usd = numeric.estimate_cost(args.model, params)
    print(f"requests: {len(params)} questions x ~{numeric.ASSUMED_MESSAGES} messages; ~{tokens_in} input tokens (chars/4); "
          f"estimated cost ~${usd:.4f} (estimate)")
    if args.dry_run:
        return
    if len(params) > args.max_requests:
        raise SystemExit(f"{len(params)} questions exceeds --max-requests {args.max_requests}")
    if usd > args.max_usd:
        raise SystemExit(f"estimated ${usd:.4f} exceeds --max-usd {args.max_usd}")
    budget.check(usd)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _write_retrieval(args.out.with_name(args.out.name + ".retrieval.jsonl"), rows)
    client = batches.make_client()
    guard = numeric.SpendGuard(args.max_usd)
    run_id = f"{batches.SYNC_PREFIX}{uuid.uuid4().hex}"

    def one(item: tuple) -> tuple[numeric.Outcome | None, str | None]:
        q, p, hint = item
        try:
            with facts.connect() as conn:
                return numeric.answer_question(
                    client, q.id, p, lambda c, k, per, a: facts.get_fact(c, k, per, a, conn=conn), guard, hint,
                ), None
        except (numeric.BudgetExceeded, anthropic.APIError, facts.psycopg.OperationalError) as e:
            return None, f"{type(e).__name__}: {e}"

    results = []
    try:
        with ThreadPoolExecutor(max_workers=batches.SYNC_WORKERS) as pool:
            results = list(pool.map(one, zip(questions, params, hints, strict=True)))
    finally:
        budget.record("numeric-answer", str(args.out), guard.total_usd, run_id)
    preds, traces, failures = [], [], []
    for q, (_, hits), (outcome, err) in zip(questions, rows, results, strict=True):
        pages = tuple(retrieve.retrieved_pages(hits))
        if outcome is None:
            failures.append(f"{q.id}: {err}")
            preds.append(Prediction(q.id, None, True, pages, None, None))
            traces.append({
                "financebench_id": q.id, "outcome": "error", "error": err, "rounds": 0, "retries": 0, "calls": [], "final": None,
            })
            continue
        if outcome.error:
            failures.append(f"{q.id}: {outcome.error}")
        preds.append(Prediction(q.id, outcome.answer, outcome.abstained, pages, outcome.cost_usd, outcome.latency_s, outcome.result))
        traces.append(outcome.trace)
    _write_trace(args.out.with_name(args.out.name + ".trace.jsonl"), traces)
    print(f"spend this run: ${guard.total_usd:.4f} (logged to the ledger)")
    if failures:
        partial = args.out.with_name(args.out.name + ".partial.jsonl")
        write_predictions(partial, preds)
        print(f"failed: {len(failures)} of {len(preds)}; {args.out} NOT written (inspect {partial})")
        for f in failures:
            print(f"  {f}")
        raise SystemExit(1)
    write_predictions(args.out, preds)
    print(f"predictions: {len(preds)}; failed: 0; out: {args.out}; trace: {args.out}.trace.jsonl")


def make_searcher(args: argparse.Namespace, index: embed.Index, embedder: embed.Embedder) -> agent.SearchFn:
    """The agent's ``search`` tool over the frozen retrieval of ``args`` (same filter, retriever and reranker as
    ``_retrieve_rows``). The query is the model's text; a ``company`` (name or ticker, parsed with the same aliases) or
    ``year`` given overrides what the query text parses to. Serialised by a lock (one GPU model per process)."""
    aliases, tickers = _build_aliases(args, {c.doc_name for c in index.chunks})
    bm25 = BM25([c.embedded_text for c in index.chunks]) if args.retriever != "dense" else None
    reranker = _make_reranker(args.rerank) if args.rerank else None
    pool = max(args.rerank_depth, args.k_chunks) if reranker else args.k_chunks
    asker = scope_of(args)
    lock = threading.Lock()

    def search(text: str, company: str | None = None, year: int | None = None) -> tuple[list[tuple[corpus.Chunk, float]], str]:
        pq = query.parse(text, aliases, tickers)
        notes = []
        if company:
            cq = query.parse(company, aliases, tickers)
            if cq.companies:
                pq = dataclasses.replace(pq, companies=cq.companies)
            else:
                notes.append(f"company {company!r} not recognised, ignored")
        if year is not None:
            pq = dataclasses.replace(pq, years=(year,))
        mask = retrieve.allowed_mask(index.chunks, pq, args.filter, args.year_window)
        with lock:
            hits = retrieve.hybrid_search(
                index, bm25, embedder.embed_query(text), text, pool, mask, retriever=args.retriever,
                fusion=args.fusion, dense_weight=args.dense_weight, bm25_stopwords=args.bm25_stopwords, scope=asker,
            )
            if reranker:
                hits = reranker.rerank(text, hits, args.k_chunks)
        scope = ", ".join(filter(None, [
            f"company {'/'.join(pq.companies)}" if pq.companies else "all companies",
            f"years {'/'.join(str(y) for y in pq.years)}" if pq.years and pq.companies else "",
            f"forms {'/'.join(pq.doc_types)}" if pq.doc_types and pq.companies else "",
        ]))
        return hits, "; ".join([f"filter: {scope}", *notes])

    return search


def _cmd_run_agent(args: argparse.Namespace) -> None:
    """Agent loop (``search`` + ``get_fact`` + ``calc``, <= agent.MAX_STEPS calls): one direct Messages conversation per
    question, starting from the frozen retrieval for the question. Needs FA_NO_BATCH=1. Writes predictions, the trace
    (numeric-path shape), ``.retrieval.jsonl`` with every excerpt shown (for the calc audit) and ``.stats.json``."""
    import anthropic

    pricing.require_priced(args.model)
    if not batches.no_batch():
        raise SystemExit("run-agent makes direct Messages calls at full price: set FA_NO_BATCH=1")
    if not args.dry_run and args.max_requests is None:
        raise SystemExit("live runs require --max-requests")
    all_questions = questions = _questions(args)
    if args.ids:
        wanted = args.ids.split(",")
        unknown = sorted(set(wanted) - {q.id for q in questions})
        if unknown:
            raise SystemExit(f"unknown --ids: {unknown}")
        questions = [q for q in questions if q.id in set(wanted)]
    index, embedder = _load_cached_index(args, all_questions)
    retrieve_s: list[float] = []
    rows, parsed = _retrieve_rows(args, questions, index, embedder, retrieve_s)
    hints = [numeric.build_hint(q.question, pq.companies) for q, pq in zip(questions, parsed, strict=True)]
    params = [
        agent.build_params(q.question, hits, h, args.model, args.effort, args.k_chunks, args.concise, args.definitions, args.max_steps)
        for q, (_, hits), h in zip(questions, rows, hints, strict=True)
    ]
    tokens_in, usd = agent.estimate_cost(args.model, params)
    if args.verify:  # one verification call per question, ~2K input tokens (cited passages)
        usd += pricing.estimate_usd(verify.MODEL, 2000 * len(params), verify.ESTIMATED_OUTPUT_TOKENS * len(params))
    print(f"requests: {len(params)} questions x ~{agent.ASSUMED_STEPS} steps (cap {args.max_steps}); ~{tokens_in} input tokens "
          f"(chars/4); estimated cost ~${usd:.4f} (estimate)")
    if args.dry_run:
        return
    if len(params) > args.max_requests:
        raise SystemExit(f"{len(params)} questions exceeds --max-requests {args.max_requests}")
    if usd > args.max_usd:
        raise SystemExit(f"estimated ${usd:.4f} exceeds --max-usd {args.max_usd}")
    budget.check(usd)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    search = make_searcher(args, index, embedder)
    client = batches.make_client()
    guard = numeric.SpendGuard(args.max_usd)
    run_id = f"{batches.SYNC_PREFIX}{uuid.uuid4().hex}"

    token_cap = args.max_question_tokens or agent.question_token_cap(args.model)

    def one(item: tuple) -> tuple[agent.AgentOutcome | None, str | None]:
        q, p, hint, (_, hits) = item
        try:
            with facts.connect() as conn:
                outcome = agent.answer_question(
                    client, q.id, p, hits, search, lambda c, k, per, a: facts.get_fact(c, k, per, a, conn=conn), guard, hint,
                    max_steps=args.max_steps, max_tokens=token_cap, question=q.question,
                )
        except (numeric.BudgetExceeded, anthropic.APIError, facts.psycopg.OperationalError) as e:
            return None, f"{type(e).__name__}: {e}"
        if args.verify and not outcome.abstained:
            pages: dict = {}
            for c, _ in outcome.chunks:
                pages.setdefault((c.doc_name, c.page), []).append(c.text)
            try:
                guard.check()
                v, usd, err = verify.verify_one(client, q.id, q.question, outcome.trace, pages)
            except (numeric.BudgetExceeded, anthropic.APIError) as e:
                v, usd, err = None, 0.0, f"{type(e).__name__}: {e}"
            guard.add(usd)
            outcome.trace["review"] = verify.add_to_review(outcome.trace["review"], v, usd, err, review.FLAG_SIGNALS)
        return outcome, None

    results = []
    try:
        results = agent.run_warm_first(one, list(zip(questions, params, hints, rows, strict=True)), batches.SYNC_WORKERS)
    finally:
        budget.record("agent-answer", str(args.out), guard.total_usd, run_id)
    preds, traces, failures, seen_rows = [], [], [], []
    for q, (_, hits), (outcome, err) in zip(questions, rows, results, strict=True):
        if outcome is None:
            failures.append(f"{q.id}: {err}")
            preds.append(Prediction(q.id, None, True, tuple(retrieve.retrieved_pages(hits)), None, None))
            traces.append({
                "financebench_id": q.id, "outcome": "error", "error": err, "rounds": 0, "retries": 0, "calls": [], "final": None,
            })
            seen_rows.append((q.id, hits))
            continue
        if outcome.error:
            failures.append(f"{q.id}: {outcome.error}")
        tracing.merge_stage(outcome.trace, "retrieve", retrieve_s[len(traces)])  # the initial retrieval, before the loop
        pages = tuple(retrieve.retrieved_pages(outcome.chunks))  # the initial retrieval's pages first, then searched ones
        preds.append(Prediction(q.id, outcome.answer, outcome.abstained, pages, outcome.cost_usd, outcome.latency_s, outcome.result))
        traces.append(outcome.trace)
        seen_rows.append((q.id, outcome.chunks))
    _write_retrieval(args.out.with_name(args.out.name + ".retrieval.jsonl"), seen_rows)
    _write_trace(args.out.with_name(args.out.name + ".trace.jsonl"), traces)
    stats = agent.summarize(traces)
    args.out.with_name(args.out.name + ".stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(f"spend this run: ${guard.total_usd:.4f} (logged to the ledger)")
    if stats["n"]:
        c, st, lat = stats["cost_usd"], stats["steps"], stats["latency_s"]
        print(f"per question: cost mean ${c['mean']:.5f} median ${c['median']:.5f} max ${c['max']:.5f}; steps mean {st['mean']:.2f} "
              f"max {st['max']:.0f}; latency median {lat['median']:.1f}s max {lat['max']:.1f}s; outcomes {stats['outcomes']}")
    if failures:
        partial = args.out.with_name(args.out.name + ".partial.jsonl")
        write_predictions(partial, preds)
        print(f"failed: {len(failures)} of {len(preds)}; {args.out} NOT written (inspect {partial})")
        for f in failures:
            print(f"  {f}")
        raise SystemExit(1)
    write_predictions(args.out, preds)
    print(f"predictions: {len(preds)}; failed: 0; out: {args.out}; trace: {args.out}.trace.jsonl")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="fa-rag", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
        p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
        p.add_argument("--size", type=int, default=1500, help="chunk size in characters")
        p.add_argument("--overlap", type=int, default=200, help="chunk overlap in characters")
        p.add_argument("--context-model", default=context.DEFAULT_MODEL, help="context-line model (written by `context`, read by llm)")
        p.add_argument("--corpus", choices=("financebench", "stage2"), default="financebench",
                       help="stage2: the 200 EDGAR 10-Ks + golden set (frozen chunking only; cache defaults to data/stage2/cache)")
        p.add_argument("--golden", type=Path, default=Path("data/golden/stage2-golden.jsonl"), help="golden set for --corpus stage2")

    def embed_flag(p: argparse.ArgumentParser) -> None:
        p.add_argument("--embed-model", default=embed.MODEL_NAME, help="fastembed embedding model (keys the index cache)")

    def chunker_flag(p: argparse.ArgumentParser) -> None:
        p.add_argument("--chunker", choices=chunking.CHUNKERS, default="naive", help="chunking variant (non-naive needs `fa-rag parse`)")
        p.add_argument("--min-chars", type=int, default=0,
                       help="merge chunks under this many characters into a same-page, same-section neighbour (0 = off)")

    def retrieval_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--retriever", choices=RETRIEVERS, default="dense")
        p.add_argument("--fusion", choices=("rrf", "wrrf", "score"), default="rrf", help="hybrid fusion")
        p.add_argument("--dense-weight", type=float, default=0.5, help="dense weight for wrrf/score (sparse gets 1-w)")
        p.add_argument("--bm25-stopwords", action="store_true", help="strip generic stopwords/filler from the BM25 query")
        p.add_argument(
            "--year-window", type=_offsets, default=retrieve.YEAR_WINDOW, help="comma-separated filing-year offsets for company-year",
        )
        p.add_argument("--filter", choices=FILTERS, default="none", help="restrict candidates to the question's parsed company/year")
        p.add_argument("--aliases", choices=ALIAS_SOURCES, default="docname",
                       help="company-name sources, cumulative (docname = doc_name only)")
        p.add_argument("--rerank", metavar="MODEL", help="fastembed cross-encoder to rerank candidates (default: off)")
        p.add_argument("--rerank-depth", type=int, default=50, help="candidates retrieved for reranking (raised to --k-chunks if smaller)")
        p.add_argument("--recall-config", metavar="NAME", help="named recall configuration from eval.recall_exp (replaces "
                       "--retriever/--rerank/--rerank-depth; default: off)")
        p.add_argument("--tenant", default=access.PUBLIC_TENANT, help="who is asking: public filings + this tenant's chunks")
        p.add_argument("--groups", default="", help="comma-separated permission groups of the asker inside --tenant")
        p.add_argument("--include-superseded", action="store_true", help="also retrieve filings superseded by a 10-K/A (default: excluded)")
        notes_flag(p)

    def notes_flag(p: argparse.ArgumentParser) -> None:
        p.add_argument("--notes", type=Path, action="append", help="add a private tenant's notes (JSONL, rag.tenants) to the index")

    p = sub.add_parser("index", help="extract, chunk and embed every referenced PDF")
    common(p)
    chunker_flag(p)
    embed_flag(p)
    notes_flag(p)
    p.set_defaults(func=_cmd_index)
    p = sub.add_parser("parse", help="Docling-parse every referenced PDF (resumable, per doc)")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--workers", type=int, default=1, help="parallel Docling processes (about 1 core and a few GB each)")
    p.set_defaults(func=_cmd_parse)
    p = sub.add_parser("context", help="LLM context line per chunk for `--chunker llm` via the Batches API")
    common(p)
    p.add_argument("--model", dest="context_model", default=argparse.SUPPRESS, help="same as --context-model")
    p.add_argument("--max-usd", type=float, help="required for live runs; must cover the x1.5 estimate")
    p.add_argument("--max-requests", type=int, help="required for live runs")
    p.add_argument("--dry-run", action="store_true", help="print the estimate; no client, no spend")
    p.add_argument("--resume", action="store_true", help="collect batches created earlier (uses the sidecar next to the cache)")
    p.add_argument("--salvage-batch", action="append", metavar="ID", help="re-fetch a paid batch (free) and cache salvageable rows")
    p.set_defaults(func=context_cmd.cmd_context)
    p = sub.add_parser("run", help="retrieve + answer all questions via the Batches API")
    common(p)
    chunker_flag(p)
    embed_flag(p)
    p.add_argument("--out", type=Path, required=True, help="predictions JSONL to write")
    p.add_argument("--k-chunks", type=int, default=10)
    retrieval_flags(p)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", choices=EFFORTS, default="low")
    p.add_argument("--max-requests", type=int, help="required for live runs")
    p.add_argument("--max-usd", type=float, default=0.25, help="refuse if the estimate exceeds this")
    p.add_argument("--dry-run", action="store_true", help="print the estimate; no client, no spend")
    p.add_argument("--resume-batch", metavar="ID", help="collect a batch created earlier (uses <out>.batch.json)")
    p.set_defaults(func=_cmd_run)
    p = sub.add_parser("run-numeric", help="retrieve + tool-using answerer (get_fact, calc), direct calls; needs FA_NO_BATCH=1")
    common(p)
    chunker_flag(p)
    embed_flag(p)
    p.add_argument("--out", type=Path, required=True, help="predictions JSONL to write; the trace goes to <out>.trace.jsonl")
    p.add_argument("--k-chunks", type=int, default=10)
    retrieval_flags(p)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", choices=EFFORTS, default="low")
    p.add_argument("--ids", help="comma-separated financebench ids to run (default: all questions)")
    p.add_argument("--no-get-fact", action="store_true", help="calc-only variant: no get_fact tool; operands come from the excerpts")
    p.add_argument("--max-requests", type=int, help="questions; required for live runs")
    p.add_argument("--max-usd", type=float, default=0.50,
                   help="refuse if the estimate exceeds this; stops the run when measured cost passes it")
    p.add_argument("--dry-run", action="store_true", help="print the estimate; no client, no spend")
    p.set_defaults(func=_cmd_run_numeric)
    p = sub.add_parser("run-agent", help="agent loop (search, get_fact, calc; <= 6 steps), direct calls; needs FA_NO_BATCH=1")
    common(p)
    chunker_flag(p)
    embed_flag(p)
    p.add_argument("--out", type=Path, required=True, help="predictions JSONL; also <out>.trace.jsonl, .retrieval.jsonl, .stats.json")
    p.add_argument("--k-chunks", type=int, default=10, help="excerpts per search (the initial one and each search call)")
    retrieval_flags(p)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", choices=EFFORTS, default="low")
    p.add_argument("--ids", help="comma-separated financebench ids to run (default: all questions)")
    p.add_argument("--concise", action="store_true", help=f"prompt {agent.PROMPT_VERSION_CONCISE}: direct answer, no unasked "
                   "figures or hedged alternatives (week 8 experiment; default off)")
    p.add_argument("--definitions", action="store_true", help=f"prompt {agent.PROMPT_VERSION_DEFINITIONS}: standard metric and "
                   "fiscal-year conventions (week 8 experiment; default off)")
    p.add_argument("--max-steps", type=int, default=agent.MAX_STEPS, help="model calls per question (default %(default)s)")
    p.add_argument("--max-question-tokens", type=int, default=None,
                   help=f"token budget per question, summed over calls (default: {agent.MAX_QUESTION_TOKENS}, "
                   f"Sonnet {agent.MAX_QUESTION_TOKENS_BY_MODEL.get('claude-sonnet-5-5')})")
    p.add_argument("--verify", action="store_true", help=f"one {verify.MODEL} verification call per answered question "
                   "(the review block's verify_* signals; never changes the answer)")
    p.add_argument("--max-requests", type=int, help="questions; required for live runs")
    p.add_argument("--max-usd", type=float, default=0.50,
                   help="refuse if the estimate exceeds this; stops the run when measured cost passes it")
    p.add_argument("--dry-run", action="store_true", help="print the estimate; no client, no spend")
    p.set_defaults(func=_cmd_run_agent)
    p = sub.add_parser("retrieve", help="retrieval-only run + metrics (no client, no spend)")
    common(p)
    chunker_flag(p)
    embed_flag(p)
    p.add_argument("--out", type=Path, required=True, help="predictions JSONL to write (abstained, retrieved pages only)")
    p.add_argument("--k-chunks", type=int, default=10, help="chunks whose pages are written to --out")
    p.add_argument("--split", choices=("all", "dev", "test"), default="all",
                   help="question subset (docs/splits/financebench-dev-test.json)")
    p.add_argument("--ks", type=_ks, default=(10,), help="comma-separated k for R@k/hit@k; retrieves max(ks) chunks")
    p.add_argument("--report", type=Path, help="write ceiling diagnostics JSON here")
    retrieval_flags(p)
    p.set_defaults(func=_cmd_retrieve)
    args = ap.parse_args(argv)
    if getattr(args, "corpus", "financebench") == "stage2" and args.cache == DEFAULT_CACHE:
        args.cache = stage2_corpus.CACHE  # never read or write the FinanceBench cache for stage 2
    args.func(args)


if __name__ == "__main__":
    main()
