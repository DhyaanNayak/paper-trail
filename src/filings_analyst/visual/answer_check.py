"""Week 6 step 4: does fusion's extra page recall change answers? Small paired Haiku check (direct calls, budgeted).

    FA_NO_BATCH=1 python -m filings_analyst.visual.answer_check --max-usd 0.25 [--dry-run]

Questions: dev questions where a fused ranking (blend or RRF, settings from the ``subset-4bit`` run) puts a gold page
in the top 10 and the restricted text ranking does not (at most ``--n``). Two arms per question, same agent loop
(``rag.agent``, Haiku, ``search`` + ``get_fact`` + ``calc``, the frozen searcher), differing only in the initial
excerpts: (A) the frozen config's top 10 chunks restricted to the candidate pages; (B) the best chunk (cross-encoder)
of each of the fused top 10 pages. Both arms see only the question's own document at the start (doc oracle), so this
measures the effect of the page ranking, not open-corpus accuracy. Non-numeric answers are graded by the repo judge
(Haiku, Batches). Spend goes through ``budget`` into the ledger. Writes ``data/visual-cache/answer-check.json``.
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

import numpy as np

from filings_analyst import batches, budget, pricing
from filings_analyst.eval import judge, metrics, recall_exp
from filings_analyst.eval import split as split_mod
from filings_analyst.eval.cli import DEFAULT_ROOT
from filings_analyst.eval.metrics import AnswerResult
from filings_analyst.eval.predictions import Prediction, write_predictions
from filings_analyst.rag import agent, numeric, query, retrieve
from filings_analyst.rag import cli as rag_cli
from filings_analyst.visual import fusion

CACHE = Path("data/visual-cache")
RAG_CACHE = Path("data/rag-cache")
MODEL = "claude-haiku-5-5"
RUN = "subset-4bit"


def _searcher_args() -> argparse.Namespace:
    """The frozen retrieval flags, as ``fa-rag run-agent`` would parse them, for ``rag.cli.make_searcher``."""
    return argparse.Namespace(
        root=DEFAULT_ROOT, aliases="edgar", corpus="financebench", retriever="dense", rerank="BAAI/bge-reranker-base",
        rerank_depth=50, k_chunks=10, filter="company-year-type", year_window=retrieve.YEAR_WINDOW, fusion="rrf",
        dense_weight=0.5, bm25_stopwords=False,
    )


def pick_questions(n: int) -> tuple[list[str], dict]:
    res = json.loads(Path("results/w6-visual.json").read_text(encoding="utf-8"))["runs"][RUN]
    dev = set(split_mod.load_split(split_mod.DEFAULT_PATH)["dev"])
    pq = res["per_question"]
    ids = [i for i in sorted(pq) if i in dev and pq[i]["text"]["hit10"] == 0
           and (pq[i]["blend"]["hit10"] == 1 or pq[i]["rrf"]["hit10"] == 1)]
    return ids[:n], res["fusion_params"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-usd", type=float, default=0.25)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    pricing.require_priced(MODEL)
    if not batches.no_batch():
        raise SystemExit("direct Messages calls: set FA_NO_BATCH=1")
    ids, fp = pick_questions(args.n)
    print(f"{len(ids)} dev questions where fusion newly reaches a gold page in the top 10; fusion {fp}")
    texts = {json.loads(line)["id"]: json.loads(line) for line in (CACHE / "text.jsonl").open(encoding="utf-8")}
    vis = {}
    for line in (CACHE / "scores-vidore-colqwen2-v1-0-4bit.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        vis[r["id"]] = {int(p): s for p, s in r["scores"].items()}
    env = recall_exp.load_env(DEFAULT_ROOT, RAG_CACHE)
    scorer = recall_exp.RerankCache(CACHE / "rerank-frozen.jsonl", "BAAI/bge-reranker-base")
    chunks = env.index.chunks
    qs = {q.id: q for q in env.questions}
    arms: dict[str, dict[str, list]] = {"A_text": {}, "B_fused": {}}
    for qid in ids:
        q, t = qs[qid], texts[qid]
        cset = {(t["doc"], p) for p in t["candidates"]}
        rmask = np.fromiter(((c.doc_name, c.page) in cset for c in chunks), dtype=bool, count=len(chunks))
        units, _, _ = recall_exp.retrieve_units(env, recall_exp.Cfg(), scorer, qid, q.question, rmask)
        arms["A_text"][qid] = units[:10]
        rerank = {int(p): s for p, s in t["rerank_max"].items()}
        dense = {int(p): s for p, s in t["dense_max"].items()}
        text_rank = fusion.full_ranking(rerank, dense, t["candidates"])
        lo = min(rerank.values(), default=0.0) - 1.0
        text_score = {p: rerank[p] if p in rerank else lo - i * 1e-3 for i, p in enumerate(text_rank)}
        pages = fusion.blend(text_score, vis[qid], fp["blend_alpha"], t["candidates"])[:10]
        if not set(t["gold"]) & set(pages):  # selected because RRF (not the blend) reached the gold page
            pages = fusion.rrf([text_rank, fusion.ranking({p: vis[qid][p] for p in t["candidates"]})], fp["rrf_k"])[:10]
        hits = []
        for p in pages:
            rows = env.by_page.get((t["doc"], p), [])
            if not rows:
                continue
            cand = [chunks[i] for i in rows]
            s = scorer.score(qid, q.question, cand)
            j = int(np.argmax(s))
            hits.append((cand[j], float(s[j])))
        arms["B_fused"][qid] = hits
    aliases, tickers = env.aliases, env.tickers
    params = {}
    for arm, by_q in arms.items():
        for qid, hits in by_q.items():
            q = qs[qid]
            hint = numeric.build_hint(q.question, query.parse(q.question, aliases, tickers).companies)
            params[(arm, qid)] = (agent.build_params(q.question, hits, hint, MODEL), hint)
    _, usd = agent.estimate_cost(MODEL, [p for p, _ in params.values()])
    print(f"{len(params)} conversations; estimated ${usd:.4f} (cap ${args.max_usd})")
    if args.dry_run:
        return
    if usd > args.max_usd:
        raise SystemExit(f"estimate ${usd:.4f} over --max-usd {args.max_usd}")
    budget.check(usd)
    from filings_analyst.xbrl import facts

    client = batches.make_client()
    guard = numeric.SpendGuard(args.max_usd)
    search = rag_cli.make_searcher(_searcher_args(), env.index, env.embedder)
    run_id = f"{batches.SYNC_PREFIX}{uuid.uuid4().hex}"
    preds: dict[str, list[Prediction]] = {a: [] for a in arms}
    try:
        with facts.connect() as conn:
            for (arm, qid), (p, hint) in params.items():
                out = agent.answer_question(
                    client, qid, p, arms[arm][qid], search,
                    lambda c, k, per, a: facts.get_fact(c, k, per, a, conn=conn), guard, hint,
                )
                preds[arm].append(Prediction(qid, out.answer, out.abstained, tuple(retrieve.retrieved_pages(out.chunks)),
                                             out.cost_usd, out.latency_s, out.result))
                print(f"{arm} {qid} ${out.cost_usd:.4f} {out.trace['outcome']}", flush=True)
    finally:
        budget.record("w6-answer-check", str(CACHE / "answer-check.json"), guard.total_usd, run_id)
    # grade: numeric by rule, the rest by the judge (Haiku, Batches)
    jpath = CACHE / "answer-check.judgments.jsonl"
    cache = judge.load_judgments(jpath)
    questions = [qs[i] for i in ids]
    by_arm = {a: {p.id: p for p in ps} for a, ps in preds.items()}
    items = [it for a in arms for it in judge.pending(questions, by_arm[a], cache, MODEL)]
    judge_usd = 0.0
    if items:
        judgments, failures = judge.run_batch(client, items, MODEL, "low")
        judge.append_judgments(jpath, judgments)
        judge_usd = judge.estimate_cost_usd(judgments)
        budget.record("w6-answer-check-judge", str(jpath), judge_usd, None)
        if failures:
            print(f"judge failures: {failures}")
        cache = judge.load_judgments(jpath)
    out = {"model": MODEL, "questions": ids, "fusion": fp, "agent_usd": round(guard.total_usd, 4),
           "judge_usd_estimate": round(judge_usd, 4), "arms": {}}
    for a in arms:
        verdicts = {q.id: j.verdict for q, _, j in judge.judged_items(questions, by_arm[a], cache, MODEL)}
        rows = {}
        for q in questions:
            p = by_arm[a][q.id]
            r = (metrics.score_result(q.answer, p.result, p.abstained, q.question) if p.result is not None
                 else metrics.score_answer(q.answer, p.answer, p.abstained, q.question))
            if r is AnswerResult.NEEDS_JUDGE:
                r = AnswerResult.CORRECT if verdicts.get(q.id) else (
                    AnswerResult.INCORRECT if q.id in verdicts else AnswerResult.NEEDS_JUDGE)
            rows[q.id] = r.value
        out["arms"][a] = {"correct": sum(v == "correct" for v in rows.values()), "n": len(rows), "per_question": rows}
        write_predictions(CACHE / f"answer-check-{a}.jsonl", preds[a])
    (CACHE / "answer-check.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({a: (v["correct"], v["n"]) for a, v in out["arms"].items()}), f"agent ${guard.total_usd:.4f}",
          f"judge ~${judge_usd:.4f}")


if __name__ == "__main__":
    main()
