"""Week 6 visual retrieval experiment driver (main venv; retrieval only, no API calls).

    python -m filings_analyst.visual.experiment prepare [--target 40]   # candidate pages + text rankings (CPU is fine)
    PYTHONPATH=src .venv-visual/Scripts/python.exe -m filings_analyst.visual.colqwen   # visual index + scores (GPU)
    python -m filings_analyst.visual.experiment evaluate                # metrics -> results/w6-visual.json

``prepare`` runs the frozen text config (``recall_exp.Cfg()``: dense bge-small, EDGAR aliases, company-year-type
filter, bge-reranker-base over a depth-50 pool) unrestricted, builds each question's candidate pages
(``subset.build_candidates``) and reruns the same config restricted to the chunks of those pages. Cross-encoder scores
go to a private copy of the frozen rerank cache under ``data/visual-cache`` (other runs append to the shared one).
Everything under ``data/visual-cache`` is gitignored and may hold question text; ``results/w6-visual.json`` holds ids
and numbers only.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from filings_analyst.eval import recall_exp
from filings_analyst.eval import split as split_mod
from filings_analyst.eval.cli import DEFAULT_ROOT
from filings_analyst.eval.financebench import pdf_path
from filings_analyst.eval.metrics import hit_at_k, recall_at_k, reciprocal_rank
from filings_analyst.rag import embed, parse, query, retrieve
from filings_analyst.visual import fusion, subset

CACHE = Path("data/visual-cache")
RAG_CACHE = Path("data/rag-cache")
OUT = Path("results/w6-visual.json")
RRF_KS = (5, 10, 20, 40, 60)
ALPHAS = tuple(round(a * 0.1, 1) for a in range(11))


def _n_pages(doc: str) -> int:
    with (RAG_CACHE / "pages" / f"{doc}.jsonl").open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def prepare(target: int, full: bool = False) -> None:
    """``full``: every page of the question's document is a candidate (whole-document check, no sampling)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    env = recall_exp.load_env(DEFAULT_ROOT, RAG_CACHE)
    cfg = recall_exp.Cfg()
    shared = recall_exp.cache_path(RAG_CACHE, env, cfg.reranker, 0, cfg.embed_model)  # the frozen reranker's shared cache
    private = CACHE / "rerank-frozen.jsonl"
    if not private.exists() and shared.exists():
        shutil.copyfile(shared, private)
    scorer = recall_exp.RerankCache(private, cfg.reranker)
    chunks = env.index.chunks
    page_rows: dict[tuple[str, int], list[int]] = env.by_page
    sfx = "-full" if full else ""
    plan = {"target": "all pages" if full else target, "seed": subset.SEED, "docs": {}, "questions": []}
    docs: dict[str, set[int]] = defaultdict(set)
    text_rows = []
    for n, q in enumerate(env.questions, 1):
        doc = q.doc_name
        pq = query.parse(q.question, env.aliases, env.tickers)
        mask = retrieve.allowed_mask(chunks, pq, "company-year-type", retrieve.YEAR_WINDOW)
        units, ranked, _ = recall_exp.retrieve_units(env, cfg, scorer, q.id, q.question, mask)
        un_pages = retrieve.retrieved_pages(ranked)
        gold = sorted(p for d, p in q.gold_pages if d == doc)
        pool_in_doc = [p for d, p in un_pages if d == doc]
        cands = (list(range(_n_pages(doc))) if full
                 else subset.build_candidates(q.id, gold, pool_in_doc, _n_pages(doc), target))
        docs[doc].update(cands)
        # frozen config restricted to the chunks of the candidate pages
        cset = {(doc, p) for p in cands}
        rmask = np.fromiter(((c.doc_name, c.page) in cset for c in chunks), dtype=bool, count=len(chunks))
        r_units, r_ranked, _ = recall_exp.retrieve_units(env, cfg, scorer, q.id, q.question, rmask)
        rerank_max: dict[int, float] = {}
        for c, s in r_ranked:
            rerank_max[c.page] = max(rerank_max.get(c.page, float("-inf")), s)
        qv = embed.normalize(env.qvec[q.id])
        dense_max: dict[int, float] = {}
        for p in cands:
            rows = page_rows.get((doc, p), [])
            if rows:
                dense_max[p] = float((env.index.matrix[rows] @ qv).max())
        text_rows.append({
            "id": q.id, "doc": doc, "gold": gold, "n_gold": len(q.gold_pages), "type": q.question_type,
            "candidates": cands, "pool_in_doc": pool_in_doc,
            "unrestricted_pages": [[d, p] for d, p in un_pages],
            "unrestricted_chunk_r10": recall_at_k(q.gold_pages, retrieve.retrieved_pages(units[:10]), 10),
            "restricted_chunk_r10": recall_at_k(q.gold_pages, retrieve.retrieved_pages(r_units[:10]), 10),
            "rerank_max": {str(p): s for p, s in rerank_max.items()},
            "dense_max": {str(p): s for p, s in dense_max.items()},
            "pages_without_chunks": [p for p in cands if (doc, p) not in page_rows],
        })
        plan["questions"].append({"id": q.id, "doc": doc, "question": q.question, "candidates": cands})
        if n % 25 == 0:
            print(f"prepare {n}/{len(env.questions)}", flush=True)
    plan["docs"] = {d: {"pdf": str(pdf_path(DEFAULT_ROOT, d)), "pages": sorted(ps)} for d, ps in sorted(docs.items())}
    (CACHE / f"plan{sfx}.json").write_text(json.dumps(plan) + "\n", encoding="utf-8")
    with (CACHE / f"text{sfx}.jsonl").open("w", encoding="utf-8") as f:
        for r in text_rows:
            f.write(json.dumps(r) + "\n")
    total = sum(len(d["pages"]) for d in plan["docs"].values())
    print(f"{len(plan['questions'])} questions, {len(plan['docs'])} docs, {total} distinct pages to index; "
          f"mean candidates {np.mean([len(q['candidates']) for q in plan['questions']]):.1f}")


def _table_shares(docs: set[str]) -> dict[str, dict[int, float]]:
    out = {}
    for d in docs:
        els = parse.load_cached_elements(d, RAG_CACHE)
        out[d] = subset.table_share((e.page, e.kind, e.text) for e in els)
    return out


def _systems(t: dict, vis: dict[int, float], rrf_k: int, alpha: float) -> dict[str, list[int]]:
    cands = t["candidates"]
    rerank = {int(p): s for p, s in t["rerank_max"].items()}
    dense = {int(p): s for p, s in t["dense_max"].items()}
    text = fusion.full_ranking(rerank, dense, cands)
    visual = fusion.ranking({p: vis[p] for p in cands})
    # text score for the blend: reranker for pool pages, below every pool page otherwise (dense order kept)
    lo = min(rerank.values(), default=0.0) - 1.0
    text_score = {p: rerank[p] if p in rerank else lo - i * 1e-3 for i, p in enumerate(text)}
    return {
        "text": text,
        "visual": visual,
        "rrf": fusion.rrf([text, visual], rrf_k),
        "blend": fusion.blend(text_score, vis, alpha, cands),
    }


def _rows(texts: list[dict], vis: dict[str, dict[int, float]], rrf_k: int, alpha: float) -> dict[str, dict[str, dict]]:
    """qid -> system -> page metrics."""
    out = {}
    for t in texts:
        ranks = _systems(t, vis[t["id"]], rrf_k, alpha)
        out[t["id"]] = {s: fusion.page_metrics(t["doc"], t["gold"], r) for s, r in ranks.items()}
        # unrestricted reference: pages of the reranked pool over the filtered corpus (other docs count as misses)
        un_all = [(d, p) for d, p in t["unrestricted_pages"]]
        gold_keys = [(t["doc"], p) for p in t["gold"]]
        m = {f"r{k}": recall_at_k(gold_keys, un_all, k) for k in fusion.KS}
        m["hit10"] = float(hit_at_k(gold_keys, un_all, 10))
        m["rr"] = reciprocal_rank(gold_keys, un_all)
        out[t["id"]]["text_unrestricted"] = m
    return out


def _mean_r10(rows: dict, ids: list[str], system: str) -> float:
    return float(np.mean([rows[i][system]["r10"] for i in ids])) if ids else 0.0


def _dev_score(rows: dict, ids: list[str], system: str) -> tuple[float, float]:
    """Selection key on dev: R@10 then MRR."""
    return (_mean_r10(rows, ids, system), float(np.mean([rows[i][system]["rr"] for i in ids])))


def evaluate(
    model_slug: str, full: bool = False, run_name: str | None = None, only: Path | None = None,
    rrf_k: int | None = None, alpha: float | None = None,
) -> None:
    """``only``: keep the questions that have scores in that file (a partial whole-document run); ``rrf_k``/``alpha``:
    fix the fusion settings instead of choosing them on dev (to compare runs at the same settings)."""
    sfx = "-full" if full else ""
    texts = [json.loads(line) for line in (CACHE / f"text{sfx}.jsonl").open(encoding="utf-8") if line.strip()]
    vis = {}
    for line in (CACHE / f"scores-{model_slug}{sfx}.jsonl").open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            vis[r["id"]] = {int(p): s for p, s in r["scores"].items()}
    if only is not None:
        keep = {json.loads(line)["id"] for line in only.open(encoding="utf-8") if line.strip()}
        texts = [t for t in texts if t["id"] in keep]
    missing = [t["id"] for t in texts if t["id"] not in vis]
    if missing:
        raise SystemExit(f"{len(missing)} questions have no visual scores")
    split = split_mod.load_split(split_mod.DEFAULT_PATH)
    have = {t["id"] for t in texts}
    dev, test = sorted(set(split["dev"]) & have), sorted(set(split["test"]) & have)
    dev_texts = [t for t in texts if t["id"] in set(dev)]
    # choose fusion settings on dev only
    best_k = rrf_k if rrf_k is not None else max(
        RRF_KS, key=lambda k: _dev_score(_rows(dev_texts, vis, k, 0.5), dev, "rrf"))
    best_a = alpha if alpha is not None else max(
        ALPHAS, key=lambda a: _dev_score(_rows(dev_texts, vis, 60, a), dev, "blend"))
    rows = _rows(texts, vis, best_k, best_a)
    shares = _table_shares({t["doc"] for t in texts})
    by_id = {t["id"]: t for t in texts}

    def table_heavy(t: dict) -> bool:
        return any(subset.is_table_heavy(shares[t["doc"]].get(p, 0.0)) for p in t["gold"])

    slices = {
        "overall": lambda t: True,
        "table_heavy_gold": table_heavy,
        "multi_page_gold": lambda t: t["n_gold"] > 1,
        "gold_missed_by_text_pool": lambda t: not set(t["gold"]) & set(t["pool_in_doc"]),
    }
    systems = ("text_unrestricted", "text", "visual", "rrf", "blend")
    table: dict = {}
    for split_name, ids in (("dev", dev), ("test", test), ("all", dev + test)):
        table[split_name] = {}
        for sl, f in slices.items():
            sel = [i for i in ids if f(by_id[i])]
            table[split_name][sl] = {s: fusion.summarize([rows[i][s] for i in sel]) for s in systems}
            table[split_name][sl]["text_chunk_units_R@10"] = {
                "restricted": round(float(np.mean([by_id[i]["restricted_chunk_r10"] for i in sel])), 4) if sel else None,
                "unrestricted": round(float(np.mean([by_id[i]["unrestricted_chunk_r10"] for i in sel])), 4) if sel else None,
            }
    # questions where fusion/visual put a gold page in the top 10 that restricted text did not
    newly = {}
    for s in ("visual", "rrf", "blend"):
        newly[s] = {sp: sum(rows[i][s]["hit10"] > rows[i]["text"]["hit10"] for i in ids)
                    for sp, ids in (("dev", dev), ("test", test))}
        newly[s]["lost_dev"] = sum(rows[i][s]["hit10"] < rows[i]["text"]["hit10"] for i in dev)
        newly[s]["lost_test"] = sum(rows[i][s]["hit10"] < rows[i]["text"]["hit10"] for i in test)
    gold_pages = [(t["doc"], p) for t in texts for p in t["gold"]]
    n_heavy_pages = sum(subset.is_table_heavy(shares[d].get(p, 0.0)) for d, p in set(gold_pages))
    stats_path = CACHE / f"stats-{model_slug}{sfx}.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    stats.get("index", {}).pop("page_hash", None)
    plan = json.loads((CACHE / f"plan{sfx}.json").read_text(encoding="utf-8"))
    result = {
        "candidates": "whole document" if full else "subset",
        "model": stats.get("model"), "quant": stats.get("quant"),
        "subset": {
            "questions": len(texts), "docs": len({t["doc"] for t in texts}),
            "distinct_pages_indexed": sum(len(plan["docs"][d]["pages"]) for d in {t["doc"] for t in texts}),
            "target_pages_per_question": plan["target"],
            "mean_candidates_per_question": round(float(np.mean([len(t["candidates"]) for t in texts])), 1),
            "seed": plan["seed"],
            "rule": ("every page of the question's document (whole-document check)" if full else
                     "gold pages + pages of the question's doc in the frozen text pipeline's depth-50 reranked pool + "
                     "seeded random pages of the same doc up to the target") + "; both systems rank the same candidates",
            "distinct_gold_pages": len(set(gold_pages)), "table_heavy_gold_pages": n_heavy_pages,
            "table_heavy_rule": f"page table chars / parsed chars >= {subset.TABLE_HEAVY_SHARE} (Docling elements); "
                                "a question is in the slice when any gold page is table-heavy",
            "candidate_pages_without_text_chunks": sum(len(t["pages_without_chunks"]) for t in texts),
        },
        "systems": {
            "text_unrestricted": "frozen config over the filtered corpus (reference; page ranking of the reranked pool)",
            "text": "frozen config restricted to the candidate pages' chunks; pool pages by max rerank score, "
                    "remaining candidates by max dense similarity",
            "visual": "MaxSim of query tokens vs page-image patch embeddings over the candidate pages",
            "rrf": f"reciprocal rank fusion of text and visual page rankings, k={best_k} (chosen on dev from {list(RRF_KS)})",
            "blend": f"alpha*minmax(text) + (1-alpha)*minmax(visual), alpha={best_a} (chosen on dev from 0..1 by .1)",
        },
        "metric_note": "page-level: R@k over the top k distinct pages, hit@10, MRR. text_chunk_units_R@10 is the frozen "
                       "pipeline's own measure (pages of the top 10 chunks).",
        "fusion_params": {"rrf_k": best_k, "blend_alpha": best_a,
                          "selected_on": "dev" if rrf_k is None and alpha is None else "fixed from the subset-4bit run"},
        "results": table,
        "newly_hit_at_10_vs_text": newly,
        "cost": stats,
        "per_question": {i: {s: {k: round(v, 4) for k, v in rows[i][s].items()} for s in systems} for i in dev + test},
    }
    doc = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    doc["experiment"] = ("w6 visual retrieval: page-image late interaction (ColQwen) vs the frozen text pipeline, both "
                         "ranking the same candidate pages of the question's own document; ids and numbers only")
    doc.setdefault("runs", {})[run_name or model_slug + sfx] = result
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    for sp in ("dev", "test"):
        for sl in slices:
            line = " | ".join(f"{s} {table[sp][sl][s].get('R@10', 0):.3f}/{table[sp][sl][s].get('MRR', 0):.3f}"
                              for s in systems)
            print(f"{sp:4s} {sl:26s} n={table[sp][sl]['text']['n']:3d} R@10/MRR: {line}")
    print(f"rrf k={best_k} alpha={best_a}; newly hit@10: {newly}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="visual-experiment", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--target", type=int, default=subset.DEFAULT_TARGET)
    p.add_argument("--full", action="store_true", help="every page of the question's document is a candidate")
    e = sub.add_parser("evaluate")
    e.add_argument("--model-slug", default="vidore-colqwen2-v1-0")
    e.add_argument("--full", action="store_true")
    e.add_argument("--only", type=Path, help="keep only the questions scored in this scores file")
    e.add_argument("--rrf-k", type=int)
    e.add_argument("--alpha", type=float)
    e.add_argument("--run-name", help="key under runs in the results file (default: slug + -full)")
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        prepare(args.target, args.full)
    else:
        evaluate(args.model_slug, args.full, args.run_name, args.only, args.rrf_k, args.alpha)


if __name__ == "__main__":
    main()
