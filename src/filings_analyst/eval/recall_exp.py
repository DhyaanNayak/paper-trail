"""Recall experiments harness (retrieval only, no API calls): candidate pool -> cross-encoder -> selection -> page metrics.

    python -m filings_analyst.eval.recall_exp --split dev --configs frozen,div1 [--out results/w9-recall-experiments.json]

Cross-encoder scores are cached per (question id, chunk id) under ``<cache>/recall-exp/`` (separate from the index
cache), so selection variants rerun in seconds. Tune on ``--split dev``; ``--split test`` is for the final read of a
config. Each row says what a "unit" is: ``chunk`` (k chunks reach the answerer) or ``page`` (k whole pages).
R@k is page recall over the pages of the first k units (the pages of the top k CHUNKS for chunk units, as
``fa-rag retrieve`` computes it). ``pool_r50`` is page recall of the top 50 reranked pool candidates (the frozen
config's ceiling measure); ``pool_recall`` covers the whole reranked pool. Context tokens are chars/4 of the unit
texts (``Chunk.text``, what ``answer.build_params`` sends), excluding prompt and fence overhead.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from filings_analyst.eval import split as split_mod
from filings_analyst.eval.cli import DEFAULT_ROOT
from filings_analyst.eval.financebench import Question, load_documents, load_questions
from filings_analyst.eval.metrics import hit_at_k, recall_at_k, reciprocal_rank
from filings_analyst.rag import context, corpus_build, edgar_names, embed, query, recall, rerank, retrieve
from filings_analyst.rag.corpus import Chunk
from filings_analyst.rag.sparse import BM25
from filings_analyst.stage2 import rag_corpus as stage2_corpus

FROZEN_FLAGS = ("--chunker template --min-chars 300 --retriever dense --aliases edgar --filter company-year-type "
                "--rerank BAAI/bge-reranker-base --rerank-depth 50 --k-chunks 10")
DEFAULT_OUT = Path("results/w9-recall-experiments.json")
JINA = "jinaai/jina-reranker-v2-base-multilingual"
M3 = "BAAI/bge-reranker-v2-m3"
ENS = f"BAAI/bge-reranker-base+{JINA}"


@dataclass(frozen=True)
class Cfg:
    """One retrieval configuration. Defaults are the frozen config."""
    pool: str = "dense"  # dense | hybrid | mq (dense multi-query RRF) | mq-hybrid
    depth: int = 50  # candidates reranked
    neighbours: int = 0  # after reranking, add pages +/-1 of the top N pages to the pool and rerank them too
    route: bool = False  # add the pages that are the routed primary statement(s) to the pool
    select: str = "chunks"  # chunks | diversify | pageagg | pages
    agg: str = "max"  # page aggregation for pageagg/pages
    m: int = 2  # top-m for agg=sum
    per_page: int = 1  # chunks per page for pageagg; max chunks per page for diversify
    k: int = 10
    initialisms: bool = False  # also match generic company-name initialisms as tickers
    reserve_route: int = 0  # guarantee up to this many routed-statement pages among the units (pageagg/pages only)
    reranker: str = "BAAI/bge-reranker-base"
    rerank_chars: int = 0  # truncate each candidate's text to this many characters before the cross-encoder (0 = off)
    embed_model: str = embed.MODEL_NAME
    note: str = ""

    @property
    def unit(self) -> str:
        return "page" if self.select == "pages" else "chunk"


CONFIGS: dict[str, Cfg] = {
    "frozen": Cfg(note="frozen week-3 config"),
    # 1. page aggregation / diversification over the frozen depth-50 pool
    "div1": Cfg(select="diversify", per_page=1),
    "div2": Cfg(select="diversify", per_page=2),
    "pa-max": Cfg(select="pageagg", agg="max", per_page=1),
    "pa-sum2": Cfg(select="pageagg", agg="sum", m=2, per_page=1),
    "pa-sum3": Cfg(select="pageagg", agg="sum", m=3, per_page=1),
    "pa-rrf": Cfg(select="pageagg", agg="rrf", per_page=1),
    "pa-sum2-pp2": Cfg(select="pageagg", agg="sum", m=2, per_page=2),
    "pages-max": Cfg(select="pages", agg="max", note="10 whole pages"),
    "pages5-max": Cfg(select="pages", agg="max", k=5, note="5 whole pages"),
    # 2. bigger pool
    "d100": Cfg(depth=100),
    "d100-div1": Cfg(depth=100, select="diversify", per_page=1),
    "d150-div1": Cfg(depth=150, select="diversify", per_page=1),
    "d200-div1": Cfg(depth=200, select="diversify", per_page=1),
    "d100-pa-sum2": Cfg(depth=100, select="pageagg", agg="sum", m=2),
    "d200-pa-sum2": Cfg(depth=200, select="pageagg", agg="sum", m=2),
    "hyb50-div1": Cfg(pool="hybrid", depth=50, select="diversify", per_page=1),
    "hyb100-div1": Cfg(pool="hybrid", depth=100, select="diversify", per_page=1),
    "nb5-div1": Cfg(neighbours=5, select="diversify", per_page=1),
    "nb10-div1": Cfg(neighbours=10, select="diversify", per_page=1),
    "d100-nb10-div1": Cfg(depth=100, neighbours=10, select="diversify", per_page=1),
    # 3. query side
    "mq50-div1": Cfg(pool="mq", depth=50, select="diversify", per_page=1),
    "mq100-div1": Cfg(pool="mq", depth=100, select="diversify", per_page=1),
    "route-div1": Cfg(route=True, select="diversify", per_page=1),
    "route-pa-res1": Cfg(route=True, select="pageagg", agg="max", reserve_route=1),
    "route-pa-res2": Cfg(route=True, select="pageagg", agg="max", reserve_route=2),
    # 5. stronger rerankers that fit in 8 GB (fp32 ONNX via fastembed, batch 16)
    "jina": Cfg(reranker=JINA),
    "jina-div1": Cfg(reranker=JINA, select="diversify", per_page=1),
    "m3c2k": Cfg(reranker=M3, rerank_chars=2000, note="m3 on the first 2000 chars (full 8K context spills an 8 GB GPU)"),
    "m3c2k-div1": Cfg(reranker=M3, rerank_chars=2000, select="diversify", per_page=1),
    # 4. company parsing: generic initialisms ("JnJ") as tickers
    "init-div1": Cfg(initialisms=True, select="diversify", per_page=1),
    # 5/6. jina reranker with the pool and query strategies, ensembles
    "jina-init-div1": Cfg(reranker=JINA, initialisms=True, select="diversify", per_page=1),
    "jina-d100-div1": Cfg(reranker=JINA, depth=100, select="diversify", per_page=1),
    "jina-route-div1": Cfg(reranker=JINA, route=True, select="diversify", per_page=1),
    "jina-mq50-div1": Cfg(reranker=JINA, pool="mq", select="diversify", per_page=1),
    "jina-nb5-div1": Cfg(reranker=JINA, neighbours=5, select="diversify", per_page=1),
    "jina-hyb50-div1": Cfg(reranker=JINA, pool="hybrid", select="diversify", per_page=1),
    "ens-bj-div1": Cfg(reranker=ENS, select="diversify", per_page=1),
    # 6. combinations
    "jina-d100-route-div1": Cfg(reranker=JINA, depth=100, route=True, select="diversify", per_page=1),
    "jina-d100-route-nb5-div1": Cfg(reranker=JINA, depth=100, route=True, neighbours=5, select="diversify", per_page=1),
    "jina-mq100-route-div1": Cfg(reranker=JINA, pool="mq", depth=100, route=True, select="diversify", per_page=1),
    "ens-route-div1": Cfg(reranker=ENS, route=True, select="diversify", per_page=1),
    "ens-route-nb5-div1": Cfg(reranker=ENS, route=True, neighbours=5, select="diversify", per_page=1),
    "ens-d100-div1": Cfg(reranker=ENS, depth=100, select="diversify", per_page=1),
    "ens-d100-route-div1": Cfg(reranker=ENS, depth=100, route=True, select="diversify", per_page=1),
    "ens-d100-route-nb5-div1": Cfg(reranker=ENS, depth=100, route=True, neighbours=5, select="diversify", per_page=1),
    "ens-mq100-route-div1": Cfg(reranker=ENS, pool="mq", depth=100, route=True, select="diversify", per_page=1),
    "ens-mq50-route-div1": Cfg(reranker=ENS, pool="mq", depth=50, route=True, select="diversify", per_page=1),
    "ens-mq150-route-div1": Cfg(reranker=ENS, pool="mq", depth=150, route=True, select="diversify", per_page=1),
    "ens-mq100-div1": Cfg(reranker=ENS, pool="mq", depth=100, select="diversify", per_page=1),
    "ens-mq100-route-init-div1": Cfg(reranker=ENS, pool="mq", depth=100, route=True, initialisms=True, select="diversify", per_page=1),
    "ens-mq100-route": Cfg(reranker=ENS, pool="mq", depth=100, route=True, note="no page diversification"),
    "ens-mq100-route-pages5": Cfg(reranker=ENS, pool="mq", depth=100, route=True, select="pages", k=5, note="5 whole pages"),
}


# ---- state ---------------------------------------------------------------------------------------------------------

@dataclass
class Env:
    questions: list[Question]
    index: embed.Index
    embedder: embed.Embedder
    aliases: dict[str, str]
    tickers: dict[str, str]
    pos: dict[str, int]  # chunk id -> row
    by_page: dict[tuple[str, int], list[int]]  # page -> chunk rows (idx order)
    page_statement: dict[tuple[str, int], str]
    tickers_init: dict[str, str] = field(default_factory=dict)  # tickers + generic initialisms ("JnJ")
    bm25: BM25 | None = None
    qvec: dict[str, np.ndarray] = field(default_factory=dict)
    subvecs: dict[str, np.ndarray] = field(default_factory=dict)


def build_aliases(
    root: Path, doc_names: set[str], stage2: bool = False,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """``--aliases edgar`` (same sources as ``fa-rag``): doc names, FinanceBench company names (stage 2: its company
    list), EDGAR registrant titles and tickers. Also returns tickers + generic initialisms."""
    extra: dict[str, set[str]] = {}
    if stage2:
        extra = {k: set(v) for k, v in stage2_corpus.extra_names(doc_names).items()}
    else:
        for d in load_documents(root):
            if d.doc_name in doc_names:
                extra.setdefault(query.company_key(d.doc_name), set()).add(d.company)
    names = {key: {*extra.get(key, ()), key} for key in {query.company_key(n) for n in doc_names}}
    entries = edgar_names.load_entries()
    titles, tickers = edgar_names.match_corpus(names, entries)
    for key, ts in titles.items():
        extra.setdefault(key, set()).update(ts)
    inits = recall.initialisms({k: [n for n in v if n != k] for k, v in extra.items()}, reserved={e.ticker for e in entries} - set(tickers))
    return query.company_aliases(doc_names, extra), tickers, {**inits, **tickers}


def load_env(root: Path, cache: Path, embed_model: str = embed.MODEL_NAME, stage2: bool = False) -> Env:
    """The frozen index (template chunks, min-chars 300) and aliases; ``stage2``: the stage 2 corpus and the answerable
    golden questions (held-out check only)."""
    if stage2:
        questions = [q for q in stage2_corpus.questions() if q.gold_pages]
        chunks = stage2_corpus.chunks()
    else:
        questions = load_questions(root)
        chunks = corpus_build.build_chunks(root, cache, questions, 1500, 200, "template", context.DEFAULT_MODEL, 300)
    embedder = embed.FastEmbedder(embed_model)
    index = embed.load_index(chunks, embed_model, cache)
    if index is None:
        raise SystemExit(f"no {embed_model} index in {cache}: run `fa-rag index --chunker template --min-chars 300` first")
    aliases, tickers, tickers_init = build_aliases(root, {c.doc_name for c in index.chunks}, stage2)
    return make_env(questions, index, embedder, aliases, tickers, tickers_init)


def make_env(
    questions: list[Question], index: embed.Index, embedder: embed.Embedder, aliases: dict[str, str],
    tickers: dict[str, str], tickers_init: dict[str, str] | None = None,
) -> Env:
    """Page maps and statement labels over ``index`` (used by ``fa-rag --recall-config`` too)."""
    pos = {c.id: i for i, c in enumerate(index.chunks)}
    by_page: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i, c in enumerate(index.chunks):
        by_page[(c.doc_name, c.page)].append(i)
    for rows in by_page.values():
        rows.sort(key=lambda i: index.chunks[i].idx)
    page_statement = {}
    for p, rows in by_page.items():
        s = recall.statement_of_page(index.chunks[i].text for i in rows)
        if s:
            page_statement[p] = s
    return Env(questions, index, embedder, aliases, tickers, pos, dict(by_page), page_statement, tickers_init or tickers)


class RerankCache:
    """(question id, chunk id) -> cross-encoder score, persisted as JSON lines (append-only)."""

    def __init__(self, path: Path, model: str, max_chars: int = 0) -> None:
        self.path = path
        self.max_chars = max_chars
        self.reranker = rerank.Reranker(model)
        self.scores: dict[tuple[str, str], float] = {}
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        self.scores[(r["q"], r["c"])] = r["s"]

    def score(self, qid: str, question: str, chunks: list[Chunk]) -> list[float]:
        missing = [c for c in dict.fromkeys(chunks) if (qid, c.id) not in self.scores]
        if missing:
            for attempt in range(10):
                try:
                    view = [replace(c, context="", text=c.embedded_text[: self.max_chars]) if self.max_chars else c for c in missing]
                    out = self.reranker.rerank(question, [(c, 0.0) for c in view], len(view))
                    got = {c.id: s for c, s in out}
                    vals = [got[c.id] for c in missing]
                    break
                except Exception as e:  # CUDA OOM: halve the batch (long-context models), then wait for other GPU users
                    if "memory" not in str(e).lower() or attempt == 9:
                        raise
                    if rerank.RERANK_BATCH > 1:
                        rerank.RERANK_BATCH //= 2
                        print(f"rerank OOM: batch -> {rerank.RERANK_BATCH}", flush=True)
                    else:
                        print(f"rerank OOM at batch 1, retry {attempt + 1} in 30s", flush=True)
                        time.sleep(30)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                for c, s in zip(missing, vals, strict=True):
                    self.scores[(qid, c.id)] = float(s)
                    f.write(json.dumps({"q": qid, "c": c.id, "s": float(s)}) + "\n")
        return [self.scores[(qid, c.id)] for c in chunks]


class Ensemble:
    """Mean of the members' per-question z-scored cross-encoder scores (scale-free score fusion)."""

    def __init__(self, members: list[RerankCache]) -> None:
        self.members = members

    def score(self, qid: str, question: str, chunks: list[Chunk]) -> list[float]:
        total = np.zeros(len(chunks))
        for m in self.members:
            v = np.asarray(m.score(qid, question, chunks), dtype=float)
            total += (v - v.mean()) / (v.std() or 1.0)
        return (total / len(self.members)).tolist()


def members(spec: str, rerank_chars: int) -> list[tuple[str, int]]:
    """``model[@chars]+model[@chars]`` -> [(model, chars)]; a member without ``@`` uses ``rerank_chars``."""
    out = []
    for part in spec.split("+"):
        name, _, chars = part.partition("@")
        out.append((name, int(chars) if chars else rerank_chars))
    return out


# ---- one question ------------------------------------------------------------------------------------------------

def _pool(env: Env, cfg: Cfg, qid: str, question: str, mask: np.ndarray) -> list[int]:
    chunks = env.index.chunks
    if qid not in env.qvec:
        env.qvec[qid] = env.embedder.embed_query(question)
    dense = env.index.matrix @ embed.normalize(env.qvec[qid])
    if cfg.pool == "dense":
        return recall.top_masked(dense, mask, chunks, cfg.depth)
    rankings, weights = [], []
    if cfg.pool in ("hybrid", "mq-hybrid"):
        if env.bm25 is None:
            env.bm25 = BM25([c.embedded_text for c in chunks])
        hits = retrieve.hybrid_search(
            env.index, env.bm25, env.qvec[qid], question, cfg.depth, mask, depth=cfg.depth, retriever="hybrid",
            fusion="score", dense_weight=0.85, bm25_stopwords=True,
        )
        hyb = [env.pos[c.id] for c, _ in hits]
        if cfg.pool == "hybrid":
            return hyb
        rankings.append(hyb)
        weights.append(1.0)
    else:
        rankings.append(recall.top_masked(dense, mask, chunks, cfg.depth))
        weights.append(1.0)
    for s in recall.decompose(question):
        key = f"{qid}\x00{s}"
        if key not in env.subvecs:
            env.subvecs[key] = env.embedder.embed_query(s)
        sd = env.index.matrix @ embed.normalize(env.subvecs[key])
        rankings.append(recall.top_masked(sd, mask, chunks, cfg.depth))
        weights.append(0.5)
    return recall.fuse_rankings(rankings, weights=weights)[: cfg.depth]


def _routed_pages(env: Env, question: str, mask: np.ndarray) -> list[tuple[str, int]]:
    want = recall.statements_for(question)
    if not want:
        return []
    allowed_docs = {env.index.chunks[i].doc_name for i in np.flatnonzero(mask)}
    return [p for p, s in env.page_statement.items() if s in want and p[0] in allowed_docs]


def retrieve_units(
    env: Env, cfg: Cfg, scorer: RerankCache | Ensemble, qid: str, question: str, mask: np.ndarray,
) -> tuple[list[tuple[Chunk, float]], list[tuple[Chunk, float]], list[str]]:
    """(units, reranked pool, unit texts) for one question under ``cfg``; ``mask`` is the company/year/type filter.
    For ``select="pages"`` each unit is a page's first chunk standing in for the whole page (texts are whole pages)."""
    chunks = env.index.chunks
    pool = _pool(env, cfg, qid, question, mask)
    routed = _routed_pages(env, question, mask) if cfg.route or cfg.reserve_route else []
    if cfg.route:
        pool = list(dict.fromkeys(pool + [i for p in routed for i in env.by_page[p]]))
    cand = [chunks[i] for i in pool]
    scores = scorer.score(qid, question, cand)
    ranked = sorted(zip(cand, scores, strict=False), key=lambda h: -h[1])  # stable: ties keep pool order
    if cfg.neighbours:
        top_pages = [p for p, _ in recall.page_scores(ranked, "max")[: cfg.neighbours]]
        have = {c.id for c in cand}
        extra = [chunks[i] for p in recall.neighbour_pages(top_pages) for i in env.by_page.get(p, [])
                 if mask[i] and chunks[i].id not in have]
        if extra:
            cand = cand + extra
            ranked = sorted(zip(cand, scorer.score(qid, question, cand), strict=False), key=lambda h: -h[1])
    # selection
    if cfg.select == "chunks":
        units = ranked[: cfg.k]
    elif cfg.select == "diversify":
        units = recall.diversify(ranked, cfg.k, cfg.per_page)
    elif cfg.select in ("pageagg", "pages"):
        scored = [(c, recall.sigmoid(s)) for c, s in ranked] if cfg.agg == "sum" else ranked
        order = [p for p, _ in recall.page_scores(scored, cfg.agg, cfg.m)]
        if cfg.reserve_route and routed:
            rset = set(routed)
            n_pages = cfg.k if cfg.select == "pages" else cfg.k // max(cfg.per_page, 1)
            head = order[:n_pages]
            have = sum(p in rset for p in head)
            need = [p for p in order if p in rset and p not in head][: max(0, cfg.reserve_route - have)]
            if need:
                keep = head[: n_pages - len(need)]
                order = keep + need + [p for p in order if p not in keep and p not in need]
        if cfg.select == "pageagg":
            units = recall.select_by_page(ranked, cfg.k, order, cfg.per_page)
        else:
            units = [(chunks[env.by_page[p][0]], 0.0) for p in order[: cfg.k]]  # placeholder chunk per page
            texts = recall.pages_text({p: [chunks[i] for i in env.by_page[p]] for p in order[: cfg.k]}, order[: cfg.k])
    else:
        raise ValueError(cfg.select)
    if cfg.select != "pages":
        texts = [c.text for c, _ in units]
    return units, ranked, texts


def run_question(env: Env, cfg: Cfg, scorer: RerankCache | Ensemble, q: Question) -> dict:
    pq = query.parse(q.question, env.aliases, env.tickers_init if cfg.initialisms else env.tickers)
    mask = retrieve.allowed_mask(env.index.chunks, pq, "company-year-type", retrieve.YEAR_WINDOW)
    units, ranked, texts = retrieve_units(env, cfg, scorer, q.id, q.question, mask)
    pages = [recall.page_of(c) for c, _ in units]
    pool_pages = retrieve.retrieved_pages(ranked)
    gold = q.gold_pages
    row = {"id": q.id, "type": q.question_type, "n_gold": len(gold), "parsed": bool(pq.companies)}
    for k in (1, 5, 10):
        row[f"r{k}"] = recall_at_k(gold, retrieve.retrieved_pages(units[:k]) if cfg.select != "pages" else pages[:k], k)
    row["hit10"] = hit_at_k(gold, pages[:10], 10)
    row["rr"] = reciprocal_rank(gold, pages)
    row["pool_r50"] = recall_at_k(gold, retrieve.retrieved_pages(ranked[:50]), 50)
    row["pool_recall"] = len(set(gold) & set(pool_pages)) / len(gold)
    row["pool_size"] = len(ranked)
    row["tokens"] = sum(len(t) for t in texts) / 4
    row["distinct_pages"] = len(set(pages))
    return row


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    out = {"n": n}
    for key, name in (("r1", "R@1"), ("r5", "R@5"), ("r10", "R@10"), ("hit10", "hit@10"), ("rr", "MRR"),
                      ("pool_r50", "pool_R@50"), ("pool_recall", "pool_recall"), ("tokens", "context_tokens"),
                      ("distinct_pages", "distinct_pages"), ("pool_size", "pool_size")):
        out[name] = round(sum(float(r[key]) for r in rows) / n, 4)
    multi = [r for r in rows if r["n_gold"] > 1]
    out["R@10_multi_page"] = round(sum(r["r10"] for r in multi) / len(multi), 4) if multi else None
    out["n_multi_page"] = len(multi)
    return out


def flags_for(cfg: Cfg) -> str:
    """Human-readable flags: the frozen fa-rag flags plus this harness's strategy settings."""
    base = FROZEN_FLAGS.replace("--rerank-depth 50", f"--rerank-depth {cfg.depth}").replace("--k-chunks 10", f"--k-chunks {cfg.k}")
    base = base.replace("BAAI/bge-reranker-base", cfg.reranker)
    d = {k: v for k, v in asdict(cfg).items() if v != getattr(Cfg(), k) and k not in ("depth", "k", "reranker", "note")}
    return base + "".join(f" [{k}={v}]" for k, v in d.items())


def cache_path(cache: Path, env: Env, model: str, chars: int, embed_model: str) -> Path:
    stem = embed.index_path(list(env.index.chunks), embed_model, cache).stem
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", model).strip("-").lower()
    trunc = f"-c{chars}" if chars else ""
    return cache / "recall-exp" / f"rerank-{slug}{trunc}-{stem}.jsonl"


_cache_path = cache_path  # old name, kept while other modules move to cache_path


def make_scorer(
    cfg: Cfg, env: Env, cache: Path, caches: dict[tuple[str, int], RerankCache] | None = None,
) -> RerankCache | Ensemble:
    """The cross-encoder (or z-score ensemble) of ``cfg``, its scores cached under ``<cache>/recall-exp``."""
    caches = {} if caches is None else caches
    mem = members(cfg.reranker, cfg.rerank_chars)
    for model, chars in mem:
        if (model, chars) not in caches:
            caches[(model, chars)] = RerankCache(cache_path(cache, env, model, chars, cfg.embed_model), model, chars)
    return caches[mem[0]] if len(mem) == 1 else Ensemble([caches[m] for m in mem])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="recall_exp", description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--cache", type=Path, default=Path("data/rag-cache"))
    ap.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    ap.add_argument("--corpus", choices=("financebench", "stage2"), default="financebench",
                    help="stage2: answerable golden questions over the stage 2 index (held-out check; --split ignored)")
    ap.add_argument("--configs", required=True, help="comma-separated names from CONFIGS")
    ap.add_argument("--out", type=Path, help="merge rows into this JSON (keyed by config name and split)")
    ap.add_argument("--per-question", type=Path, help="write per-question rows (JSONL) here")
    ap.add_argument("--rerank-batch", type=int, help="cross-encoder batch size (default rerank.RERANK_BATCH); lower it when "
                    "long chunks or another GPU user push memory into shared RAM")
    args = ap.parse_args(argv)
    if args.rerank_batch:
        rerank.RERANK_BATCH = args.rerank_batch
    names = args.configs.split(",")
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        raise SystemExit(f"unknown configs {unknown}; known: {sorted(CONFIGS)}")
    stage2 = args.corpus == "stage2"
    if stage2:
        args.cache, args.split = stage2_corpus.CACHE, "golden"
    env = load_env(args.root, args.cache, stage2=stage2)
    split = split_mod.load_split(split_mod.DEFAULT_PATH)
    keep = set(split[args.split]) if args.split in ("dev", "test") else {q.id for q in env.questions}
    questions = [q for q in env.questions if q.id in keep]
    caches: dict[tuple[str, int], RerankCache] = {}
    results = json.loads(args.out.read_text(encoding="utf-8")) if args.out and args.out.exists() else {"rows": {}}
    per_q = []
    for name in names:
        cfg = CONFIGS[name]
        scorer = make_scorer(cfg, env, args.cache, caches)
        t0 = time.monotonic()
        rows = [run_question(env, cfg, scorer, q) for q in questions]
        s = summarize(rows)
        print(f"{name:18s} {args.split:4s} n={s['n']} R@1 {s['R@1']:.3f} R@5 {s['R@5']:.3f} R@10 {s['R@10']:.3f} "
              f"hit@10 {s['hit@10']:.3f} MRR {s['MRR']:.3f} poolR@50 {s['pool_R@50']:.3f} pool {s['pool_recall']:.3f} "
              f"multi {s['R@10_multi_page']} tok {s['context_tokens']:.0f} pages {s['distinct_pages']:.1f} "
              f"({time.monotonic() - t0:.0f}s)", flush=True)
        entry = results["rows"].setdefault(name, {"unit": cfg.unit, "k": cfg.k, "flags": flags_for(cfg), "cfg": asdict(cfg)})
        entry.update({"unit": cfg.unit, "k": cfg.k, "flags": flags_for(cfg), "cfg": asdict(cfg)})
        entry[args.split] = s
        per_q += [{"config": name, "split": args.split, **r} for r in rows]
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    if args.per_question:
        with args.per_question.open("w", encoding="utf-8") as f:
            for r in per_q:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
