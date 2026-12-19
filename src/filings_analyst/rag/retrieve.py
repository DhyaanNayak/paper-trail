"""Dense retrieval over the whole index (open corpus: the question's doc is not given)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Literal

import numpy as np

from filings_analyst.eval.financebench import PageKey
from filings_analyst.rag import access
from filings_analyst.rag.corpus import Chunk
from filings_analyst.rag.embed import Index, normalize
from filings_analyst.rag.query import ParsedQuery, company_key, doc_type, doc_year
from filings_analyst.rag.sparse import BM25

RRF_K = 60
YEAR_WINDOW = (0, 1)  # filing-year offsets applied to each parsed fiscal year


def search(index: Index, query_vec: np.ndarray, k_chunks: int, scope: access.Scope = access.DEFAULT_SCOPE) -> list[tuple[Chunk, float]]:
    """Top ``k_chunks`` by cosine among the chunks ``scope`` may read; ties broken by chunk id."""
    if k_chunks <= 0 or not index.chunks:
        return []
    scores = index.matrix @ normalize(query_vec)
    visible = access.visible(index.chunks, scope)
    if not visible.all():  # unreadable chunks never enter the top-k (filter before ranking, not after)
        scores = np.where(visible, scores, -np.inf)
        k_chunks = min(k_chunks, int(visible.sum()))
        if k_chunks <= 0:
            return []
    k = min(k_chunks, len(scores))
    kth = np.partition(scores, len(scores) - k)[len(scores) - k]
    cand = np.flatnonzero(scores >= kth)  # includes every tie at the cutoff
    top = sorted(cand.tolist(), key=lambda i: (-float(scores[i]), index.chunks[i].id))[:k]
    return [(index.chunks[i], float(scores[i])) for i in top]


def retrieved_pages(hits: list[tuple[Chunk, float]]) -> list[PageKey]:
    """Distinct (doc_name, page) in rank order."""
    return list(dict.fromkeys((c.doc_name, c.page) for c, _ in hits))


def allowed_docs(
    doc_names: Iterable[str], parsed: ParsedQuery, mode: Literal["none", "company", "company-year", "company-year-type"],
    year_window: tuple[int, ...] = YEAR_WINDOW,
) -> set[str]:
    """Doc names the query's parsed company (and fiscal years +/- ``year_window`` offsets) permit. No parsed
    company means no restriction; a year restriction that leaves nothing falls back to the company docs.
    ``company-year-type`` also keeps only docs of the form types the question cues (no cue: no restriction;
    a type restriction that leaves nothing is dropped)."""
    docs = set(doc_names)
    if mode == "none" or not parsed.companies:
        return docs
    docs = {d for d in docs if company_key(d) in parsed.companies}
    if mode in ("company-year", "company-year-type") and parsed.years:
        years = {y + o for y in parsed.years for o in year_window}
        by_year = {d for d in docs if doc_year(d) in years}
        if by_year:
            docs = by_year
    if mode == "company-year-type" and parsed.doc_types:
        by_type = {d for d in docs if doc_type(d) in parsed.doc_types}
        if by_type:
            docs = by_type
    return docs


def allowed_mask(
    chunks: Sequence[Chunk], parsed: ParsedQuery, mode: Literal["none", "company", "company-year", "company-year-type"],
    year_window: tuple[int, ...] = YEAR_WINDOW,
) -> np.ndarray:
    docs = allowed_docs({c.doc_name for c in chunks}, parsed, mode, year_window)
    return np.fromiter((c.doc_name in docs for c in chunks), dtype=bool, count=len(chunks))


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal rank fusion of chunk-index rankings; ties by chunk index."""
    scores = _rrf_scores(rankings, k)
    return sorted(scores, key=lambda i: (-scores[i], i))


def _rrf_scores(rankings: list[list[int]], k: int, weights: Sequence[float] | None = None) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking, w in zip(rankings, weights or [1.0] * len(rankings), strict=False):
        for rank, i in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0.0) + w / (k + rank)
    return scores


def _minmax(scores: np.ndarray, ranking: list[int]) -> dict[int, float]:
    """Min-max normalise the scores of ``ranking`` to [0, 1]; a constant list maps to 1.0."""
    if not ranking:
        return {}
    vals = scores[ranking]
    lo, hi = float(vals.min()), float(vals.max())
    if hi == lo:
        return {i: 1.0 for i in ranking}
    return {i: (float(scores[i]) - lo) / (hi - lo) for i in ranking}


def _rank(
    scores: np.ndarray, allowed: np.ndarray, chunks: Sequence[Chunk], n: int, positive_only: bool,
    scope: access.Scope = access.DEFAULT_SCOPE,
) -> list[int]:
    """Top ``n`` allowed chunk indices by score; ties broken by chunk id. ``allowed`` is AND-ed with what ``scope``
    may read (tenant, permissions, superseded filings: ``rag.access``) before the top-n is taken."""
    allowed = access.restrict(allowed, chunks, scope)
    cand = np.flatnonzero(allowed & (scores > 0)) if positive_only else np.flatnonzero(allowed)
    if len(cand) == 0 or n <= 0:
        return []
    n = min(n, len(cand))
    sub = scores[cand]
    kth = np.partition(sub, len(sub) - n)[len(sub) - n]
    pool = cand[sub >= kth]  # includes every tie at the cutoff
    return sorted(pool.tolist(), key=lambda i: (-float(scores[i]), chunks[i].id))[:n]


def hybrid_search(
    index: Index, bm25: BM25 | None, query_vec: np.ndarray, query_text: str, k_chunks: int,
    mask: np.ndarray, depth: int = 50, rrf_k: int = RRF_K, retriever: Literal["dense", "bm25", "hybrid"] = "dense",
    fusion: Literal["rrf", "wrrf", "score"] = "rrf", dense_weight: float = 0.5, bm25_stopwords: bool = False,
    scope: access.Scope = access.DEFAULT_SCOPE,
) -> list[tuple[Chunk, float]]:
    """Top ``k_chunks`` from the chosen retriever; ``mask`` AND ``scope`` (``rag.access``) restrict candidates before
    every top-k.
    Hybrid candidate depth is max(``depth``, ``k_chunks``); ``wrrf``/``score`` weight dense by ``dense_weight``."""
    chunks = index.chunks
    if k_chunks <= 0 or not chunks:
        return []
    dense = bm25_s = None
    if retriever in ("dense", "hybrid"):
        dense = index.matrix @ normalize(query_vec)
    if retriever in ("bm25", "hybrid"):
        if bm25 is None:
            raise ValueError(f"retriever {retriever!r} needs a BM25 index")
        bm25_s = bm25.scores(query_text, bm25_stopwords)
    if retriever == "dense":
        top = _rank(dense, mask, chunks, k_chunks, positive_only=False, scope=scope)
        return [(chunks[i], float(dense[i])) for i in top]
    if retriever == "bm25":
        top = _rank(bm25_s, mask, chunks, k_chunks, positive_only=True, scope=scope)
        return [(chunks[i], float(bm25_s[i])) for i in top]
    depth = max(depth, k_chunks)
    rankings = [
        _rank(dense, mask, chunks, depth, positive_only=False, scope=scope),
        _rank(bm25_s, mask, chunks, depth, positive_only=True, scope=scope),
    ]
    if fusion == "rrf":
        fused = _rrf_scores(rankings, rrf_k)  # scores for output; order comes from rrf()
        return [(chunks[i], fused[i]) for i in rrf(rankings, rrf_k)[:k_chunks]]
    weights = [dense_weight, 1.0 - dense_weight]
    if fusion == "wrrf":
        fused = _rrf_scores(rankings, rrf_k, weights)
    else:
        fused = {}
        for ranking, scores, w in zip(rankings, (dense, bm25_s), weights, strict=True):
            for i, v in _minmax(scores, ranking).items():
                fused[i] = fused.get(i, 0.0) + w * v
    return [(chunks[i], fused[i]) for i in sorted(fused, key=lambda i: (-fused[i], i))[:k_chunks]]
