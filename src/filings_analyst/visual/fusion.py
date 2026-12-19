"""Page rankings, late-interaction scoring and text+visual fusion for the visual experiment. Pure, no IO."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

import numpy as np

from filings_analyst.eval.metrics import hit_at_k, recall_at_k, reciprocal_rank

Page = int
KS = (1, 5, 10)


def maxsim(query: np.ndarray, page: np.ndarray) -> float:
    """ColBERT late interaction: sum over query tokens of the max dot product with any page token.
    ``query`` is (n_q, d), ``page`` is (n_p, d); both already L2-normalised per token by the model."""
    if query.ndim != 2 or page.ndim != 2 or query.shape[1] != page.shape[1]:
        raise ValueError(f"shape mismatch: query {query.shape}, page {page.shape}")
    sims = query.astype(np.float32) @ page.astype(np.float32).T
    return float(sims.max(axis=1).sum())


def ranking(scores: Mapping[Page, float]) -> list[Page]:
    """Pages by descending score; ties by page number."""
    return sorted(scores, key=lambda p: (-scores[p], p))


def full_ranking(primary: Mapping[Page, float], fallback: Mapping[Page, float], candidates: Collection[Page]) -> list[Page]:
    """Every candidate: those with a ``primary`` score first (by it), then the rest by ``fallback`` (missing = -inf).
    Used for the text pipeline: reranked pool pages first, other candidate pages by dense similarity."""
    head = [p for p in ranking(primary) if p in candidates]
    rest = sorted((p for p in candidates if p not in primary), key=lambda p: (-fallback.get(p, float("-inf")), p))
    return head + rest


def minmax(scores: Mapping[Page, float]) -> dict[Page, float]:
    """Scale to [0, 1]; constant scores map to 1.0."""
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi == lo:
        return {p: 1.0 for p in scores}
    return {p: (v - lo) / (hi - lo) for p, v in scores.items()}


def rrf(rankings: Sequence[Sequence[Page]], k: int = 60) -> list[Page]:
    """Reciprocal rank fusion; ties by page number."""
    s: dict[Page, float] = {}
    for r in rankings:
        for rank, p in enumerate(r, 1):
            s[p] = s.get(p, 0.0) + 1.0 / (k + rank)
    return ranking(s)


def blend(text: Mapping[Page, float], visual: Mapping[Page, float], alpha: float, candidates: Collection[Page]) -> list[Page]:
    """alpha * minmax(text) + (1 - alpha) * minmax(visual) over ``candidates``; a page without a score gets 0 there."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    t, v = minmax({p: text[p] for p in candidates if p in text}), minmax({p: visual[p] for p in candidates if p in visual})
    return ranking({p: alpha * t.get(p, 0.0) + (1 - alpha) * v.get(p, 0.0) for p in candidates})


def page_metrics(doc: str, gold: Collection[Page], ranked: Sequence[Page]) -> dict[str, float]:
    """Page R@1/5/10, hit@10 and reciprocal rank of one question's page ranking (k = distinct pages)."""
    g = [(doc, p) for p in gold]
    r = [(doc, p) for p in ranked]
    row = {f"r{k}": recall_at_k(g, r, k) for k in KS}
    row["hit10"] = float(hit_at_k(g, r, 10))
    row["rr"] = reciprocal_rank(g, r)
    return row


def summarize(rows: Sequence[Mapping[str, float]]) -> dict[str, float | int]:
    """Means of the page metrics over ``rows`` (each a ``page_metrics`` dict); ``{"n": 0}`` when empty."""
    if not rows:
        return {"n": 0}
    out: dict[str, float | int] = {"n": len(rows)}
    for key, name in (("r1", "R@1"), ("r5", "R@5"), ("r10", "R@10"), ("hit10", "hit@10"), ("rr", "MRR")):
        out[name] = round(sum(float(r[key]) for r in rows) / len(rows), 4)
    return out
