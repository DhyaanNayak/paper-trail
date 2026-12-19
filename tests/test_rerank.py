"""Reranker: ordering, truncation, tie-break, CLI wiring. A fake scorer stands in for the model (no download)."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from filings_analyst.rag import cli, rerank
from filings_analyst.rag.corpus import Chunk
from filings_analyst.rag.embed import Index, normalize


def _index():
    chunks = [Chunk(d, 0, 0, f"revenue {d}") for d in ("3M_2018_10K", "3M_2022_10K", "AMERICANEXPRESS_2022_10K")]
    return Index(normalize(np.eye(3, dtype=np.float32)), tuple(chunks))


def _hits(n):
    return [(Chunk("D", i, 0, f"t{i}"), 1.0 - i / 10) for i in range(n)]


def _by_text(table):
    return lambda q, docs: [table[d] for d in docs]


def test_scorer_reorders_hits_and_sees_embedded_text():
    seen = {}

    def scorer(q, docs):
        seen["q"], seen["docs"] = q, docs
        return [0.1, 0.9, 0.5]

    hits = _hits(3)
    out = rerank.Reranker("m", scorer).rerank("question?", hits, 3)
    assert [c.id for c, _ in out] == ["D:1:0", "D:2:0", "D:0:0"]
    assert [s for _, s in out] == [0.9, 0.5, 0.1]
    assert seen == {"q": "question?", "docs": [c.embedded_text for c, _ in hits]}


def test_top_n_truncates_and_exceeding_pool_returns_all():
    r = rerank.Reranker("m", lambda q, d: [0.1, 0.9, 0.5])
    assert [c.id for c, _ in r.rerank("q", _hits(3), 2)] == ["D:1:0", "D:2:0"]
    assert len(r.rerank("q", _hits(3), 10)) == 3


def test_ties_keep_original_rank():
    r = rerank.Reranker("m", lambda q, d: [0.5, 0.5, 0.9, 0.5])
    assert [c.id for c, _ in r.rerank("q", _hits(4), 4)] == ["D:2:0", "D:0:0", "D:1:0", "D:3:0"]


def test_empty_hits_never_calls_scorer():
    def boom(q, d):
        raise AssertionError("scorer called")

    assert rerank.Reranker("m", boom).rerank("q", [], 5) == []


def test_score_count_mismatch_raises():
    with pytest.raises(ValueError):
        rerank.Reranker("m", lambda q, d: [1.0]).rerank("q", _hits(2), 2)


def _retrieve_args(**kw):
    import argparse

    base = dict(retriever="dense", filter="none", k_chunks=2, year_window=(0, 1), fusion="rrf", dense_weight=0.5,
                bm25_stopwords=False, rerank=None, rerank_depth=50)
    return argparse.Namespace(**{**base, **kw})


def test_retrieve_rows_depth_pool_then_top_k(monkeypatch):
    idx = _index()
    emb = NS(embed_query=lambda t: np.array([1.0, 0.2, 0.1], dtype=np.float32))
    q = NS(id="q", question="3M revenue in FY2022")
    base, _ = cli._retrieve_rows(_retrieve_args(), [q], idx, emb)
    pools = []

    def scorer(qt, docs):
        pools.append(len(docs))
        return list(range(len(docs)))  # last candidate wins

    monkeypatch.setattr(cli, "_make_reranker", lambda m: rerank.Reranker(m, scorer))
    rr, _ = cli._retrieve_rows(_retrieve_args(rerank="fake", rerank_depth=len(idx.chunks)), [q], idx, emb)
    assert pools == [len(idx.chunks)] and len(rr[0][1]) == 2
    assert [c.id for c, _ in rr[0][1]][0] == idx.chunks[-1].id
    # depth below k is raised to k
    pools.clear()
    cli._retrieve_rows(_retrieve_args(rerank="fake", rerank_depth=1, k_chunks=2), [q], idx, emb)
    assert pools == [2]
    # default path: no reranker built, rows unchanged
    monkeypatch.setattr(cli, "_make_reranker", lambda m: pytest.fail("reranker built without --rerank"))
    again, _ = cli._retrieve_rows(_retrieve_args(), [q], idx, emb)
    assert [(c.id, s) for c, s in again[0][1]] == [(c.id, s) for c, s in base[0][1]]


def test_cli_retrieve_with_fake_reranker(tmp_path, monkeypatch):
    idx = _index()
    emb = NS(embed_query=lambda t: np.array([1.0, 0.2, 0.1], dtype=np.float32))
    last = idx.chunks[-1]
    qs = [NS(id="q1", question="3M revenue in FY2022", doc_name="3M_2022_10K", question_type="t",
             gold_pages=frozenset({(last.doc_name, last.page)}))]
    monkeypatch.setattr(cli, "load_questions", lambda root: qs)
    monkeypatch.setattr(cli, "_load_cached_index", lambda a, q: (idx, emb))
    monkeypatch.setattr(cli, "_make_reranker", lambda m: rerank.Reranker(m, lambda q, d: list(range(len(d)))))
    out, rep = tmp_path / "p.jsonl", tmp_path / "r.json"
    argv = ["retrieve", "--out", str(out), "--filter", "none", "--report", str(rep), "--k-chunks", "1"]
    cli.main(argv + ["--ks", "1"])
    plain = json.loads(rep.read_text(encoding="utf-8"))
    assert plain["rerank"] is None and plain["rerank_depth"] is None
    cli.main(argv + ["--ks", "1,500", "--rerank", "fake", "--rerank-depth", "3"])  # k=500 > depth: skipped
    r = json.loads(rep.read_text(encoding="utf-8"))
    assert r["rerank"] == "fake" and r["rerank_depth"] == 3 and set(r["recall"]) == {"1"}
    assert r["recall"]["1"] == 1.0  # fake scorer promoted the gold chunk (last of the pool) to rank 1
    with pytest.raises(SystemExit):
        cli.main(argv + ["--ks", "10", "--rerank", "fake", "--rerank-depth", "3"])
