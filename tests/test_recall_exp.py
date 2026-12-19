"""Recall harness pipeline (eval/recall_exp.retrieve_units) on a tiny index with a fake embedder and scorer."""

from __future__ import annotations

import numpy as np

from filings_analyst.eval import recall_exp
from filings_analyst.rag.corpus import Chunk
from filings_analyst.rag.embed import Index, normalize

CHUNKS = (
    Chunk("X_2019_10K", 1, 0, "revenue grew"),
    Chunk("X_2019_10K", 1, 1, "revenue grew again"),
    Chunk("X_2019_10K", 2, 0, "margin"),
    Chunk("X_2019_10K", 7, 0, "CONSOLIDATED STATEMENTS OF CASH FLOWS purchases of property"),
    Chunk("Y_2019_10K", 3, 0, "other company"),
)


class FakeEmbedder:
    model_name = "fake"

    def embed_query(self, text):
        return np.array([1.0, 0.5, 0.2, 0.1, 0.0], dtype=np.float32)


class FakeScorer:
    """Scores by chunk position: earlier chunks score higher; records what it saw."""

    def __init__(self):
        self.seen = []

    def score(self, qid, question, chunks):
        self.seen.append([c.id for c in chunks])
        return [10.0 - CHUNKS.index(c) for c in chunks]


def _env():
    index = Index(normalize(np.eye(5, dtype=np.float32)), CHUNKS)
    return recall_exp.make_env([], index, FakeEmbedder(), {}, {})


MASK_X = np.array([True, True, True, True, False])


def test_frozen_shape_keeps_chunk_order():
    units, ranked, texts = recall_exp.retrieve_units(_env(), recall_exp.Cfg(k=3), FakeScorer(), "q1", "What was revenue?", MASK_X)
    assert [c.id for c, _ in units] == ["X_2019_10K:1:0", "X_2019_10K:1:1", "X_2019_10K:2:0"]
    assert texts == [c.text for c, _ in units]
    assert all(c.doc_name == "X_2019_10K" for c, _ in ranked)  # the mask holds


def test_diversify_gives_distinct_pages():
    cfg = recall_exp.Cfg(k=3, select="diversify", per_page=1)
    units, _, _ = recall_exp.retrieve_units(_env(), cfg, FakeScorer(), "q1", "What was revenue?", MASK_X)
    assert [(c.page) for c, _ in units] == [1, 2, 7]


def test_route_adds_statement_pages_to_pool():
    env = _env()
    assert env.page_statement == {("X_2019_10K", 7): "cash_flow"}
    cfg = recall_exp.Cfg(k=2, depth=2, route=True, select="diversify")
    scorer = FakeScorer()
    _, ranked, _ = recall_exp.retrieve_units(env, cfg, scorer, "q1", "What is the FY2019 capex?", MASK_X)
    assert "X_2019_10K:7:0" in scorer.seen[0] and len(ranked) == 3


def test_pages_units_send_whole_pages():
    cfg = recall_exp.Cfg(k=1, select="pages")
    units, _, texts = recall_exp.retrieve_units(_env(), cfg, FakeScorer(), "q1", "What was revenue?", MASK_X)
    assert texts == ["revenue grew\nrevenue grew again"] and units[0][0].page == 1


def test_members_spec():
    assert recall_exp.members("a+b@2000", 0) == [("a", 0), ("b", 2000)]
    assert recall_exp.members("a", 500) == [("a", 500)]


def test_ensemble_zscores_members():
    class M:
        def __init__(self, vals):
            self.vals = vals

        def score(self, qid, q, chunks):
            return self.vals

    ens = recall_exp.Ensemble([M([1.0, 2.0, 3.0]), M([300.0, 100.0, 200.0])])
    out = ens.score("q", "t", list(CHUNKS[:3]))
    assert out[2] > out[1] and abs(sum(out)) < 1e-9
