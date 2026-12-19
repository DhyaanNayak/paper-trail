"""Recall strategies (rag/recall.py): page aggregation, page selection, diversification, neighbours, query routing."""

from __future__ import annotations

import pytest

from filings_analyst.rag import recall
from filings_analyst.rag.corpus import Chunk


def _h(doc, page, idx, score):
    return (Chunk(doc, page, idx, f"{doc}-{page}-{idx}"), score)


HITS = [_h("A", 1, 0, 0.9), _h("A", 1, 1, 0.8), _h("A", 2, 0, 0.7), _h("B", 5, 0, 0.6), _h("A", 2, 1, 0.5), _h("B", 6, 0, 0.1)]


def test_page_scores_max_sum_rrf():
    assert recall.page_scores(HITS, "max") == [(("A", 1), 0.9), (("A", 2), 0.7), (("B", 5), 0.6), (("B", 6), 0.1)]
    s = dict(recall.page_scores(HITS, "sum", m=2))
    assert s[("A", 1)] == pytest.approx(1.7) and s[("A", 2)] == pytest.approx(1.2)
    order = [p for p, _ in recall.page_scores(HITS, "rrf", rrf_k=0)]
    assert order[0] == ("A", 1)  # 1/1 + 1/2
    with pytest.raises(ValueError):
        recall.page_scores(HITS, "mean")


def test_page_scores_tie_keeps_first_appearance():
    hits = [_h("X", 3, 0, 0.5), _h("X", 1, 0, 0.5)]
    assert [p for p, _ in recall.page_scores(hits, "max")] == [("X", 3), ("X", 1)]


def test_select_by_page_one_chunk_per_page_in_page_order():
    out = recall.select_by_page(HITS, 3)
    assert [c.id for c, _ in out] == ["A:1:0", "A:2:0", "B:5:0"]
    out = recall.select_by_page(HITS, 10, page_order=[("B", 6), ("A", 2), ("Z", 9)], per_page=2)
    assert [c.id for c, _ in out] == ["B:6:0", "A:2:0", "A:2:1"]


def test_diversify_caps_per_page_and_refills():
    assert [c.id for c, _ in recall.diversify(HITS, 4, 1)] == ["A:1:0", "A:2:0", "B:5:0", "B:6:0"]
    # only 4 distinct pages: the 5th slot is refilled from skipped hits in order
    assert [c.id for c, _ in recall.diversify(HITS, 5, 1)][-1] == "A:1:1"
    assert recall.diversify(HITS, 6, 2) == HITS


def test_neighbour_pages():
    assert recall.neighbour_pages([("A", 0), ("A", 1), ("B", 5)]) == [("A", 2), ("B", 4), ("B", 6)]


def test_statements_for_routes_generic_vocabulary():
    assert recall.statements_for("What is the FY2019 capital expenditure for X?") == ["cash_flow"]
    assert recall.statements_for("What is X's FY2021 inventory turnover ratio using cost of goods sold?") == ["income", "balance"]
    assert recall.statements_for("Does the company have a female CEO?") == []
    assert recall.statements_for("Using the balance sheet, what was the quick ratio?") == ["balance"]


def test_statement_of_page_needs_title_near_top():
    assert recall.statement_of_page(["CONSOLIDATED STATEMENTS OF CASH FLOWS (in millions)", "..."]) == "cash_flow"
    assert recall.statement_of_page(["Consolidated Balance Sheets"]) == "balance"
    assert recall.statement_of_page(["x" * 500 + " see the consolidated statements of cash flows"]) is None


def test_decompose_adds_statement_and_metric_queries():
    subs = recall.decompose("What is the FY2019 capital expenditure for 3M? Answer in USD millions.")
    assert subs[0] == "consolidated statements of cash flows FY2019"
    assert "capital expenditure for 3M FY2019" in subs
    assert "does the company have a female ceo?" not in [s.lower() for s in recall.decompose("Does the company have a female CEO?")]


def test_fuse_rankings_rrf():
    assert recall.fuse_rankings([[1, 2, 3], [3, 2, 1]], k=1) == [1, 3, 2]  # 1 and 3 tie, smaller index first
    assert recall.fuse_rankings([[5], [5, 6]])[:1] == [5]


def test_sigmoid_is_stable():
    assert recall.sigmoid(0) == 0.5
    assert recall.sigmoid(-1000) == pytest.approx(0.0)
    assert recall.sigmoid(1000) == pytest.approx(1.0)


def test_pages_text_joins_in_idx_order():
    by_page = {("A", 1): [Chunk("A", 1, 1, "second"), Chunk("A", 1, 0, "first")]}
    assert recall.pages_text(by_page, [("A", 1), ("A", 9)]) == ["first\nsecond", ""]


def test_top_masked_respects_mask_and_ties_by_id():
    import numpy as np

    chunks = [Chunk("D", p, 0, "t") for p in range(4)]
    scores = np.array([0.5, 0.9, 0.9, 0.1])
    assert recall.top_masked(scores, np.array([True, True, True, False]), chunks, 2) == [1, 2]
    assert recall.top_masked(scores, np.array([True, False, False, True]), chunks, 5) == [0, 3]
    assert recall.top_masked(scores, np.zeros(4, bool), chunks, 2) == []


def test_initialisms_generic_and_collision_safe():
    names = {"JOHNSON_JOHNSON": ["Johnson & Johnson"], "GENERALMILLS": ["General Mills, Inc."], "GE": ["General Electric Co"],
             "BOEING": ["The Boeing Company"]}
    al = recall.initialisms(names, reserved=["GIS"])
    assert al["JnJ"] == "JOHNSON_JOHNSON" and al["JJ"] == "JOHNSON_JOHNSON"
    assert "GM" not in al or al["GM"] == "GENERALMILLS"
    assert "B" not in al  # one-word names give none
    assert "GE" in al and al["GE"] == "GE"
    assert recall.initialisms(names, reserved=["GM"]).get("GM") is None
    clash = recall.initialisms({"A": ["Alpha Beta"], "B": ["Alto Bank"]})
    assert "AB" not in clash
