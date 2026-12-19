"""Week 6 visual experiment: pure parts only (no GPU, no model weights, no data/)."""

import numpy as np
import pytest

from filings_analyst.visual import fusion, subset


def test_candidates_keep_gold_and_pool_and_fill_to_target():
    c = subset.build_candidates("q1", gold=[3], pool=[5, 7], n_pages=100, target=10)
    assert len(c) == 10 and c == sorted(c)
    assert {3, 5, 7} <= set(c)
    assert c == subset.build_candidates("q1", gold=[3], pool=[7, 5], n_pages=100, target=10)  # deterministic
    assert c != subset.build_candidates("q2", gold=[3], pool=[5, 7], n_pages=100, target=10)


def test_candidates_keep_all_gold_and_pool_past_target_and_cap_at_doc_size():
    assert subset.build_candidates("q", gold=[0, 1], pool=[2, 3, 4], n_pages=50, target=3) == [0, 1, 2, 3, 4]
    assert subset.build_candidates("q", gold=[0], pool=[], n_pages=4, target=40) == [0, 1, 2, 3]


def test_candidates_reject_out_of_range_pages():
    with pytest.raises(ValueError):
        subset.build_candidates("q", gold=[10], pool=[], n_pages=10)


def test_table_share():
    els = [(0, "table", "x" * 60), (0, "text", "y" * 40), (1, "text", "z" * 10), (2, "table", "")]
    s = subset.table_share(els)
    assert s[0] == pytest.approx(0.6) and s[1] == 0.0 and s[2] == 0.0
    assert subset.is_table_heavy(s[0]) and not subset.is_table_heavy(s[1])


def test_maxsim_sums_best_match_per_query_token():
    q = np.array([[1.0, 0.0], [0.0, 1.0]])
    page = np.array([[1.0, 0.0], [0.6, 0.8]])
    assert fusion.maxsim(q, page) == pytest.approx(1.0 + 0.8)
    with pytest.raises(ValueError):
        fusion.maxsim(q, np.ones((2, 3)))


def test_full_ranking_puts_primary_first_then_fallback():
    r = fusion.full_ranking({4: 2.0, 1: 5.0}, {2: 0.9, 3: 0.1, 4: 0.0}, candidates=[1, 2, 3, 4, 5])
    assert r == [1, 4, 2, 3, 5]  # 5 has no score anywhere: last


def test_rrf_and_blend():
    assert fusion.rrf([[1, 2, 3], [3, 2, 1]], k=60) == [1, 3, 2]  # 1 and 3 tie (broken by page) and beat the middle
    assert fusion.rrf([[1, 2], [1, 3]], k=60)[0] == 1
    text, vis = {1: 10.0, 2: 0.0, 3: 5.0}, {1: 0.0, 2: 1.0, 3: 0.9}
    assert fusion.blend(text, vis, 1.0, [1, 2, 3])[0] == 1
    assert fusion.blend(text, vis, 0.0, [1, 2, 3])[0] == 2
    assert fusion.blend(text, vis, 0.5, [1, 2, 3])[0] == 3
    with pytest.raises(ValueError):
        fusion.blend(text, vis, 1.5, [1])


def test_page_metrics_and_summary():
    m = fusion.page_metrics("D", gold=[2, 9], ranked=[2, 5, 9, 1])
    assert m["r1"] == 0.5 and m["r5"] == 1.0 and m["hit10"] == 1.0 and m["rr"] == 1.0
    s = fusion.summarize([m, fusion.page_metrics("D", gold=[7], ranked=[1, 7])])
    assert s["n"] == 2 and s["MRR"] == pytest.approx(0.75)
    assert fusion.summarize([]) == {"n": 0}
