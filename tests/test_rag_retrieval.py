import json

import numpy as np
import pytest

from filings_analyst.rag import query, retrieve
from filings_analyst.rag.corpus import Chunk
from filings_analyst.rag.embed import Index, normalize
from filings_analyst.rag.sparse import BM25

DOCS = ["3M_2018_10K", "3M_2022_10K", "AMERICANEXPRESS_2022_10K", "JOHNSON_JOHNSON_2022_10K", "Pfizer_2023Q2_10Q"]
ALIASES = query.company_aliases(DOCS)


def test_doc_year_and_key():
    assert query.doc_year("3M_2018_10K") == 2018
    assert query.doc_year("Pfizer_2023Q2_10Q") == 2023
    assert query.company_key("JOHNSON_JOHNSON_2022_10K") == "JOHNSON_JOHNSON"
    assert query.company_key("Pfizer_2023Q2_10Q") == "PFIZER"


def test_parse_companies_and_years():
    p = query.parse("How did American Express and 3M do in FY2022 vs FY21, or 1999?", ALIASES)
    assert p.companies == ("3M", "AMERICANEXPRESS")
    assert p.years == (1999, 2021, 2022)
    assert query.parse("Johnson & Johnson FY 22", ALIASES) == query.ParsedQuery(("JOHNSON_JOHNSON",), (2022,))
    aliases = query.company_aliases(["COCACOLA_2021_10K", "JPMORGAN_2022_10K"])
    assert query.parse("Coca-Cola and JP Morgan", aliases).companies == ("COCACOLA", "JPMORGAN")


def test_parse_no_nicknames():
    assert query.parse("What did JnJ and Amex report?", ALIASES).companies == ()


def test_parse_word_boundary_and_no_match():
    assert query.parse("What is the 3Mx margin? Version 12345", ALIASES) == query.ParsedQuery((), ())


@pytest.mark.parametrize("text", ["It raised $3M last year", "revenue of 1.3M units", "about 3 million in sales", "a 3M million"])
def test_amounts_are_not_company_names(text):
    assert query.parse(text, ALIASES).companies == ()


def test_company_name_still_matches_next_to_numbers():
    assert query.parse("3M's FY2018 capex", ALIASES).companies == ("3M",)


def test_single_word_needs_capital():
    al = query.company_aliases(["BLOCK_2020_10K", "AMD_2022_10K"])
    assert query.parse("a building block of growth", al).companies == ()
    assert query.parse("Block reported revenue", al).companies == ("BLOCK",)
    assert query.parse("AMD segment sales", al).companies == ("AMD",)


@pytest.mark.parametrize("text,years", [
    ("2000 shares were issued", ()), ("a $2050 award", ()), ("12,2019 units", ()), ("up 2019%", ()),
    ("revenue in 2019", (2019,)), ("FY22 results", (2022,)), ("FY 2021 and FY2023", (2021, 2023)), ("in 2045", ()),
])
def test_parse_years(text, years):
    assert query.parse(text, ALIASES).years == years


def _index():
    chunks = [Chunk(d, 0, 0, f"revenue {d}") for d in DOCS[:3]]
    m = normalize(np.eye(3, dtype=np.float32))
    return Index(m, tuple(chunks))


def test_allowed_mask_modes():
    chunks = _index().chunks
    p = query.ParsedQuery(("3M",), (2022,))
    assert retrieve.allowed_mask(chunks, p, "none").all()
    assert retrieve.allowed_mask(chunks, p, "company").tolist() == [True, True, False]
    assert retrieve.allowed_mask(chunks, p, "company-year").tolist() == [False, True, False]
    # window: 2017 asked -> filings named 2017 or 2018 by default; (0,) excludes 2018
    p17 = query.ParsedQuery(("3M",), (2017,))
    assert retrieve.allowed_mask(chunks, p17, "company-year").tolist() == [True, False, False]
    assert retrieve.allowed_mask(chunks, p17, "company-year", (0,)).tolist() == [True, True, False]  # no 2017 doc: company fallback
    assert retrieve.allowed_mask(chunks, query.ParsedQuery(("3M",), (2021,)), "company-year", (-1, 0, 1)).tolist() == [False, True, False]
    # no matching year -> company mask; no company -> everything
    assert retrieve.allowed_mask(chunks, query.ParsedQuery(("3M",), (2030,)), "company-year").tolist() == [True, True, False]
    assert retrieve.allowed_mask(chunks, query.ParsedQuery((), (2022,)), "company-year").all()


def test_rrf_ties_by_index():
    assert retrieve.rrf([[2, 1], [1, 2]]) == [1, 2]
    assert retrieve.rrf([[5], [3]]) == [3, 5]


def test_bm25_ranks_matching_text():
    bm = BM25(["net sales rose", "capital expenditure 1846 million", "other"])
    s = bm.scores("capital expenditure 1846")
    assert s.argmax() == 1 and s[2] == 0


def test_dense_all_true_mask_equals_search():
    idx = _index()
    q = np.array([1.0, 0.5, 0.0], dtype=np.float32)
    got = retrieve.hybrid_search(idx, None, q, "x", 2, np.ones(3, dtype=bool), retriever="dense")
    assert got == retrieve.search(idx, q, 2)


def test_mask_applies_before_topk_and_bm25_needs_index():
    idx = _index()
    q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    mask = np.array([False, True, True])
    assert [c.doc_name for c, _ in retrieve.hybrid_search(idx, None, q, "x", 1, mask)] != ["3M_2018_10K"]
    bm = BM25([c.text for c in idx.chunks])
    hits = retrieve.hybrid_search(idx, bm, q, "revenue", 3, mask, retriever="hybrid")
    assert {c.doc_name for c, _ in hits} == {"3M_2022_10K", "AMERICANEXPRESS_2022_10K"}
    with pytest.raises(ValueError):
        retrieve.hybrid_search(idx, None, q, "revenue", 1, mask, retriever="bm25")


def test_rrf_known_rankings_and_k():
    # chunk 1 is ranked 2nd and 1st, chunk 0 is 1st and 3rd; 3 (2nd, second list) beats 2 (3rd, first list)
    assert retrieve.rrf([[0, 1, 2], [1, 3, 0]], k=60) == [1, 0, 3, 2]
    assert retrieve.rrf([[0], [1]], k=1) == [0, 1]


def test_bm25_never_returns_zero_score_chunk():
    idx = _index()
    bm = BM25([c.text for c in idx.chunks])
    hits = retrieve.hybrid_search(idx, bm, np.zeros(3, dtype=np.float32), "2018", 3, np.ones(3, dtype=bool), retriever="bm25")
    assert len(hits) == 1 and all(s > 0 for _, s in hits)
    assert retrieve.hybrid_search(idx, bm, np.zeros(3, dtype=np.float32), "zzz", 3, np.ones(3, dtype=bool), retriever="bm25") == []


def test_dense_all_true_equals_search_with_ties_and_k_below_n():
    chunks = tuple(Chunk(f"D{i}_2020_10K", 0, 0, "t") for i in range(6))
    idx = Index(normalize(np.ones((6, 4), dtype=np.float32)), chunks)  # every score tied
    q = np.ones(4, dtype=np.float32)
    got = retrieve.hybrid_search(idx, None, q, "x", 3, np.ones(6, dtype=bool), retriever="dense")
    assert got == retrieve.search(idx, q, 3)


def test_hybrid_year_window_fallback():
    idx = _index()
    bm = BM25([c.text for c in idx.chunks])
    pq = query.ParsedQuery(("3M",), (2030,))  # no 3M doc in window -> company mask
    mask = retrieve.allowed_mask(idx.chunks, pq, "company-year")
    hits = retrieve.hybrid_search(idx, bm, np.array([1.0, 1.0, 1.0], dtype=np.float32), "revenue", 5, mask, retriever="hybrid")
    assert {c.doc_name for c, _ in hits} == {"3M_2018_10K", "3M_2022_10K"}


def test_retrieval_ignores_gold_fields(tmp_path):
    import argparse
    from types import SimpleNamespace as NS

    from filings_analyst.rag import cli

    idx = _index()
    emb = NS(embed_query=lambda t: np.array([1.0, 0.2, 0.1], dtype=np.float32))
    args = argparse.Namespace(retriever="hybrid", filter="company-year", k_chunks=3, year_window=(0, 1),
                              fusion="rrf", dense_weight=0.5, bm25_stopwords=False)

    def run(doc_name, company, evidence):
        q = NS(id="q", question="3M revenue in FY2022", doc_name=doc_name, company=company, evidence=evidence)
        rows, _ = cli._retrieve_rows(args, [q], idx, emb)
        return [(c.id, s) for c, s in rows[0][1]]

    a = run("3M_2022_10K", "3M", ())
    assert a and a == run("AMERICANEXPRESS_2022_10K", "American Express", (NS(doc_name="X", page=9),))


def test_retrieve_ks_uses_top_k_chunks_and_split(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    from filings_analyst.eval import split as split_mod
    from filings_analyst.rag import cli

    idx = _index()
    emb = NS(embed_query=lambda t: np.array([1.0, 0.2, 0.1], dtype=np.float32))
    qs = [
        NS(id="q1", question="3M revenue in FY2022", doc_name="3M_2022_10K", question_type="t",
           gold_pages=frozenset({(c.doc_name, c.page) for c in idx.chunks[:1]})),
        NS(id="q2", question="3M revenue in FY2022", doc_name="3M_2022_10K", question_type="t", gold_pages=frozenset({("none", 0)})),
    ]
    split_file = tmp_path / "split.json"
    split_file.write_text('{"seed":1,"stratify":"question_type","dev":["q1"],"test":["q2"]}', encoding="utf-8")
    monkeypatch.setattr(split_mod, "DEFAULT_PATH", split_file)
    monkeypatch.setattr(cli, "load_questions", lambda root: qs)
    monkeypatch.setattr(cli, "_load_cached_index", lambda a, q: (idx, emb))
    out, rep = tmp_path / "p.jsonl", tmp_path / "r.json"
    argv = ["retrieve", "--out", str(out), "--filter", "none", "--ks", "1,3", "--report", str(rep)]
    cli.main(argv + ["--split", "dev"])
    r = json.loads(rep.read_text(encoding="utf-8"))
    assert r["n"] == 1 and set(r["recall"]) == {"1", "3"} and r["recall"]["3"] >= r["recall"]["1"]
    cli.main(argv + ["--split", "test"])
    r = json.loads(rep.read_text(encoding="utf-8"))
    assert r["n"] == 1 and r["recall"] == {"1": 0.0, "3": 0.0} and r["gold_not_in_top_3"] == 1
    assert r["no_company_share"] == 0.0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 1


def test_ks_parser():
    import argparse

    from filings_analyst.rag import cli

    assert cli._ks("100,10,50,10") == (10, 50, 100)
    with pytest.raises(argparse.ArgumentTypeError):
        cli._ks("0,5")


def test_stopwords_strip_query_only():
    texts = ["what is the revenue", "the of is what"]
    bm = BM25(texts)
    assert bm.scores("what is the of")[1] > 0  # default: unchanged
    assert not bm.scores("what is the of", strip_stopwords=True).any()  # query side stripped
    assert bm.scores("the revenue", strip_stopwords=True).tolist() == bm.scores("revenue").tolist()
    assert bm.n == 2 and "what" in bm._terms  # document side keeps stopwords


def _fusion_fixture():
    chunks = [Chunk("D", p, 0, f"t{p}") for p in range(4)]
    m = normalize(np.array([[1, 0], [0.9, 0.4], [0.2, 1], [0, 1]], dtype=np.float32))
    return Index(m, tuple(chunks)), BM25(["alpha", "beta", "alpha alpha beta", "gamma"])


def test_wrrf_half_weight_orders_like_rrf():
    idx, bm = _fusion_fixture()
    q, ones = np.array([1.0, 0.1], dtype=np.float32), np.ones(4, dtype=bool)
    kw = dict(retriever="hybrid", depth=4)
    a = retrieve.hybrid_search(idx, bm, q, "alpha beta", 4, ones, **kw)
    b = retrieve.hybrid_search(idx, bm, q, "alpha beta", 4, ones, fusion="wrrf", dense_weight=0.5, **kw)
    assert [c.id for c, _ in a] == [c.id for c, _ in b]
    d = retrieve.hybrid_search(idx, bm, q, "alpha beta", 1, ones, fusion="wrrf", dense_weight=1.0, **kw)
    assert d[0][0] is idx.chunks[0]  # all weight on dense = dense order


def test_minmax_normalisation_and_constant_case():
    s = np.array([2.0, 4.0, 6.0, 0.0])
    assert retrieve._minmax(s, [0, 1, 2]) == {0: 0.0, 1: 0.5, 2: 1.0}
    assert retrieve._minmax(np.array([3.0, 3.0]), [0, 1]) == {0: 1.0, 1: 1.0}
    assert retrieve._minmax(s, []) == {}


def test_score_fusion_weights_and_scores_in_unit_range():
    idx, bm = _fusion_fixture()
    q, ones = np.array([1.0, 0.1], dtype=np.float32), np.ones(4, dtype=bool)
    hits = retrieve.hybrid_search(idx, bm, q, "alpha", 4, ones, retriever="hybrid", fusion="score", dense_weight=0.0)
    # sparse only: best bm25 first
    assert hits[0][0] is idx.chunks[int(bm.scores('alpha').argmax())] and all(0.0 <= s <= 1.0 for _, s in hits)
    hits = retrieve.hybrid_search(idx, bm, q, "alpha", 4, ones, retriever="hybrid", fusion="score", dense_weight=1.0)
    assert hits[0][0] is idx.chunks[0]


def test_hybrid_depth_at_least_k():
    chunks = tuple(Chunk("D", p, 0, "word") for p in range(60))
    idx = Index(normalize(np.eye(60, dtype=np.float32)), chunks)
    bm = BM25(["word"] * 60)
    hits = retrieve.hybrid_search(idx, bm, np.ones(60, dtype=np.float32), "word", 60, np.ones(60, dtype=bool), retriever="hybrid")
    assert len(hits) == 60  # default depth 50 would cap at 50
