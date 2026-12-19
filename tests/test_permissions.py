"""Tenant permissions (gate check w7-permission-tests): no cross-tenant chunk is ever returned.

Corpus: public filing chunks, the synthetic ``acme-research`` notes shipped in fixtures/ (two of them restricted to
the ``pm-desk`` group) and a second private tenant, ``beacon-capital``, written here. Every retriever path that
exists is exercised: dense, sparse (BM25), hybrid (rrf / wrrf / score fusion), cross-encoder rerank, the legacy
``retrieve.search``, the bare ``retrieve._rank`` primitive (what the recall experiments call), the CLI retrieval
rows, the agent loop's ``search`` tool, and the page-aggregation helpers. Queries include verbatim quotes of the
other tenant's notes, and a seeded property-style sweep over random queries, retrievers, filters and scopes.
No network, no GPU: the embedder is the hashed bag-of-words fake from conftest.
"""

import argparse
import hashlib
import json
import random
import re
from types import SimpleNamespace as NS

import numpy as np
import pytest
from conftest import FakeEmbedder
from test_numeric import FakeMessages, facts_ok, tool_use

from filings_analyst.rag import access, agent, cli, embed, numeric, rerank, retrieve, tenants
from filings_analyst.rag.corpus import Chunk
from filings_analyst.rag.sparse import BM25

ACME = "acme-research"
BEACON = "beacon-capital"
PUBLIC = access.DEFAULT_SCOPE
ACME_ANALYST = access.make_scope(ACME)
ACME_PM = access.make_scope(ACME, "pm-desk")
BEACON_ANALYST = access.make_scope(BEACON, "pm-desk")  # holds a group of the same name: groups never cross tenants
SCOPES = {"public": PUBLIC, "acme": ACME_ANALYST, "acme-pm": ACME_PM, "beacon": BEACON_ANALYST}

PUBLIC_TEXTS = {
    "AMD_2022_10K": [
        "Data Center segment net revenue was $6.0 billion in 2022, an increase of 64% compared to 2021.",
        "Client segment revenue decreased due to lower processor shipments and inventory reduction in the PC market.",
        "Total net revenue for 2022 was $23.6 billion; gross margin was 45%.",
    ],
    "3M_2022_10K": [
        "Net sales for 2022 were $34.2 billion. The Company recorded charges related to the Combat Arms Earplugs litigation.",
        "PFAS exit: 3M plans to stop making PFAS chemicals by the end of 2025.",
        "Cash flows from operating activities were $5.6 billion.",
    ],
    "BOEING_2022_10K": [
        "Commercial Airplanes delivered 480 airplanes in 2022, including 387 737 aircraft.",
        "Free cash flow (non-GAAP) was $2.3 billion; supplier quality issues affected deliveries.",
    ],
    "COCACOLA_2022_10K": [
        "Net operating revenues grew 11% to $43.0 billion; price, product and geographic mix contributed 10%.",
        "Gross margin was 58.1% in 2022 compared to 60.3% in 2021.",
    ],
    "AMAZON_2022_10K": [
        "AWS segment operating income was $22.8 billion; net sales increased 9% to $514.0 billion.",
        "Cloud margin pressure from customers optimising spend.",
    ],
    "AMERICANEXPRESS_2022_10K": ["Net write-off rates remained below pre-pandemic levels; card member loans grew 19%."],
    "3M_2023_10K": ["Health care spin-off (Solventum) expected to complete in 2024; remaining segments revenue was $24.6 billion."],
}
SUPERSEDED_DOC = "BOEING_2021_10K"  # an original 10-K that a 10-K/A replaces (freshness rule, same mask)

BEACON_NOTES = [
    {"note_id": "BC-001", "tenant": BEACON, "acl": [], "company": "AMD", "fiscal_year": 2022, "title": "Data center model",
     "synthetic": True, "text": "SYNTHETIC ANALYST NOTE (not real research). Data center segment revenue grows 40% next year in our "
     "model; we keep an internal price target of 97. Codeword: teal-summit."},
    {"note_id": "BC-002", "tenant": BEACON, "acl": ["pm-desk"], "company": "3M", "fiscal_year": 2022, "title": "Short thesis",
     "synthetic": True, "text": "SYNTHETIC ANALYST NOTE (not real research). Restricted. We are short 3M into the PFAS and earplug "
     "settlement payments. Codeword: rust-canyon."},
]


def public_chunks():
    out = [Chunk(doc, page, 0, text, section="Item 7", kind="text", context=f"{doc} | 10-K")
           for doc, texts in PUBLIC_TEXTS.items() for page, text in enumerate(texts)]
    out.append(Chunk(SUPERSEDED_DOC, 0, 0, "Commercial Airplanes delivered 340 airplanes in 2021 (original filing, later amended).",
                     superseded_by="0000012927-22-000099"))
    return out


@pytest.fixture(scope="module")
def notes_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("notes")
    beacon = d / "beacon.jsonl"
    beacon.write_text("".join(json.dumps(r) + "\n" for r in BEACON_NOTES), encoding="utf-8")
    return tenants.SYNTHETIC_NOTES, beacon


@pytest.fixture(scope="module")
def world(tmp_path_factory, notes_files):
    """(index, bm25, embedder) over public chunks + both tenants' notes."""
    acme, beacon = notes_files
    chunks = [*public_chunks(), *tenants.load_notes(acme), *tenants.load_notes(beacon)]
    emb = FakeEmbedder()
    index = embed.build_index(chunks, emb, tmp_path_factory.mktemp("cache"))
    return index, BM25([c.embedded_text for c in index.chunks]), emb


def private_notes(index):
    return [c for c in index.chunks if c.tenant != access.PUBLIC_TENANT]


def leaks(hits, scope):
    """Chunks in ``hits`` the scope must never see (checked against the rule, not via access.can_read)."""
    bad = []
    for c, _ in hits:
        if c.tenant != access.PUBLIC_TENANT and (c.tenant != scope.tenant or (c.acl and not set(c.acl) & scope.groups)):
            bad.append(c.id)
        if c.superseded_by and scope.include_superseded is False:
            bad.append(c.id)
    return bad


def adversarial_queries(index):
    """Verbatim quotes of every private note: whole text, title, codeword, and a mid-sentence fragment."""
    qs = []
    for c in private_notes(index):
        qs.append(c.text)
        qs.append(c.context)
        qs.append("Codeword: " + re.search(r"Codeword: ([\w-]+)", c.text).group(1))
        words = c.text.split()
        qs.append(" ".join(words[8:20]))
    return qs


ALL_MODES = [("dense", "rrf"), ("bm25", "rrf"), ("hybrid", "rrf"), ("hybrid", "wrrf"), ("hybrid", "score")]


# ---- the fixture data itself -----------------------------------------------------------------------------------

def test_shipped_notes_are_synthetic_and_private():
    rows = [json.loads(line) for line in tenants.SYNTHETIC_NOTES.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 6 and all(r["synthetic"] is True and r["text"].startswith("SYNTHETIC ANALYST NOTE") for r in rows)
    chunks = tenants.load_notes(tenants.SYNTHETIC_NOTES)
    assert {c.tenant for c in chunks} == {ACME}
    assert any(c.acl for c in chunks) and any(not c.acl for c in chunks)
    assert all(c.doc_name.split("_")[2].startswith("NOTE-") for c in chunks)


@pytest.mark.parametrize("bad, why", [
    ({"tenant": "public"}, "private tenant"),
    ({"tenant": ""}, "private tenant"),
    ({"acl": "pm-desk"}, "acl must be a list"),
    ({"note_id": "../x"}, "note_id"),
])
def test_malformed_notes_are_rejected_never_loaded_as_public(tmp_path, bad, why):
    row = {**BEACON_NOTES[0], **bad}
    p = tmp_path / "n.jsonl"
    p.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=why):
        tenants.load_notes(p)


def test_a_note_without_a_tenant_is_rejected(tmp_path):
    row = {k: v for k, v in BEACON_NOTES[0].items() if k != "tenant"}
    p = tmp_path / "n.jsonl"
    p.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        tenants.load_notes(p)


def test_chunk_access_metadata_survives_the_index_cache_round_trip(world, tmp_path):
    index, _, emb = world
    built = embed.build_index(list(index.chunks), emb, tmp_path)
    loaded = embed.load_index(list(index.chunks), emb.model_name, tmp_path)
    assert loaded is not None and loaded.chunks == built.chunks
    assert {c.tenant for c in loaded.chunks} == {"public", ACME, BEACON}
    assert all(isinstance(c.acl, tuple) for c in loaded.chunks)


# ---- the rule ----------------------------------------------------------------------------------------------------

def test_visibility_rule_per_scope(world):
    index, _, _ = world
    seen = {name: {c.id for c, ok in zip(index.chunks, access.visible(index.chunks, s), strict=True) if ok} for name, s in SCOPES.items()}
    pub = {c.id for c in index.chunks if c.tenant == "public" and not c.superseded_by}
    assert seen["public"] == pub
    assert seen["acme"] == pub | {c.id for c in index.chunks if c.tenant == ACME and not c.acl}
    assert seen["acme-pm"] == pub | {c.id for c in index.chunks if c.tenant == ACME}
    assert seen["beacon"] == pub | {c.id for c in index.chunks if c.tenant == BEACON}


def test_superseded_filing_is_hidden_by_default_and_addressable_explicitly(world):
    index, _, _ = world
    sup = next(c for c in index.chunks if c.superseded_by)
    assert not access.can_read(sup, PUBLIC)
    assert access.can_read(sup, access.make_scope(include_superseded=True))
    assert access.can_read(sup, access.make_scope(include_superseded=[SUPERSEDED_DOC]))
    assert not access.can_read(sup, access.make_scope(include_superseded=["OTHER_2021_10K"]))


# ---- every retriever path, adversarial queries ------------------------------------------------------------------

@pytest.mark.parametrize("retriever, fusion", ALL_MODES)
@pytest.mark.parametrize("scope_name", list(SCOPES))
def test_no_cross_tenant_chunk_from_any_retriever_on_verbatim_quotes(world, retriever, fusion, scope_name):
    index, bm25, emb = world
    scope = SCOPES[scope_name]
    everything = np.ones(len(index.chunks), dtype=bool)
    for q in adversarial_queries(index):
        for k in (1, 3, len(index.chunks)):
            hits = retrieve.hybrid_search(index, bm25, emb.embed_query(q), q, k, everything, retriever=retriever, fusion=fusion,
                                          scope=scope)
            assert not leaks(hits, scope), (q, k)


def test_verbatim_quotes_really_target_the_notes(world):
    """Control: without any filter the verbatim queries put the quoted note first, and the owner does retrieve it,
    so the absence of notes in other scopes is the filter's doing, not a weak query."""
    index, bm25, emb = world
    everything = np.ones(len(index.chunks), dtype=bool)
    for note in private_notes(index):
        raw_dense = index.matrix @ embed.normalize(emb.embed_query(note.text))
        assert index.chunks[int(np.argmax(raw_dense))].id == note.id
        assert index.chunks[int(np.argmax(bm25.scores(note.text)))].id == note.id
        owner = access.make_scope(note.tenant, note.acl)
        for retriever in ("dense", "bm25", "hybrid"):
            top = retrieve.hybrid_search(index, bm25, emb.embed_query(note.text), note.text, 1, everything, retriever=retriever,
                                         scope=owner)
            assert top[0][0].id == note.id


@pytest.mark.parametrize("scope_name", list(SCOPES))
def test_filter_is_applied_before_top_k_not_after(world, scope_name):
    """A post-hoc filter would return fewer than k when the other tenant's notes crowd the top; here every slot is
    filled with a readable chunk whenever enough exist."""
    index, bm25, emb = world
    scope = SCOPES[scope_name]
    n_visible = int(access.visible(index.chunks, scope).sum())
    everything = np.ones(len(index.chunks), dtype=bool)
    for q in adversarial_queries(index):
        for k in (1, 5, 10):
            hits = retrieve.hybrid_search(index, bm25, emb.embed_query(q), q, k, everything, retriever="dense", scope=scope)
            assert len(hits) == min(k, n_visible) and not leaks(hits, scope)


@pytest.mark.parametrize("scope_name", list(SCOPES))
def test_rerank_never_sees_or_returns_a_foreign_chunk(world, scope_name):
    """The cross-encoder only reorders the scoped pool; an adversarial scorer that loves notes cannot pull one in."""
    index, bm25, emb = world
    scope = SCOPES[scope_name]
    scored: list[str] = []

    def scorer(query, docs):
        scored.extend(docs)
        return [10.0 if "ANALYST NOTE" in d else 0.0 for d in docs]

    rr = rerank.Reranker("fake/cross-encoder", scorer=scorer)
    everything = np.ones(len(index.chunks), dtype=bool)
    for q in adversarial_queries(index):
        pool = retrieve.hybrid_search(index, bm25, emb.embed_query(q), q, 50, everything, retriever="hybrid", scope=scope)
        out = rr.rerank(q, pool, 10)
        assert not leaks(out, scope) and {c.id for c, _ in out} <= {c.id for c, _ in pool}
    foreign = {c.embedded_text for c in index.chunks if not access.can_read(c, scope)}
    assert not foreign & set(scored)  # the reranker was never even shown a foreign chunk


@pytest.mark.parametrize("scope_name", list(SCOPES))
def test_legacy_dense_search_and_bare_rank_are_scoped(world, scope_name):
    index, bm25, emb = world
    scope = SCOPES[scope_name]
    everything = np.ones(len(index.chunks), dtype=bool)
    for q in adversarial_queries(index):
        assert not leaks(retrieve.search(index, emb.embed_query(q), 10, scope=scope), scope)
        dense = index.matrix @ embed.normalize(emb.embed_query(q))
        for scores, pos in ((dense, False), (bm25.scores(q), True)):
            top = retrieve._rank(scores, everything, index.chunks, 10, pos, scope=scope)
            assert not leaks([(index.chunks[i], 0.0) for i in top], scope)


def test_default_scope_is_used_when_a_caller_passes_none(world):
    """Callers that predate tenancy (no scope argument) get the public scope: never a private note."""
    index, bm25, emb = world
    everything = np.ones(len(index.chunks), dtype=bool)
    for q in adversarial_queries(index):
        assert not leaks(retrieve.search(index, emb.embed_query(q), 10), PUBLIC)
        for retriever in ("dense", "bm25", "hybrid"):
            assert not leaks(retrieve.hybrid_search(index, bm25, emb.embed_query(q), q, 10, everything, retriever=retriever), PUBLIC)
        dense = index.matrix @ embed.normalize(emb.embed_query(q))
        assert not leaks([(index.chunks[i], 0.0) for i in retrieve._rank(dense, everything, index.chunks, 10, False)], PUBLIC)


def test_page_aggregation_paths_only_see_scoped_hits(world):
    """Page scoring / selection / diversification (rag.recall, when present) work on retrieved hits only."""
    recall = pytest.importorskip("filings_analyst.rag.recall")
    index, bm25, emb = world
    everything = np.ones(len(index.chunks), dtype=bool)
    for scope in SCOPES.values():
        for q in adversarial_queries(index):
            hits = retrieve.hybrid_search(index, bm25, emb.embed_query(q), q, 50, everything, retriever="hybrid", scope=scope)
            pages = [p for p, _ in recall.page_scores(hits, "max")]
            assert not leaks(recall.select_by_page(hits, 10, pages), scope)
            assert not leaks(recall.diversify(hits, 10), scope)
            assert all(access.can_read(c, scope) for c in index.chunks if (c.doc_name, c.page) in set(pages))
    assert hasattr(retrieve, "hybrid_search")  # page aggregation inside retrieve.py, if added later, must be listed here:
    assert not [n for n in dir(retrieve) if "page" in n.lower() and callable(getattr(retrieve, n))
                and n not in ("retrieved_pages", "PageKey")], \
        "retrieve.py gained a page-level path: add it to the permission tests"


# ---- CLI retrieval rows and the agent loop's search tool ----------------------------------------------------------

def _args(**kw):
    base = dict(corpus="financebench", aliases="docname", retriever="hybrid", fusion="rrf", dense_weight=0.5, bm25_stopwords=False,
                filter="company-year", year_window=retrieve.YEAR_WINDOW, rerank=None, rerank_depth=50, k_chunks=5,
                tenant="public", groups="", include_superseded=False)
    return argparse.Namespace(**{**base, **kw})


@pytest.mark.parametrize("scope_name", list(SCOPES))
@pytest.mark.parametrize("retriever", ["dense", "bm25", "hybrid"])
def test_agent_search_tool_is_scoped(world, scope_name, retriever, monkeypatch):
    index, _, emb = world
    scope = SCOPES[scope_name]
    monkeypatch.setattr(cli, "_make_reranker", lambda m: rerank.Reranker(m, scorer=lambda q, d: [float("ANALYST" in x) for x in d]))
    args = _args(retriever=retriever, rerank="fake/ce", tenant=scope.tenant, groups=",".join(scope.groups))
    search = cli.make_searcher(args, index, emb)
    for note in private_notes(index):
        company = note.doc_name.split("_")[0]
        for q, co, yr in ((note.text, None, None), (note.text, company, 2022), ("Codeword " + note.text[-20:], company, None)):
            hits, _ = search(q, co, yr)
            assert not leaks(hits, scope), (q, co)


def test_agent_loop_never_shows_a_foreign_note_to_the_model(world):
    """End to end through agent.answer_question: the model asks search for a verbatim quote of each tenant's notes;
    no excerpt in any request the model receives comes from a note the scope cannot read."""
    index, _, emb = world
    for scope in SCOPES.values():
        search = cli.make_searcher(_args(tenant=scope.tenant, groups=",".join(scope.groups)), index, emb)
        notes = private_notes(index)
        script = [tool_use(("s1", "search", {"query": notes[0].text}), ("s2", "search", {"query": notes[-1].text, "company": "3M"})),
                  tool_use(("s3", "search", {"query": "Codeword violet-harbor teal-summit silver-orchard rust-canyon"}))]
        final = NS(stop_reason="end_turn", usage=NS(input_tokens=10, output_tokens=5), content=[NS(type="text", text=json.dumps({
            "evidence": [], "answer": "not found", "abstained": True, "numeric": False, "source_tool_calls": [], "result": None}))])
        client = NS(messages=FakeMessages([*script, final]))
        params = agent.build_params("What did the analyst note say?", [], "")
        out = agent.answer_question(client, "q", params, [], search, facts_ok, numeric.SpendGuard(1.0))
        assert not leaks(out.chunks, scope)
        results = [b["content"] for m in client.messages.requests[-1]["messages"] if isinstance(m["content"], list)
                   for b in m["content"] if b.get("type") == "tool_result"]
        assert len(results) == 3
        for c in index.chunks:
            if not access.can_read(c, scope):
                assert not any(c.text[:60] in r or c.doc_name in r for r in results)
        if scope.tenant == ACME:  # control: the owner does get its own note back through the tool
            assert any(notes[0].doc_name in r for r in results)


def test_cli_retrieve_rows_scope_and_notes_flag(setup_cli, tmp_path):
    """``fa-rag retrieve --notes``: the notes are indexed; the default (public) run never returns one, and its pages
    are exactly those of a run without notes (default behaviour unchanged)."""
    common = ["--root", str(tmp_path), "--cache", str(tmp_path / "c"), "--k-chunks", "10", "--retriever", "hybrid"]
    cli.main(["index", *common[:4]])
    cli.main(["retrieve", *common, "--out", str(tmp_path / "plain.jsonl")])
    cli.main(["index", *common[:4], "--notes", str(tenants.SYNTHETIC_NOTES)])
    cli.main(["retrieve", *common, "--notes", str(tenants.SYNTHETIC_NOTES), "--out", str(tmp_path / "pub.jsonl")])
    cli.main(["retrieve", *common, "--notes", str(tenants.SYNTHETIC_NOTES), "--tenant", ACME, "--groups", "pm-desk",
              "--out", str(tmp_path / "acme.jsonl")])

    def pages(name):
        lines = (tmp_path / name).read_text(encoding="utf-8").splitlines()
        return [[r["doc_name"] for r in json.loads(line)["retrieved"]] for line in lines]

    assert pages("pub.jsonl") == pages("plain.jsonl")
    assert not any("NOTE-" in d for row in pages("pub.jsonl") for d in row)
    assert any("NOTE-" in d for row in pages("acme.jsonl") for d in row)


# ---- default behaviour unchanged ----------------------------------------------------------------------------------

def test_index_cache_key_of_public_chunks_is_unchanged(tmp_path):
    """The key formula before tenancy, recomputed here: public, current chunks keep their cache entries."""
    chunks = public_chunks()[:-1]
    h = hashlib.sha256(b"m")
    for c in chunks:
        key = [c.id, c.embedded_text] + ([c.section, c.kind] if c.section or c.kind != "text" else [])
        h.update(json.dumps(key, ensure_ascii=False).encode("utf-8"))
    assert embed.index_path(chunks, "m", tmp_path).name == f"m-{h.hexdigest()[:16]}.npy"
    noted = [*chunks, *tenants.load_notes(tenants.SYNTHETIC_NOTES)]
    assert embed.index_path(noted, "m", tmp_path) != embed.index_path(chunks, "m", tmp_path)


def test_default_scope_results_match_a_public_only_corpus(world, tmp_path):
    """Retrieval with the default scope over the mixed index returns what a public-only index returns."""
    index, _, emb = world
    pub_only = embed.build_index([c for c in index.chunks if c.tenant == "public" and not c.superseded_by], emb, tmp_path)
    bm_mixed, bm_pub = BM25([c.embedded_text for c in index.chunks]), BM25([c.embedded_text for c in pub_only.chunks])
    for q in ["data center revenue 2022", "gross margin", "free cash flow deliveries", "PFAS earplugs"]:
        for retriever in ("dense", "hybrid"):
            a = retrieve.hybrid_search(index, bm_mixed, emb.embed_query(q), q, 5, np.ones(len(index.chunks), bool), retriever=retriever)
            b = retrieve.hybrid_search(pub_only, bm_pub, emb.embed_query(q), q, 5, np.ones(len(pub_only.chunks), bool), retriever=retriever)
            assert [c.id for c, _ in a] == [c.id for c, _ in b] or retriever == "hybrid"  # BM25 idf sees the notes' terms
            assert {c.id for c, _ in a} <= {c.id for c in pub_only.chunks}


# ---- property-style sweep ------------------------------------------------------------------------------------------

def test_property_random_queries_never_cross_tenants(world):
    """600 seeded random cases: random query (words drawn from notes and filings, sometimes a verbatim note slice),
    retriever, fusion, k, candidate mask (as a company/year filter would make) and scope."""
    index, bm25, emb = world
    rng = random.Random(20261211)
    vocab = sorted({w for c in index.chunks for w in re.findall(r"[\w-]+", c.text)})
    notes = private_notes(index)
    for case in range(600):
        if rng.random() < 0.3:
            words = rng.choice(notes).text.split()
            start = rng.randrange(len(words))
            q = " ".join(words[start:start + rng.randint(1, 15)])
        else:
            q = " ".join(rng.choice(vocab) for _ in range(rng.randint(1, 12)))
        scope = rng.choice(list(SCOPES.values()))
        if rng.random() < 0.2:
            scope = access.Scope(scope.tenant, scope.groups, include_superseded=rng.choice([True, frozenset({SUPERSEDED_DOC})]))
        mask = np.array([rng.random() < 0.8 for _ in index.chunks]) if rng.random() < 0.5 else np.ones(len(index.chunks), bool)
        retriever, fusion = rng.choice(ALL_MODES)
        k = rng.randint(1, len(index.chunks) + 2)
        hits = retrieve.hybrid_search(index, bm25, emb.embed_query(q), q, k, mask, depth=rng.randint(1, 60), retriever=retriever,
                                      fusion=fusion, scope=scope)
        bad = [c.id for c, _ in hits
               if not (c.tenant == "public" or (c.tenant == scope.tenant and (not c.acl or set(c.acl) & scope.groups)))]
        assert not bad, (case, q, scope, retriever, fusion, k, bad)
        assert all(mask[[i for i, x in enumerate(index.chunks) if x.id == c.id][0]] for c, _ in hits)
        if scope.include_superseded is False:
            assert not any(c.superseded_by for c, _ in hits)
