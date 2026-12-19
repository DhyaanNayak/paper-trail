"""Embedding-model selection: prefixes, cache-key separation, the --embed-model flag. Fake model, no downloads."""

from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np

from filings_analyst.rag import cli, corpus, embed


def _fake(calls):
    return NS(
        passage_embed=lambda t: calls.append(("passage", list(t))) or iter([np.ones(3)] * len(t)),
        query_embed=lambda t: calls.append(("query", t)) or iter([np.ones(3)]),
    )


def test_prefixes_applied_for_nomic_not_for_default():
    calls = []
    e = embed.FastEmbedder("nomic-ai/nomic-embed-text-v1.5")
    e._model = _fake(calls)
    e.embed_documents(["a"])
    e.embed_query("q")
    assert calls == [("passage", ["search_document: a"]), ("query", "search_query: q")]
    calls.clear()
    d = embed.FastEmbedder()
    assert d.model_name == embed.MODEL_NAME
    d._model = _fake(calls)
    d.embed_documents(["a"])
    d.embed_query("q")
    assert calls == [("passage", ["a"]), ("query", "q")]


def test_bge_query_instruction_only_on_queries():
    calls = []
    e = embed.FastEmbedder("snowflake/snowflake-arctic-embed-m")
    e._model = _fake(calls)
    e.embed_documents(["a"])
    e.embed_query("q")
    assert calls == [("passage", ["a"]), ("query", embed.PREFIXES[e.model_name][0] + "q")]


def test_index_path_separates_models(tmp_path):
    chunks = [corpus.Chunk("d", 0, 0, "text")]
    a = embed.index_path(chunks, "BAAI/bge-small-en-v1.5", tmp_path)
    b = embed.index_path(chunks, "snowflake/snowflake-arctic-embed-m", tmp_path)
    assert a != b


def test_embed_model_flag_threads_to_embedder(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(cli, "load_questions", lambda root: [])
    monkeypatch.setattr(cli.corpus_build, "build_chunks", lambda *a, **k: [])
    monkeypatch.setattr(cli, "_make_embedder", lambda name: seen.append(name) or NS(model_name=name))
    monkeypatch.setattr(cli.embed, "build_index", lambda *a, **k: None)
    for argv, want in ((["index", "--cache", str(tmp_path)], embed.MODEL_NAME),
                       (["index", "--cache", str(tmp_path), "--embed-model", "x/y"], "x/y")):
        cli.main(argv)
        assert seen[-1] == want
