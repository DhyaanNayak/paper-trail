import hashlib
import json

import numpy as np
import pytest
from conftest import FakeEmbedder

from filings_analyst.rag import chunking, cli, corpus_build, embed, parse
from filings_analyst.rag.corpus import Chunk, chunk_pages
from filings_analyst.rag.parse import Element

E = Element


def els():
    return [
        E(0, "heading", 1, "Item 7. Management's Discussion"),
        E(0, "text", None, "Intro text."),
        E(0, "heading", 2, "Results of Operations"),
        E(0, "caption", None, "Table 1: Net sales"),
        E(0, "text", None, "(Dollars in millions)"),
        E(0, "table", None, "| a | b |\n|---|---|\n| 1 | 2 |"),
        E(1, "text", None, "Next page."),
    ]


def test_section_path_and_pages():
    chunks = chunking.chunk_elements("d", els(), "section")
    assert {c.page for c in chunks} == {0, 1}
    assert all(c.kind == "text" and c.context == "" for c in chunks)
    p0 = " ".join(c.text for c in chunks if c.page == 0)
    assert "a b 1 2" in p0 and "---" not in p0 and "Results of Operations" in p0
    assert [c.section for c in chunks if "Intro text." in c.text] == ["Item 7 > Management's Discussion"]
    assert chunks[-1].section == "Item 7 > Results of Operations"
    assert chunking.parse_heading("ITEM 1A. Risk Factors") == ("Item 1A", "Risk Factors")
    assert chunking.parse_heading("Overview") == (None, "Overview")
    assert chunking.chunk_elements("d", [E(0, "text", None, "x")], "section")[0].section == ""


def test_tables_variant_adds_whole_table_chunk_with_caption_and_units():
    section = chunking.chunk_elements("d", els(), "section")
    tables = chunking.chunk_elements("d", els(), "tables")
    assert [c.section for c in tables if c.kind == "text"] == [c.section for c in section][: len([c for c in tables if c.kind == "text"])]
    (t,) = [c for c in tables if c.kind == "table"]
    assert t.text == "Table 1: Net sales\n(Dollars in millions)\n| a | b |\n|---|---|\n| 1 | 2 |"
    assert t.section == "Item 7 > Results of Operations"
    ids = [c.id for c in tables]
    assert len(ids) == len(set(ids))


def test_tables_and_template_drop_flowed_table_text():
    for variant in ("tables", "template"):
        text = " ".join(c.text for c in chunking.chunk_elements("d", els(), variant) if c.kind == "text")
        assert "a b 1 2" not in text and "Results of Operations" in text
    assert "a b 1 2" in " ".join(c.text for c in chunking.chunk_elements("d", els(), "section"))


def test_template_meta_names_every_doc_type():
    assert chunking.template_meta("3M", 2018, "10k") == "3M | FY2018 | 10-K"
    assert chunking.template_meta("X", 2020, "Earnings") == "X | FY2020 | earnings release"
    with pytest.raises(KeyError):
        chunking.template_meta("X", 2020, "10-Z")


def test_big_table_split_repeats_header_and_stays_on_page():
    rows = "\n".join(f"| row{i} | {'9' * 40} |" for i in range(300))
    md = f"| h1 | h2 |\n|---|---|\n{rows}"
    pieces = chunking.split_table(md, "Cap")
    assert len(pieces) > 1
    assert all(len(p) <= chunking.TABLE_MAX_CHARS and p.startswith("Cap\n| h1 | h2 |\n|---|---|\n") for p in pieces)
    assert sum(p.count("row") for p in pieces) == 300
    chunks = chunking.chunk_elements("d", [E(3, "table", None, md)], "tables")
    assert {c.page for c in chunks if c.kind == "table"} == {3}


def test_template_context_is_a_field_and_changes_embedding_only():
    base = chunking.chunk_elements("d", els(), "tables")
    meta = chunking.template_meta("3M", 2018, "10k")
    assert meta == "3M | FY2018 | 10-K"
    tpl = chunking.chunk_elements("d", els(), "template", meta=meta)
    assert [(c.id, c.text) for c in base] == [(c.id, c.text) for c in tpl]
    assert all(c.context.startswith(meta) for c in tpl)
    assert tpl[0].embedded_text == f"{tpl[0].context}\n{tpl[0].text}" and tpl[0].text == base[0].text
    assert tpl[-1].context == "3M | FY2018 | 10-K | Item 7 > Results of Operations"


def test_text_windows_respect_cap_and_page():
    long = E(0, "text", None, "word " * 1000)
    chunks = chunking.chunk_elements("d", [long, E(1, "text", None, "tail")], "section")
    assert all(len(c.text) <= 1500 for c in chunks) and len(chunks) > 3
    assert [c.idx for c in chunks if c.page == 0] == list(range(len(chunks) - 1))


def test_naive_index_key_unchanged_and_old_sidecar_loads(tmp_path):
    chunks = chunk_pages("d", ["revenue grew", "net income fell"], size=100, overlap=0)
    h = hashlib.sha256(b"fake/bow")
    for c in chunks:  # the pre-change key formula
        h.update(json.dumps([c.id, c.text], ensure_ascii=False).encode("utf-8"))
    assert embed.index_path(chunks, "fake/bow", tmp_path).name.endswith(h.hexdigest()[:16] + ".npy")
    with_ctx = [Chunk("d", 0, 0, "revenue grew", context="X")]
    assert embed.index_path(with_ctx, "m", tmp_path) != embed.index_path(chunk_pages("d", ["revenue grew"]), "m", tmp_path)
    chunk = Chunk("d", 0, 0, "revenue grew")
    variants = (chunk, Chunk("d", 0, 0, "revenue grew", section="S"), Chunk("d", 0, 0, "revenue grew", kind="table"))
    keys = {embed.index_path([c], "m", tmp_path) for c in variants}
    assert len(keys) == 3
    embed.build_index(chunks, FakeEmbedder(), tmp_path)
    side = next((tmp_path / "index").glob("*.chunks.jsonl"))
    side.write_text("".join(json.dumps({"doc_name": c.doc_name, "page": c.page, "idx": c.idx, "text": c.text}) + "\n" for c in chunks))
    assert embed.load_index(chunks, "fake/bow", tmp_path).chunks == tuple(chunks)


def test_cli_chunker_requires_parse_then_indexes(tmp_path, setup_cli):
    qs, _ = setup_cli
    cache = tmp_path / "cache"
    with pytest.raises(SystemExit, match="fa-rag parse"):
        cli.main(["index", "--root", "r", "--cache", str(cache), "--chunker", "template"])
    for name, page in (("docA", 0), ("docB", 1)):
        parse.write_elements(parse.elements_path(cache, name), [E(page, "text", None, f"{name} text")])
    cli.main(["index", "--root", "r", "--cache", str(cache), "--chunker", "template"])
    chunks = corpus_build.build_chunks("r", cache, qs, 1500, 200, "template", "m")
    assert [c.context for c in chunks] == ["Co | FY2020 | 10-K"] * 2
    idx = embed.load_index(chunks, "fake/bow", cache)
    assert idx is not None and idx.matrix.dtype == np.float32
    assert embed.load_index(corpus_build.build_chunks("r", cache, qs, 1500, 200, "section", "m"), "fake/bow", cache) is None


def _c(page, idx, text, section="S", kind="text"):
    return Chunk("d", page, idx, text, section, kind, "Co | FY2020 | 10-K | S")


def test_merge_heading_forward_prefix_once_and_renumbered():
    chunks = [_c(0, 0, "Heading"), _c(0, 1, "x" * 400), _c(1, 0, "y" * 400)]
    out = chunking.merge_small_chunks(chunks, 300)
    assert [(c.page, c.idx) for c in out] == [(0, 0), (1, 0)]
    assert out[0].text == "Heading\n" + "x" * 400
    assert out[0].embedded_text.count("Co | FY2020 | 10-K | S") == 1


def test_merge_never_crosses_page_or_section():
    chunks = [_c(0, 0, "tiny"), _c(1, 0, "x" * 400), _c(1, 1, "tiny2", section="T"), _c(1, 2, "z" * 400, section="T")]
    out = chunking.merge_small_chunks(chunks, 300)
    assert [c.text for c in out][:2] == ["tiny", "x" * 400]  # no neighbour on its page: kept as is
    assert [c.section for c in out] == ["S", "S", "T"] and out[2].text == "tiny2\n" + "z" * 400
    out = chunking.merge_small_chunks([_c(0, 0, "a" * 400), _c(0, 1, "tiny", section="T")], 300)
    assert len(out) == 2


def test_merge_falls_back_to_preceding_and_respects_cap():
    out = chunking.merge_small_chunks([_c(0, 0, "x" * 400), _c(0, 1, "tail")], 300)
    assert [c.text for c in out] == ["x" * 400 + "\ntail"]
    chunks = [_c(0, 0, "tiny"), _c(0, 1, "x" * 50)]
    assert len(chunking.merge_small_chunks(chunks, 300, max_chars=20)) == 2
    assert len(chunking.merge_small_chunks([_c(0, 0, "t"), _c(0, 1, "x" * 5990, kind="table")], 300)) == 1
    assert len(chunking.merge_small_chunks([_c(0, 0, "t" * 20), _c(0, 1, "x" * 5990, kind="table")], 300)) == 2


def test_merge_min_chars_zero_is_identity():
    chunks = chunking.chunk_elements("d", els(), "template", "Co | FY2020 | 10-K")
    assert chunking.merge_small_chunks(chunks, 0) is chunks
