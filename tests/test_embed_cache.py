"""Content-hash embedding cache: a changed chunk list re-embeds only texts never seen before; vectors are reused."""

import numpy as np
from conftest import FakeEmbedder

from filings_analyst.rag import embed, embed_cache, tenants
from filings_analyst.rag.corpus import Chunk


class CountingEmbedder(FakeEmbedder):
    def __init__(self):
        super().__init__()
        self.texts = []

    def embed_documents(self, texts):
        self.texts.extend(texts)
        return super().embed_documents(texts)


def chunks(n, prefix="doc"):
    return [Chunk(f"{prefix}{i}_2022_10K", 0, 0, f"{prefix} text number {i} about revenue {i * 7}") for i in range(n)]


def test_new_chunk_list_embeds_only_new_texts(tmp_path):
    emb = CountingEmbedder()
    base = chunks(10)
    a = embed.build_index(base, emb, tmp_path)
    assert len(emb.texts) == 10
    emb.texts.clear()
    notes = tenants.load_notes(tenants.SYNTHETIC_NOTES)
    b = embed.build_index([*base, *notes], emb, tmp_path)
    assert sorted(emb.texts) == sorted(c.embedded_text for c in notes)  # the 10 filings came from the cache
    np.testing.assert_allclose(b.matrix[:10], a.matrix, rtol=0, atol=1e-6)
    fresh = embed.build_index([*base, *notes], CountingEmbedder(), tmp_path / "nocache", content_cache=False)
    np.testing.assert_allclose(b.matrix, fresh.matrix, rtol=0, atol=1e-6)


def test_superseded_flag_changes_the_index_key_but_not_the_embedding_work(tmp_path):
    from dataclasses import replace

    emb = CountingEmbedder()
    base = chunks(5)
    embed.build_index(base, emb, tmp_path)
    emb.texts.clear()
    flagged = [replace(base[0], superseded_by="0000000000-26-000001"), *base[1:]]
    idx = embed.build_index(flagged, emb, tmp_path)
    assert emb.texts == [] and idx.chunks[0].superseded_by
    assert embed.index_path(flagged, emb.model_name, tmp_path) != embed.index_path(base, emb.model_name, tmp_path)


def test_duplicate_texts_are_embedded_once(tmp_path):
    emb = CountingEmbedder()
    same = [Chunk(f"d{i}_2022_10K", 0, 0, "identical text") for i in range(4)]
    idx = embed.build_index(same, emb, tmp_path)
    assert emb.texts == ["identical text"] and idx.matrix.shape[0] == 4


def test_existing_whole_indexes_seed_the_cache_once(tmp_path):
    emb = CountingEmbedder()
    base = chunks(6)
    embed.build_index(base, emb, tmp_path, content_cache=False)  # an index from before the cache existed
    emb.texts.clear()
    store = embed_cache.EmbeddingCache(tmp_path, emb.model_name)
    assert store.seed_from_indexes() == 6
    assert embed_cache.EmbeddingCache(tmp_path, emb.model_name).seed_from_indexes() == 0  # recorded in seeded.txt
    embed.build_index([*base, *chunks(2, "new")], emb, tmp_path)
    assert len(emb.texts) == 2


def test_keys_depend_on_model_and_document_prefix(tmp_path):
    a = embed_cache.EmbeddingCache(tmp_path, "m1").key("t")
    assert a != embed_cache.EmbeddingCache(tmp_path, "m2").key("t")
    assert a != embed_cache.EmbeddingCache(tmp_path, "m1", "search_document: ").key("t")
    assert a == embed_cache.EmbeddingCache(tmp_path / "other", "m1").key("t")


def test_add_skips_known_keys_and_checks_shapes(tmp_path):
    store = embed_cache.EmbeddingCache(tmp_path, "m")
    m = np.eye(3, dtype=np.float32)
    assert store.add(["a", "b", "a"], m) == 2
    assert store.add(["a", "b"], m[:2]) == 0
    got = embed_cache.EmbeddingCache(tmp_path, "m").get_many(["a", "b", "zzz"])
    assert set(got) == {"a", "b"} and np.array_equal(got["b"], m[1])
    try:
        store.add(["x"], m)
    except ValueError:
        pass
    else:
        raise AssertionError("shape mismatch accepted")
