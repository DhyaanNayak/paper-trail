"""Embedding and the on-disk index. The index is keyed by model + every chunk id and text."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from filings_analyst.rag.corpus import Chunk

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# 128 spills an 8 GB GPU to system RAM with base-size models (arctic-m: 44 s vs 5.8 s per 512 chunks at 32).
EMBED_BATCH = 32
# fastembed applies no query/document prefix for these models, so the model cards' conventions are applied here.
# Models absent from the table (bge-small, the default) get none.
_BGE_QUERY = "Represent this sentence for searching relevant passages: "
PREFIXES: dict[str, tuple[str, str]] = {  # model -> (query prefix, document prefix)
    "BAAI/bge-base-en-v1.5": (_BGE_QUERY, ""),
    "BAAI/bge-large-en-v1.5": (_BGE_QUERY, ""),
    "snowflake/snowflake-arctic-embed-m": (_BGE_QUERY, ""),
    "snowflake/snowflake-arctic-embed-m-long": (_BGE_QUERY, ""),
    "snowflake/snowflake-arctic-embed-l": (_BGE_QUERY, ""),
    "mixedbread-ai/mxbai-embed-large-v1": (_BGE_QUERY, ""),
    "nomic-ai/nomic-embed-text-v1.5": ("search_query: ", "search_document: "),
}
PROGRESS_EVERY = 2048


class Embedder(Protocol):
    model_name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedder:
    """A fastembed text model (default BGE-small); loaded on first use."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self._query_prefix, self._doc_prefix = PREFIXES.get(model_name, ("", ""))
        self._model = None

    def _load(self):
        if self._model is None:
            from fastembed import TextEmbedding

            # FA_EMBED_DEVICE=cuda runs on an NVIDIA GPU (needs the fastembed-gpu package
            # in place of fastembed). Same model and fp32 weights, so the vectors match CPU.
            if os.environ.get("FA_EMBED_DEVICE") == "cuda":
                self._model = TextEmbedding(self.model_name, cuda=True)
            else:
                self._model = TextEmbedding(self.model_name, threads=os.cpu_count())
        return self._model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray(list(self._load().passage_embed([self._doc_prefix + t for t in texts])), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(next(iter(self._load().query_embed(self._query_prefix + text))), dtype=np.float32)


@dataclass(frozen=True)
class Index:
    matrix: np.ndarray  # (n_chunks, dim) float32, rows L2-normalized
    chunks: tuple[Chunk, ...]


def normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


def index_path(chunks: list[Chunk], model_name: str, cache_dir: Path) -> Path:
    h = hashlib.sha256(model_name.encode("utf-8"))
    for c in chunks:
        key = [c.id, c.embedded_text]
        if c.section or c.kind != "text":  # only non-default, so the naive key stays what it was
            key += [c.section, c.kind]
        if c.tenant != "public" or c.acl or c.superseded_by:  # access metadata (rag.access), non-default only
            key += [c.tenant, list(c.acl), c.superseded_by]
        h.update(json.dumps(key, ensure_ascii=False).encode("utf-8"))
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", model_name).strip("-").lower()
    return Path(cache_dir) / "index" / f"{slug}-{h.hexdigest()[:16]}.npy"


def _chunks_file(npy: Path) -> Path:
    return npy.with_suffix(".chunks.jsonl")


def load_index(chunks: list[Chunk], model_name: str, cache_dir: Path) -> Index | None:
    """The cached index for exactly these chunks and model, or None."""
    npy = index_path(chunks, model_name, cache_dir)
    if not (npy.exists() and _chunks_file(npy).exists()):
        return None
    with _chunks_file(npy).open(encoding="utf-8") as f:
        saved = tuple(Chunk(**json.loads(line)) for line in f if line.strip())
    return Index(np.load(npy), saved)


def build_index(chunks: list[Chunk], embedder: Embedder, cache_dir: Path, content_cache: bool = True) -> Index:
    """Embed ``chunks`` (batched, with progress) and cache; a cache hit never re-embeds. On a whole-index miss,
    ``content_cache`` reuses per-text vectors from ``embed_cache`` (keyed by content hash) and embeds only new texts."""
    cached = load_index(chunks, embedder.model_name, cache_dir)
    if cached is not None:
        return cached
    from filings_analyst.rag.embed_cache import EmbeddingCache

    texts = [c.embedded_text for c in chunks]
    store = EmbeddingCache(cache_dir, embedder.model_name, getattr(embedder, "_doc_prefix", "")) if content_cache else None
    keys = [store.key(t) for t in texts] if store is not None else []
    found: dict[str, np.ndarray] = {}
    if store is not None:
        store.seed_from_indexes()
        found = store.get_many(keys)
    todo = list(dict.fromkeys(t for i, t in enumerate(texts) if store is None or keys[i] not in found))
    if store is not None:
        print(f"content-hash cache: {len(texts) - sum(1 for k in keys if k not in found)}/{len(texts)} chunks reused; "
              f"embedding {len(todo)} new texts")
    parts = []
    for start in range(0, len(todo), EMBED_BATCH):
        parts.append(embedder.embed_documents(todo[start:start + EMBED_BATCH]))
        done = min(start + EMBED_BATCH, len(todo))
        if done // PROGRESS_EVERY != start // PROGRESS_EVERY or done == len(todo):
            print(f"embedded {done}/{len(todo)} chunks")
    new = normalize(np.concatenate(parts)) if parts else np.zeros((0, 0), dtype=np.float32)
    if store is not None and todo:
        store.add([store.key(t) for t in todo], new)
    row = {t: i for i, t in enumerate(todo)}
    vecs = [found[keys[i]] if store is not None and keys[i] in found else new[row[t]] for i, t in enumerate(texts)]
    matrix = normalize(np.stack(vecs)) if vecs else np.zeros((0, 0), dtype=np.float32)
    npy = index_path(chunks, embedder.model_name, cache_dir)
    npy.parent.mkdir(parents=True, exist_ok=True)
    side = _chunks_file(npy)
    with side.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    tmp = npy.with_name(npy.name + ".tmp")
    with tmp.open("wb") as f:  # npy appears last: its existence marks a complete index
        np.save(f, matrix)
    tmp.replace(npy)
    return Index(matrix, tuple(chunks))
