"""Per-chunk embedding cache keyed by content hash: sha256(model, document prefix, embedded text) -> vector.

The whole-index cache (``embed.index_path``) is keyed by the exact chunk list, so any change to the list (a new
filing from the daily ingest, a tenant's notes, a superseded flag) used to re-embed everything. ``embed.build_index``
now consults this store on a whole-index miss and embeds only texts it has never seen.

Layout: ``<cache>/embeddings/<model slug>/shard-<id>.npy`` (float32 rows, L2-normalised) with ``shard-<id>.keys``
(one hex key per line). The ``.npy`` is written last, so its presence marks a complete shard. The first miss for a
model also imports every existing whole index of that model in the same cache (``seed_from_indexes``; recorded in
``seeded.txt`` so each index is imported once), which turns all earlier embedding work into cache entries.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np


def model_slug(model_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", model_name).strip("-").lower()


class EmbeddingCache:
    def __init__(self, cache_dir: Path, model_name: str, doc_prefix: str = "") -> None:
        self.model_name, self.doc_prefix = model_name, doc_prefix
        self.cache_dir = Path(cache_dir)
        self.dir = self.cache_dir / "embeddings" / model_slug(model_name)
        self._rows: dict[str, tuple[Path, int]] | None = None

    def key(self, text: str) -> str:
        h = hashlib.sha256()
        h.update(json.dumps([self.model_name, self.doc_prefix, text], ensure_ascii=False).encode("utf-8"))
        return h.hexdigest()

    # ---- reading -------------------------------------------------------------------------------------------------

    def _index(self) -> dict[str, tuple[Path, int]]:
        if self._rows is None:
            rows: dict[str, tuple[Path, int]] = {}
            for npy in sorted(self.dir.glob("shard-*.npy")):
                keys = npy.with_suffix(".keys")
                if not keys.exists():
                    continue
                for i, k in enumerate(keys.read_text(encoding="utf-8").split()):
                    rows.setdefault(k, (npy, i))
            self._rows = rows
        return self._rows

    def __len__(self) -> int:
        return len(self._index())

    def get_many(self, keys: Iterable[str]) -> dict[str, np.ndarray]:
        """The cached vectors among ``keys`` (missing keys are absent from the result)."""
        index = self._index()
        by_shard: dict[Path, list[tuple[str, int]]] = {}
        for k in dict.fromkeys(keys):
            if k in index:
                npy, i = index[k]
                by_shard.setdefault(npy, []).append((k, i))
        out: dict[str, np.ndarray] = {}
        for npy, items in by_shard.items():
            m = np.load(npy, mmap_mode="r")
            for k, i in items:
                out[k] = np.array(m[i], dtype=np.float32)
        return out

    # ---- writing -------------------------------------------------------------------------------------------------

    def add(self, keys: Sequence[str], matrix: np.ndarray) -> int:
        """Store the rows of ``matrix`` under ``keys`` (already-cached keys are skipped). Returns rows written."""
        if len(keys) != len(matrix):
            raise ValueError(f"{len(keys)} keys for {len(matrix)} rows")
        index = self._index()
        fresh: dict[str, int] = {}
        for i, k in enumerate(keys):
            if k not in index and k not in fresh:
                fresh[k] = i
        if not fresh:
            return 0
        self.dir.mkdir(parents=True, exist_ok=True)
        npy = self.dir / f"shard-{uuid.uuid4().hex[:16]}.npy"
        rows = np.asarray(matrix, dtype=np.float32)[list(fresh.values())]
        npy.with_suffix(".keys").write_text("\n".join(fresh) + "\n", encoding="utf-8")
        tmp = npy.with_name(npy.name + ".tmp")
        with tmp.open("wb") as f:
            np.save(f, rows)
        tmp.replace(npy)
        for j, k in enumerate(fresh):
            index[k] = (npy, j)
        return len(fresh)

    def seed_from_indexes(self) -> int:
        """Import every whole index of this model under ``<cache>/index`` not imported before. Returns rows added."""
        idx_dir = self.cache_dir / "index"
        if not idx_dir.is_dir():
            return 0
        done_file = self.dir / "seeded.txt"
        done = set(done_file.read_text(encoding="utf-8").split()) if done_file.exists() else set()
        added = 0
        for npy in sorted(idx_dir.glob(f"{model_slug(self.model_name)}-*.npy")):
            side = npy.with_suffix(".chunks.jsonl")
            if npy.name in done or not side.exists():
                continue
            with side.open(encoding="utf-8") as f:
                texts = []
                for line in f:
                    if line.strip():
                        d = json.loads(line)
                        texts.append(f"{d['context']}\n{d['text']}" if d.get("context") else d["text"])
            matrix = np.load(npy)
            if len(texts) == len(matrix):  # a mismatched pair is skipped, never half-imported
                added += self.add([self.key(t) for t in texts], matrix)
            self.dir.mkdir(parents=True, exist_ok=True)
            with done_file.open("a", encoding="utf-8") as f:
                f.write(npy.name + "\n")
        return added
