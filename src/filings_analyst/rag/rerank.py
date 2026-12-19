"""Cross-encoder reranking of a retrieved candidate pool (fastembed TextCrossEncoder, local)."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence

from filings_analyst.rag.corpus import Chunk

RERANK_BATCH = 16  # fastembed's default 64 x 512 tokens runs the 568M-param v2-m3 out of GPU memory on 8 GB

# (query, documents) -> one relevance score per document, same order
Scorer = Callable[[str, list[str]], Sequence[float]]


class Reranker:
    """Re-sorts hits by cross-encoder score of (question, chunk.embedded_text); the model loads on first use."""

    def __init__(self, model_name: str, scorer: Scorer | None = None) -> None:
        self.model_name = model_name
        self._scorer = scorer
        self._model = None

    def _score(self, query: str, docs: list[str]) -> Sequence[float]:
        if self._scorer is not None:
            return self._scorer(query, docs)
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            # Same device switch as embed.FastEmbedder.
            if os.environ.get("FA_EMBED_DEVICE") == "cuda":
                self._model = TextCrossEncoder(self.model_name, cuda=True)
            else:
                self._model = TextCrossEncoder(self.model_name, threads=os.cpu_count())
        return list(self._model.rerank(query, docs, batch_size=RERANK_BATCH))

    def rerank(self, query: str, hits: list[tuple[Chunk, float]], top_n: int) -> list[tuple[Chunk, float]]:
        """Top ``top_n`` hits by cross-encoder score; ties keep the original retrieval order."""
        if not hits:
            return []
        scores = self._score(query, [c.embedded_text for c, _ in hits])
        if len(scores) != len(hits):
            raise ValueError(f"scorer returned {len(scores)} scores for {len(hits)} hits")
        order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))
        return [(hits[i][0], float(scores[i])) for i in order[:top_n]]
