import hashlib
import re

import numpy as np
import pytest

from filings_analyst.eval.financebench import Document, Evidence, Question
from filings_analyst.rag import cli, corpus, corpus_build


@pytest.fixture(autouse=True)
def _isolated_spend_ledger(tmp_path):
    """Never let a test touch the real spend ledger under data/.

    Uses its own MonkeyPatch, so a test calling ``monkeypatch.undo()`` cannot drop the isolation.
    """
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FA_SPEND_LEDGER", str(tmp_path / "spend.jsonl"))
        mp.delenv("FA_BUDGET_USD", raising=False)
        yield


DIM = 64


class FakeEmbedder:
    """Hashed bag-of-words; counts calls."""

    model_name = "fake/bow"

    def __init__(self):
        self.doc_calls = 0

    def _vec(self, text):
        v = np.zeros(DIM, dtype=np.float32)
        for w in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
        return v

    def embed_documents(self, texts):
        self.doc_calls += 1
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec("QUERY " + text)


@pytest.fixture
def setup_cli(tmp_path, monkeypatch):
    """Two questions over docA/docB with in-memory page text and the fake embedder; returns (questions, embedder)."""
    qs = [
        Question("q1", "Co", "docA", "t", None, "What was revenue?", "5", None, (Evidence("docA", 0, "t"),)),
        Question("q2", "Co", "docB", "t", None, "What was net income?", "2", None, (Evidence("docB", 1, "t"),)),
    ]
    texts = {"docA": ["revenue was 5 million", "other"], "docB": ["intro", "net income was 2 million"]}
    docs = [Document(n, "Co", "s", "10k", 2020, "l") for n in ("docA", "docB")]
    monkeypatch.setattr(cli, "load_questions", lambda root: qs)
    monkeypatch.setattr(corpus_build, "load_documents", lambda root: docs)
    monkeypatch.setattr(corpus, "load_pages", lambda pdf, name, cache: texts[name])
    emb = FakeEmbedder()
    monkeypatch.setattr(cli, "_make_embedder", lambda model_name: emb)
    return qs, emb
