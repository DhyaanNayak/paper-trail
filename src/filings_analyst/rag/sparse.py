"""In-memory BM25 over chunk texts."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


# Generic English function words + question filler. Applied to the QUERY only (the index is unchanged).
STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how i if in into is it its of on
    or our per please s should than that the their there these this those to was we were what when where which who
    whom whose why will with would you your about according above after all also any approximately below between
    both calculate company corporation inc corp ltd fiscal fy given higher it's lower many more most much number
    only other over provide report reported say should state tell total under use using year years""".split()
)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(texts)
        postings: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
        lengths = np.zeros(self.n, dtype=np.float64)
        for i, text in enumerate(texts):
            tokens = tokenize(text)
            lengths[i] = len(tokens)
            counts: dict[str, int] = defaultdict(int)
            for t in tokens:
                counts[t] += 1
            for t, c in counts.items():
                docs, tfs = postings[t]
                docs.append(i)
                tfs.append(c)
        avgdl = float(lengths.mean()) if self.n else 0.0
        norm = k1 * (1 - b + b * lengths / avgdl) if avgdl else np.zeros(self.n)
        # Per term: (doc indices, precomputed idf * saturated tf contribution).
        self._terms: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for t, (docs, tfs) in postings.items():
            d = np.asarray(docs, dtype=np.int64)
            tf = np.asarray(tfs, dtype=np.float64)
            idf = np.log(1 + (self.n - len(d) + 0.5) / (len(d) + 0.5))
            self._terms[t] = (d, idf * tf * (k1 + 1) / (tf + norm[d]))

    def scores(self, query: str, strip_stopwords: bool = False) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float64)
        terms = set(tokenize(query))
        if strip_stopwords:
            terms -= STOPWORDS
        for t in terms:
            if t in self._terms:
                d, s = self._terms[t]
                out[d] += s
        return out
