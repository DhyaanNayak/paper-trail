"""Candidate page sets for the visual experiment and the table-heavy page flag. Pure functions, no IO.

Per question, the candidate set is pages of the question's own document only: its gold pages, the pages of that
document that the frozen text pipeline's depth-50 pool retrieved, and a seeded random sample of the document's other
pages as distractors up to ``target`` pages. Both retrievers are then scored on the same set (like for like).
"""

from __future__ import annotations

import random
from collections.abc import Collection, Iterable

DEFAULT_TARGET = 40
SEED = 20261212
TABLE_HEAVY_SHARE = 0.5  # a page is table-heavy when tables hold at least half of its parsed characters


def build_candidates(
    qid: str, gold: Collection[int], pool: Iterable[int], n_pages: int, target: int = DEFAULT_TARGET, seed: int = SEED,
) -> list[int]:
    """Sorted page numbers: ``gold`` + ``pool`` (all kept even past ``target``) + random distractors up to ``target``.
    Deterministic in (seed, qid); pages outside ``[0, n_pages)`` are an error."""
    base = set(gold) | set(pool)
    bad = [p for p in base if not 0 <= p < n_pages]
    if bad:
        raise ValueError(f"{qid}: pages {sorted(bad)} outside 0..{n_pages - 1}")
    rest = [p for p in range(n_pages) if p not in base]
    need = max(0, min(target - len(base), len(rest)))
    extra = random.Random(f"{seed}:{qid}").sample(rest, need)
    return sorted(base | set(extra))


def table_share(elements: Iterable[tuple[int, str, str]]) -> dict[int, float]:
    """Page -> share of parsed characters in table elements, from (page, kind, text) triples (Docling elements)."""
    total: dict[int, int] = {}
    table: dict[int, int] = {}
    for page, kind, text in elements:
        n = len(text)
        total[page] = total.get(page, 0) + n
        if kind == "table":
            table[page] = table.get(page, 0) + n
    return {p: (table.get(p, 0) / t if t else 0.0) for p, t in total.items()}


def is_table_heavy(share: float, threshold: float = TABLE_HEAVY_SHARE) -> bool:
    return share >= threshold
