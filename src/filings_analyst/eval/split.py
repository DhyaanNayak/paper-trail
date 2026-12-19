"""Fixed dev/test split of the FinanceBench questions, stratified by ``question_type``.

Ids only are persisted (``docs/splits/financebench-dev-test.json``); the data itself is unlicensed.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from filings_analyst.eval.financebench import Question

SEED = 20261201
STRATIFY = "question_type"
DEFAULT_PATH = Path(__file__).resolve().parents[3] / "docs" / "splits" / "financebench-dev-test.json"


def make_split(questions: Iterable[Question], seed: int = SEED) -> tuple[list[str], list[str]]:
    """Deterministic half/half split per question_type; independent of input order. Odd strata give their
    extra question to dev and test alternately (strata in sorted order), so an even count of odd strata is 50/50."""
    strata: dict[str, list[str]] = defaultdict(list)
    for q in questions:
        strata[q.question_type].append(q.id)
    dev: list[str] = []
    test: list[str] = []
    extra_to_dev = True
    for name in sorted(strata):
        ids = sorted(strata[name])
        random.Random(f"{seed}:{name}").shuffle(ids)
        half, odd = divmod(len(ids), 2)
        n_dev = half + (odd and extra_to_dev)
        extra_to_dev ^= bool(odd)
        dev += ids[:n_dev]
        test += ids[n_dev:]
    return sorted(dev), sorted(test)


def load_split(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        split = json.load(f)
    if set(split["dev"]) & set(split["test"]):
        raise ValueError(f"{path}: dev and test overlap")
    return split


def write_split(path: Path, questions: Iterable[Question], seed: int = SEED) -> None:
    dev, test = make_split(questions, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump({"seed": seed, "stratify": STRATIFY, "dev": dev, "test": test}, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    from filings_analyst.eval.cli import DEFAULT_ROOT
    from filings_analyst.eval.financebench import load_questions

    write_split(DEFAULT_PATH, load_questions(DEFAULT_ROOT))
