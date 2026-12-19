import json
import random
from types import SimpleNamespace as NS

import pytest

from filings_analyst.eval import split
from filings_analyst.eval.financebench import load_questions


def _qs(n_per=(5, 4, 3)):
    return [NS(id=f"{t}-{i}", question_type=t) for t, n in zip("abc", n_per, strict=True) for i in range(n)]


def test_split_is_stratified_disjoint_and_order_independent():
    qs = _qs()
    dev, test = split.make_split(qs, 1)
    assert not set(dev) & set(test) and len(dev) + len(test) == 12
    for t in "abc":
        nd = sum(i.startswith(t) for i in dev)
        nt = sum(i.startswith(t) for i in test)
        assert abs(nd - nt) <= 1
    shuffled = qs[:]
    random.Random(0).shuffle(shuffled)
    assert split.make_split(shuffled, 1) == (dev, test)
    assert split.make_split(qs, 2) != (dev, test)


def test_load_split_rejects_overlap(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"seed": 1, "stratify": "question_type", "dev": ["a"], "test": ["a"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        split.load_split(p)


def test_committed_split_matches_generator():
    from filings_analyst.eval.cli import DEFAULT_ROOT

    if not DEFAULT_ROOT.exists():
        pytest.skip("data/financebench not present")
    committed = split.load_split(split.DEFAULT_PATH)
    dev, test = split.make_split(load_questions(DEFAULT_ROOT), committed["seed"])
    assert (committed["dev"], committed["test"]) == (dev, test)
    assert len(dev) == len(test) == 75
