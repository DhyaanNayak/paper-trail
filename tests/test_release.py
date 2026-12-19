"""Check recorded aggregates without FinanceBench, credentials or model calls."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def test_partitions_are_disjoint_and_complete():
    split = read("docs/splits/financebench-dev-test.json")
    dev, test = set(split["dev"]), set(split["test"])
    assert len(dev) == len(test) == len(split["dev"]) == len(split["test"]) == 75
    assert not dev & test


def test_numeric_table_matches_source_scorecards():
    rows = {row["id"]: row for row in read("results/w8-ablation.json")["rows"]}
    text = (ROOT / "README.md").read_text(encoding="utf-8").replace("**", "")
    for name in ("w3-frozen", "w5-calc-only", "w5-numeric", "w5-agent", "headline"):
        row = rows[name]
        card = read(row["source"])
        overall = card["overall"]
        assert overall["n_numeric_gradable"] == 52 and overall["n"] == 150
        splits = {k: v["overall"] for k, v in card["splits"].items()}
        assert sum(group["correct"] for group in splits.values()) == overall["correct"]
        assert math.isclose(overall["correct"] / 150, overall["accuracy_all"])
        assert abs(row["cost_per_question_usd"] - overall["mean_cost_usd"]) < 1e-6
        for group, score in {"all": overall, **splits}.items():
            assert score["n"] == row[group]["n"]
            assert abs(score["accuracy_all"] - row[group]["accuracy"]) < 0.000051
            assert abs(score["accuracy_numeric"] - row[group]["numeric_accuracy"]) < 0.000051
        accuracy = overall["accuracy_numeric"]
        assert f"| {round(accuracy * 52)}/52 | {accuracy:.1%} |" in text
    assert rows["headline"]["tolerant"]["all"]["correct"] == 113
    assert "84.6% numerical accuracy" in text and "70.7% (106/150)" in text
    assert "--max-question-tokens 100000" in text


def test_readme_charts_are_present():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in ("numeric", "stages", "headline", "failures"):
        path = f"results/plots/readme/{name}.png"
        assert path in text and (ROOT / path).read_bytes().startswith(b"\x89PNG")
    assert text.index("numeric.png") < text.index("headline.png")
