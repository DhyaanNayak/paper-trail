"""The README charts build from the committed result files alone."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "make_readme_plots.py"


def load_script():
    spec = importlib.util.spec_from_file_location("make_readme_plots", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_plots_build_from_committed_results(tmp_path):
    paths = load_script().build(tmp_path)
    assert [p.name for p in paths] == ["headline.png", "stages.png", "numeric.png", "failures.png"]
    for p in paths:
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert p.stat().st_size > 10_000


def test_plot_rows_exist_in_the_ablation():
    mod = load_script()
    doc = mod.load()
    rows = mod.rows_by_id(doc)
    ids = [i for i, _ in mod.STAGES] + [i for i, _, _ in mod.COST_POINTS] + [i for i, _ in mod.NUMERIC_BARS]
    assert all(i in rows for i in ids)
    counts = doc["failure_breakdown_headline"]["counts"]
    assert {k for k, _ in mod.FAILURE_CLASSES} == set(counts)
    headline = doc["gold_padding_tolerant"]["headline"]["strict"]["all"]
    assert sum(counts.values()) == headline["n"] - headline["correct"]
