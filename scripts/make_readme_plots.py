"""Build the README charts from the committed result files. No API calls, no data/ access.

    .venv/Scripts/python.exe scripts/make_readme_plots.py [--out results/plots/readme]

Every plotted value is read from results/w8-ablation.json; only labels, colours and layout are written here. Labels
name pipeline stages and failure classes, never FinanceBench question or answer text. Needs matplotlib (the `plot`
optional dependency group).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
ABLATION = REPO / "results" / "w8-ablation.json"
DEFAULT_OUT = REPO / "results" / "plots" / "readme"

# One restrained palette on a white figure, readable on GitHub's light and dark themes.
HAIKU = "#257de0"  # blue
SONNET = "#f47230"  # orange
MUTED = "#b8c4d0"  # context bars
TEXT = "#191919"
TEXT_2 = "#5f6368"
GRID = "#e6e6e6"
WIDTH_IN = 8.0
DPI = 200

ACCURACY_GAIN_TARGET = 0.20  # the stage 1 target: strict accuracy at least 20 points above the naive baseline

# Stage rows in w8-ablation.json, in build order, with the README's labels.
STAGES = [
    ("w1-naive", "Stage 1\nbaseline"),
    ("w2-template", "Template\ncontext line"),
    ("w3-frozen", "Frozen\nretrieval"),
    ("w5-numeric", "Numeric path\n(XBRL + calc)"),
    ("w5-agent", "Agent loop\nHaiku"),
    ("headline", "Agent loop\nSonnet"),
]
COST_POINTS = [  # (row id, label, label offset in points)
    ("w1-naive", "stage 1 baseline", (8, -12)),
    ("w3-frozen", "single pass", (10, -6)),
    ("w5-numeric", "numeric path", (-8, 8)),
    ("w5-agent", "agent loop", (-8, 8)),
    ("w3-sonnet", "single pass", (-8, -8)),
    ("headline", "agent loop (headline)", (-8, 8)),
]
NUMERIC_BARS = [  # (row id, label)
    ("w3-frozen", "Haiku, single pass, no tools"),
    ("w5-calc-only", "Haiku, calc tool only (no XBRL)"),
    ("w5-numeric", "Haiku, XBRL facts + calc"),
    ("w5-agent", "Haiku, agent loop with both tools"),
    ("w3-sonnet", "Sonnet, single pass, no tools"),
    ("headline", "Sonnet, agent loop with both tools"),
]
FAILURE_CLASSES = [  # key in failure_breakdown_headline.counts, label; retrieval is highlighted
    ("c_numeric_concept_or_definition", "Metric defined differently from the gold"),
    ("b_evidence_retrieved_wrong_answer", "Evidence retrieved, answer or verdict wrong"),
    ("d1_correct_rejected_numeric_precision", "Correct, rejected by strict scorer (padded gold)"),
    ("a_gold_page_not_retrieved", "Evidence page not retrieved"),
    ("d2_correct_rejected_by_judge", "Correct in substance, rejected by the judge"),
    ("e_refusal_or_budget_fallback", "Ran out of step or token budget"),
]
RETRIEVAL_CLASS = "a_gold_page_not_retrieved"


def load() -> dict:
    return json.loads(ABLATION.read_text(encoding="utf-8"))


def rows_by_id(doc: dict) -> dict[str, dict]:
    return {r["id"]: r for r in doc["rows"]}


def is_sonnet(row: dict) -> bool:
    return "sonnet" in row["model"]


def acc3(x: float) -> str:
    return f"{x:.3f}".lstrip("0")


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "text.color": TEXT, "axes.labelcolor": TEXT,
        "axes.edgecolor": "#9aa0a6", "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.titlesize": 12.5,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    })


def finish(fig, ax, path: Path) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.15, metadata={"Software": None})
    plt.close(fig)


def plot_headline(rows: dict[str, dict], path: Path) -> None:
    """Accuracy against cost per question: the gain came from the pipeline, not from the bigger model."""
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 4.6))
    for model_is_sonnet, colour, name in ((False, HAIKU, "Haiku 5.5"), (True, SONNET, "Sonnet 5.5")):
        pts = [rows[i] for i, _, _ in COST_POINTS if is_sonnet(rows[i]) == model_is_sonnet]
        ax.plot([r["cost_per_question_usd"] for r in pts], [r["all"]["accuracy"] for r in pts], "-", color=colour,
                lw=1.4, alpha=0.45, zorder=1)
        ax.scatter([r["cost_per_question_usd"] for r in pts], [r["all"]["accuracy"] for r in pts], s=70, color=colour,
                   edgecolor="white", linewidth=1.5, zorder=3, label=name)
    for rid, label, (dx, dy) in COST_POINTS:
        r = rows[rid]
        x, y = r["cost_per_question_usd"], r["all"]["accuracy"]
        text = f"{label}\n{acc3(y)}"
        if rid == "headline":
            text = f"{label}\n{acc3(y)} strict, {acc3(r['tolerant']['all']['accuracy'])} tolerant"
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=9, color=TEXT,
                    ha="left" if dx > 0 else "right", va="bottom" if dy > 0 else "top")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax.set_xlim(0.0002, 0.06)
    ax.set_ylim(0.28, 0.8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: acc3(v)))
    ax.set_xlabel("Answer cost per question, US dollars (log scale)")
    ax.set_ylabel("Accuracy, strict scorer (150 questions)")
    ax.set_title("FinanceBench accuracy against cost per question")
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    finish(fig, ax, path)


def plot_stages(rows: dict[str, dict], path: Path) -> None:
    """Strict accuracy after each kept stage, with the padding-tolerant reading as a lighter cap."""
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 4.4))
    xs = range(len(STAGES))
    for x, (rid, _) in zip(xs, STAGES, strict=True):
        r = rows[rid]
        strict, tolerant = r["all"]["accuracy"], r["tolerant"]["all"]["accuracy"]
        colour = SONNET if is_sonnet(r) else HAIKU
        ax.bar(x, strict, width=0.62, color=colour, zorder=2)
        ax.bar(x, tolerant - strict, bottom=strict, width=0.62, color=colour, alpha=0.28, zorder=2)
        ax.text(x, strict - 0.014, acc3(strict), ha="center", va="top", fontsize=10, fontweight="bold", color="white")
        ax.text(x, tolerant + 0.01, acc3(tolerant), ha="center", va="bottom", fontsize=8.5, color=TEXT_2)
    target = rows["w1-naive"]["all"]["accuracy"] + ACCURACY_GAIN_TARGET
    ax.axhline(target, color=TEXT_2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(-0.42, target + 0.008, f"target {acc3(target)} (baseline + 20 points)", fontsize=8.5, color=TEXT_2, va="bottom")
    ax.set_xticks(list(xs), [label for _, label in STAGES], fontsize=9)
    ax.set_ylim(0, 0.85)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: acc3(v) if v else "0"))
    ax.set_ylabel("Accuracy, 150 questions")
    ax.set_title("Accuracy after each stage", pad=26)
    ax.text(0, 1.035, "Solid bar, white figure: strict scorer. Light cap, grey figure: padding-tolerant scorer.",
            transform=ax.transAxes, fontsize=9, color=TEXT_2)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    finish(fig, ax, path)


def plot_numeric(rows: dict[str, dict], path: Path) -> None:
    """Accuracy on the 52 numeric questions with and without the tools."""
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.6))
    labels = [label for _, label in NUMERIC_BARS]
    ys = list(range(len(NUMERIC_BARS)))[::-1]
    for y, (rid, _) in zip(ys, NUMERIC_BARS, strict=True):
        r = rows[rid]
        acc, n = r["all"]["numeric_accuracy"], r["all"]["n_numeric"]
        ax.barh(y, acc, height=0.62, color=SONNET if is_sonnet(r) else HAIKU, zorder=2)
        ax.text(acc + 0.012, y, f"{acc3(acc)}  ({round(acc * n)} of {n})", va="center", fontsize=9.5)
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: acc3(v) if v else "0"))
    ax.set_xlabel("Accuracy on the 52 questions with a numeric gold answer, strict scorer")
    ax.set_title("Numeric questions: the tools, not the larger model, made the difference")
    ax.grid(True, axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    finish(fig, ax, path)


def plot_failures(doc: dict, path: Path) -> None:
    """Primary cause of each of the headline's wrong answers; retrieval misses highlighted."""
    fb = doc["failure_breakdown_headline"]
    counts = fb["counts"]
    total = sum(counts.values())
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.4))
    ys = list(range(len(FAILURE_CLASSES)))[::-1]
    for y, (key, _) in zip(ys, FAILURE_CLASSES, strict=True):
        n = counts[key]
        ax.barh(y, n, height=0.62, color=SONNET if key == RETRIEVAL_CLASS else MUTED, zorder=2)
        ax.text(n + 0.25, y, str(n), va="center", fontsize=10, fontweight="bold" if key == RETRIEVAL_CLASS else "normal")
    ax.set_yticks(ys, [label for _, label in FAILURE_CLASSES])
    ax.set_xlim(0, max(counts.values()) * 1.15)
    ax.set_xlabel("Wrong answers (one primary cause each)")
    ax.set_title(f"Why the headline run's {total} wrong answers were wrong")
    ax.grid(True, axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    finish(fig, ax, path)


def build(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    doc = load()
    rows = rows_by_id(doc)
    style()
    paths = [out / "headline.png", out / "stages.png", out / "numeric.png", out / "failures.png"]
    plot_headline(rows, paths[0])
    plot_stages(rows, paths[1])
    plot_numeric(rows, paths[2])
    plot_failures(doc, paths[3])
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    for p in build(args.out):
        print(p.relative_to(REPO) if p.is_relative_to(REPO) else p)


if __name__ == "__main__":
    main()
