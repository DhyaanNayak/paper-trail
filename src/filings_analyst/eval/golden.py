"""Held-out golden set over the stage 2 filings: loader, validation, and the hand-check review sheet.

File: ``data/golden/stage2-golden.jsonl`` (gitignored; schema in ``docs/golden-set.md``). ``as_questions`` maps each
row onto ``financebench.Question`` so the existing scorer and page-recall metrics run unchanged: an evidence
"page" is the stage 2 citation unit, and ``Question.doc_name`` is the first evidence filing (an unanswerable
question has no evidence and is scored on abstention, not recall).
"""

from __future__ import annotations

import csv
import html
import json
import re
from dataclasses import dataclass
from pathlib import Path

from filings_analyst.eval.financebench import Evidence, Question
from filings_analyst.eval.metrics import parse_single_number

DEFAULT_PATH = Path("data/golden/stage2-golden.jsonl")
CATEGORIES = ("single_fact", "multi_year", "cross_company", "table_arithmetic", "unanswerable", "narrative", "notes_table")
# Text-grounded categories (data/golden/stage2-golden-text.jsonl): golds read from filing prose or note/MD&A tables, not XBRL.
TEXT_CATEGORIES = ("narrative", "notes_table")
UNANSWERABLE = "UNANSWERABLE"
_FIELDS = ("id", "category", "question", "answer", "answerable", "companies", "fiscal_years", "evidence", "derivation", "verification")
_EVIDENCE_FIELDS = ("doc_name", "accession", "unit", "citation", "quote", "url")
VERIFICATION_METHODS = ("xbrl+text", "absence", "reading")


_DOC_NAME = re.compile(r"[\w.\-]+")


def _check_doc_name(name: object, where: str) -> None:
    if not isinstance(name, str) or not _DOC_NAME.fullmatch(name) or ".." in name:
        raise ValueError(f"{where}: unsafe doc_name {name!r}")


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    d: dict = {}
    for key, value in pairs:
        if key in d:
            raise ValueError(f"duplicate JSON key {key!r}")
        d[key] = value
    return d


@dataclass(frozen=True)
class GoldEvidence:
    doc_name: str
    accession: str
    unit: int
    citation: str
    quote: str
    url: str
    header: str = ""


@dataclass(frozen=True)
class GoldenQuestion:
    id: str
    category: str
    question: str
    answer: str
    answerable: bool
    value: str | None  # exact numeric gold before display rounding, or None
    unit: str | None  # "USD" | "USD/share" | "percent" | "ratio"
    scale: str | None  # "millions" | "units"
    companies: tuple[dict, ...]
    fiscal_years: tuple[int, ...]
    evidence: tuple[GoldEvidence, ...]
    derivation: str
    verification: dict
    unanswerable_kind: str | None = None  # out_of_window | outside_company | not_reported (unanswerable rows only)
    answer_variants: tuple[str, ...] = ()  # free-text golds only: equivalent wordings, for reviewers (the judge sees `answer`)


def _row(raw: dict, where: str) -> GoldenQuestion:
    for f in _FIELDS:
        if f not in raw:
            raise ValueError(f"{where}: missing field {f!r}")
    if raw["category"] not in CATEGORIES:
        raise ValueError(f"{where}: unknown category {raw['category']!r}")
    answerable = raw["answerable"]
    if not isinstance(answerable, bool) or answerable != (raw["category"] != "unanswerable"):
        raise ValueError(f"{where}: answerable must be a bool, false exactly for the unanswerable category")
    if raw["verification"].get("method") not in VERIFICATION_METHODS:
        raise ValueError(f"{where}: verification.method must be one of {VERIFICATION_METHODS}")
    ev = []
    for e in raw["evidence"]:
        for f in _EVIDENCE_FIELDS:
            if f not in e:
                raise ValueError(f"{where}: evidence missing {f!r}")
        _check_doc_name(e["doc_name"], where)
        if not isinstance(e["unit"], int) or e["unit"] < 0:
            raise ValueError(f"{where}: evidence unit must be a non-negative int")
        ev.append(GoldEvidence(e["doc_name"], e["accession"], e["unit"], e["citation"], e["quote"], e["url"], e.get("header", "")))
    if answerable:
        if not ev:
            raise ValueError(f"{where}: an answerable question needs evidence")
        if raw.get("value") is not None and parse_single_number(raw["answer"]) is None:
            raise ValueError(f"{where}: numeric gold {raw['answer']!r} does not parse as one number")
        if raw.get("value") is None and raw["category"] in TEXT_CATEGORIES and parse_single_number(raw["answer"]) is not None:
            # the scorer grades any gold that parses as one number numerically; a free-text gold must go to the judge
            raise ValueError(f"{where}: free-text gold {raw['answer']!r} parses as one number; give value/unit/scale or reword")
    elif raw["answer"] != UNANSWERABLE:
        raise ValueError(f"{where}: unanswerable gold must be {UNANSWERABLE!r}")
    variants = raw.get("answer_variants", [])
    if not isinstance(variants, list) or not all(isinstance(v, str) and v for v in variants):
        raise ValueError(f"{where}: answer_variants must be a list of non-empty strings")
    if variants and raw.get("value") is not None:
        raise ValueError(f"{where}: answer_variants are for free-text golds (value null) only")
    return GoldenQuestion(
        raw["id"], raw["category"], raw["question"], raw["answer"], answerable, raw.get("value"), raw.get("unit"), raw.get("scale"),
        tuple(raw["companies"]), tuple(raw["fiscal_years"]), tuple(ev), raw["derivation"], raw["verification"],
        raw.get("unanswerable_kind"), tuple(variants),
    )


def load_golden(path: Path = DEFAULT_PATH) -> list[GoldenQuestion]:
    out: list[GoldenQuestion] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            raw = json.loads(line, object_pairs_hook=_no_duplicate_keys)
            q = _row(raw, f"{path}:{n} ({raw.get('id')})")
            if q.id in seen:
                raise ValueError(f"{path}:{n}: duplicate id {q.id}")
            seen.add(q.id)
            out.append(q)
    return out


def as_questions(golden: list[GoldenQuestion]) -> list[Question]:
    """``financebench.Question`` views: evidence pages are (doc_name, citation unit); question_type is the category."""
    out = []
    for g in golden:
        ev = tuple(Evidence(e.doc_name, e.unit, e.quote) for e in g.evidence)
        company = ", ".join(c["name"] for c in g.companies)
        out.append(Question(g.id, company, ev[0].doc_name if ev else "", g.category, None, g.question, g.answer, g.derivation, ev))
    return out


REVIEW_COLUMNS = ("id", "category", "question", "gold", "evidence", "quote", "sec_url", "derivation", "verified_by", "verdict", "note")


def review_rows(golden: list[GoldenQuestion]) -> list[dict]:
    rows = []
    for g in golden:
        rows.append({
            "id": g.id, "category": g.category, "question": g.question, "gold": g.answer,
            "evidence": " ; ".join(e.citation for e in g.evidence),
            "quote": " ; ".join(f"[{e.header}] {e.quote}" if e.header else e.quote for e in g.evidence),
            "sec_url": " ".join(dict.fromkeys(e.url for e in g.evidence)), "derivation": g.derivation,
            "verified_by": g.verification.get("method", ""), "verdict": "", "note": "",
        })
    return rows


def write_review_csv(golden: list[GoldenQuestion], path: Path) -> None:
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        w.writeheader()
        w.writerows(review_rows(golden))


def write_review_html(golden: list[GoldenQuestion], path: Path) -> None:
    """A static page: one card per question with the quote, the filing link and an empty verdict box (print or fill
    the CSV; the page itself stores nothing)."""
    esc = html.escape
    cards = []
    for g in golden:
        ev = "".join(
            f"<li><a href='{esc(e.url)}' target='_blank' rel='noopener'>{esc(e.citation)}</a>"
            + (f"<div class='hdr'>{esc(e.header)}</div>" if e.header else "") + f"<blockquote>{esc(e.quote)}</blockquote></li>"
            for e in g.evidence
        ) or "<li class='none'>No evidence by design (unanswerable).</li>"
        cards.append(
            f"<section id='{esc(g.id)}'><h2>{esc(g.id)} <span class='cat'>{esc(g.category)}</span></h2>"
            f"<p class='q'>{esc(g.question)}</p><p class='gold'>Gold: <b>{esc(g.answer)}</b>"
            + (f" <span class='cat'>(also: {esc('; '.join(g.answer_variants))})</span>" if g.answer_variants else "")
            + f"</p><ul>{ev}</ul>"
            f"<details><summary>How the gold was derived</summary><p>{esc(g.derivation)}</p></details>"
            f"<p class='verdict'>Verdict: correct / wrong / unclear ________</p></section>"
        )
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Golden set review</title>
<style>
:root{{--bg:#fff;--fg:#1b1b1b;--muted:#666;--line:#ddd;--accent:#0b5cad}}
@media (prefers-color-scheme:dark){{
:root{{--bg:#151515;--fg:#e8e8e8;--muted:#aaa;--line:#333;--accent:#7ab4ff}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:60rem;margin:0 auto;padding:1rem}}
section{{border-top:1px solid var(--line);padding:.8rem 0}} h2{{font-size:1rem;margin:0}} .cat{{color:var(--muted);font-weight:400}}
.q{{font-size:1.05rem}}
blockquote{{margin:.3rem 0;padding:.3rem .6rem;border-left:3px solid var(--line);
font-family:ui-monospace,monospace;font-size:.85rem;overflow-wrap:anywhere}}
.hdr{{color:var(--muted);font-size:.8rem;font-family:ui-monospace,monospace}}
a{{color:var(--accent)}} .verdict{{color:var(--muted)}}
</style></head><body><h1>Stage 2 golden set: hand check</h1>
<p>{len(golden)} questions. For each: open the filing, find the quoted row (Ctrl+F on a number), confirm the gold,
and record the verdict in <code>review.csv</code>.</p>
{''.join(cards)}</body></html>"""
    Path(path).write_text(page, encoding="utf-8")
