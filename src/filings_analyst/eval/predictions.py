"""Prediction JSONL contract: one JSON object per line.

    {"financebench_id": str,
     "answer": str | null,
     "abstained": bool,
     "retrieved": [{"doc_name": str, "page": int}, ...],   # rank order, best first
     "cost_usd": float | null,
     "latency_s": float | null,
     "result": {"value", "unit", "scale", "source_call"} | null}   # optional: numeric answers of the tool answerer

``page`` is 0-indexed (pypdf index), see ``financebench``. ``answer`` is graded on its
LAST number (put the final figure last) unless ``result`` is present: then the scorer reads it, never the prose.
NaN/Infinity are rejected anywhere. All keys but ``result`` are required;
unknown keys, wrong types, negative pages/costs/latencies and duplicate ids raise.
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection
from dataclasses import asdict, dataclass
from pathlib import Path

from filings_analyst.eval.financebench import Document, PageKey, Question
from filings_analyst.eval.metrics import NumericResult, parse_result

_KEYS = {"financebench_id", "answer", "abstained", "retrieved", "cost_usd", "latency_s"}
_OPTIONAL_KEYS = {"result"}


@dataclass(frozen=True)
class Prediction:
    id: str
    answer: str | None
    abstained: bool
    retrieved: tuple[PageKey, ...]
    cost_usd: float | None
    latency_s: float | None
    result: NumericResult | None = None


def _opt_nonneg(row: dict, key: str, where: str) -> float | None:
    v = row[key]
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        raise ValueError(f"{where}: {key} must be a non-negative number or null, got {v!r}")
    return float(v)


def parse_prediction(row: object, where: str) -> Prediction:
    if not isinstance(row, dict):
        raise ValueError(f"{where}: row is not an object")
    if not _KEYS <= set(row) <= _KEYS | _OPTIONAL_KEYS:
        raise ValueError(f"{where}: keys must be {sorted(_KEYS)} plus optionally {sorted(_OPTIONAL_KEYS)}, got {sorted(row)}")
    if not isinstance(row["financebench_id"], str):
        raise ValueError(f"{where}: financebench_id must be a string")
    if row["answer"] is not None and not isinstance(row["answer"], str):
        raise ValueError(f"{where}: answer must be a string or null")
    if not isinstance(row["abstained"], bool):
        raise ValueError(f"{where}: abstained must be a bool")
    if not isinstance(row["retrieved"], list):
        raise ValueError(f"{where}: retrieved must be a list")
    pages = []
    for item in row["retrieved"]:
        ok = (
            isinstance(item, dict) and set(item) == {"doc_name", "page"}
            and isinstance(item["doc_name"], str)
            and isinstance(item["page"], int) and not isinstance(item["page"], bool)
            and item["page"] >= 0
        )
        if not ok:
            raise ValueError(f"{where}: bad retrieved item {item!r}; want {{doc_name: str, page: int>=0}}")
        pages.append((item["doc_name"], item["page"]))
    return Prediction(
        id=row["financebench_id"], answer=row["answer"], abstained=row["abstained"],
        retrieved=tuple(pages), cost_usd=_opt_nonneg(row, "cost_usd", where),
        latency_s=_opt_nonneg(row, "latency_s", where),
        result=None if row.get("result") is None else parse_result(row["result"], where),
    )


def _reject_constant(name: str) -> None:
    raise ValueError(f"non-finite JSON constant {name}")


def load_predictions(path: Path, questions: list[Question], documents: Collection[Document]) -> dict[str, Prediction]:
    known = {q.id for q in questions}
    known_docs = {d.doc_name for d in documents}
    preds: dict[str, Prediction] = {}
    with Path(path).open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            where = f"{path}:{n}"
            try:
                row = json.loads(line, parse_constant=_reject_constant)
            except ValueError as e:  # JSONDecodeError is a ValueError
                raise ValueError(f"{where}: invalid JSON: {e}") from e
            p = parse_prediction(row, where)
            for doc_name, page in p.retrieved:
                if doc_name not in known_docs:
                    raise ValueError(f"{where}: retrieved doc_name {doc_name!r} (page {page}) is not a known document")
            if p.id not in known:
                raise ValueError(f"{where}: unknown financebench_id {p.id!r}")
            if p.id in preds:
                raise ValueError(f"{where}: duplicate prediction for {p.id}")
            preds[p.id] = p
    if not preds:
        raise ValueError(f"{path}: no predictions")
    return preds


def oracle_predictions(questions: list[Question]) -> list[Prediction]:
    """Gold pages and gold answers: the sanity-check system."""
    return [
        Prediction(
            id=q.id, answer=q.answer, abstained=False,
            retrieved=tuple(dict.fromkeys(e.key for e in q.evidence)),
            cost_usd=0.0, latency_s=0.0,
        )
        for q in questions
    ]


def write_predictions(path: Path, preds: list[Prediction]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for p in preds:
            row = {
                "financebench_id": p.id, "answer": p.answer, "abstained": p.abstained,
                "retrieved": [{"doc_name": d, "page": n} for d, n in p.retrieved],
                "cost_usd": p.cost_usd, "latency_s": p.latency_s,
            }
            if p.result is not None:
                row["result"] = asdict(p.result)
            f.write(json.dumps(row) + "\n")
