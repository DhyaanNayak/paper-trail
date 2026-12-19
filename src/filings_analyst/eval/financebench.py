"""FinanceBench dataset loading (read-only, untrusted input).

Page-index convention: ``evidence_page_num`` is 0-indexed and equals the pypdf
``PdfReader.pages`` index. Everywhere in this package a page is identified by
``PageKey = (doc_name, page)`` using that 0-indexed convention.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

PageKey = tuple[str, int]

# Checked against pypdf text vs evidence_text_full_page on 8 questions: mean token
# overlap for pypdf index n-1 / n / n+1 = 0.21 / 0.98 / 0.29, so n is 0-indexed.
EVIDENCE_PAGE_BASE = 0

QUESTION_FILE = Path("data") / "financebench_open_source.jsonl"
DOCUMENT_FILE = Path("data") / "financebench_document_information.jsonl"
PDF_DIR = Path("pdfs")

_DOC_NAME = re.compile(r"[\w.\-]+")
_QUESTION_FIELDS = (
    "financebench_id", "company", "doc_name", "question_type", "question", "answer", "evidence",
)
# question_reasoning and justification are null on 50 rows each in the public data, so optional.
_EVIDENCE_FIELDS = ("evidence_text", "doc_name", "evidence_page_num")
_DOCUMENT_FIELDS = ("doc_name", "company", "gics_sector", "doc_type", "doc_period", "doc_link")


@dataclass(frozen=True)
class Evidence:
    doc_name: str
    page: int  # 0-indexed, see module docstring
    text: str

    @property
    def key(self) -> PageKey:
        return (self.doc_name, self.page)


@dataclass(frozen=True)
class Question:
    id: str
    company: str
    doc_name: str
    question_type: str
    question_reasoning: str | None
    question: str
    answer: str
    justification: str | None
    evidence: tuple[Evidence, ...]

    @property
    def gold_pages(self) -> frozenset[PageKey]:
        return frozenset(e.key for e in self.evidence)


@dataclass(frozen=True)
class Document:
    doc_name: str
    company: str
    gics_sector: str
    doc_type: str
    doc_period: int
    doc_link: str


def pdf_path(root: Path, doc_name: str) -> Path:
    return root / PDF_DIR / f"{doc_name}.pdf"


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    d: dict = {}
    for key, value in pairs:
        if key in d:
            raise ValueError(f"duplicate JSON key {key!r}")
        d[key] = value
    return d


def _check_doc_name(name: object, where: str) -> None:
    if not isinstance(name, str) or not _DOC_NAME.fullmatch(name) or ".." in name:
        raise ValueError(f"{where}: unsafe doc_name {name!r}")


def _read_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=_no_duplicate_keys)
            except ValueError as e:
                raise ValueError(f"{path}:{n}: {e}") from e
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{n}: row is not an object")
            rows.append(row)
    return rows


def _require(row: dict, fields: tuple[str, ...], where: str) -> None:
    for name in fields:
        if row.get(name) is None:
            raise ValueError(f"{where}: missing field {name!r}")


def _evidence(raw: dict, where: str) -> Evidence:
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: evidence item is not an object")
    _require(raw, _EVIDENCE_FIELDS, where)
    _check_doc_name(raw["doc_name"], where)
    page = raw["evidence_page_num"]
    if not isinstance(page, int) or isinstance(page, bool) or page < 0:
        raise ValueError(f"{where}: evidence_page_num must be a non-negative int, got {page!r}")
    return Evidence(doc_name=raw["doc_name"], page=page, text=raw["evidence_text"])


def load_questions(root: Path) -> list[Question]:
    root = Path(root)
    questions = []
    seen: set[str] = set()
    for n, row in enumerate(_read_rows(root / QUESTION_FILE), 1):
        where = f"question row {n}"
        _require(row, _QUESTION_FIELDS, where)
        qid = row["financebench_id"]
        where = f"question {qid}"
        if qid in seen:
            raise ValueError(f"{where}: duplicate id")
        seen.add(qid)
        _check_doc_name(row["doc_name"], where)
        if not isinstance(row["evidence"], list):
            raise ValueError(f"{where}: evidence must be a list, got {type(row['evidence']).__name__}")
        if not row["evidence"]:
            raise ValueError(f"{where}: empty evidence")
        evidence = tuple(_evidence(e, f"{where} evidence") for e in row["evidence"])
        for doc_name in {row["doc_name"], *(e.doc_name for e in evidence)}:
            if not pdf_path(root, doc_name).is_file():
                raise ValueError(f"{where}: missing PDF {pdf_path(root, doc_name)}")
        questions.append(Question(
            id=qid, company=row["company"], doc_name=row["doc_name"],
            question_type=row["question_type"], question_reasoning=row.get("question_reasoning"),
            question=row["question"], answer=str(row["answer"]),
            justification=row.get("justification"), evidence=evidence,
        ))
    return questions


def load_documents(root: Path) -> list[Document]:
    root = Path(root)
    documents = []
    for n, row in enumerate(_read_rows(root / DOCUMENT_FILE), 1):
        where = f"document row {n}"
        _require(row, _DOCUMENT_FIELDS, where)
        _check_doc_name(row["doc_name"], where)
        if not isinstance(row["doc_period"], int):
            raise ValueError(f"{where}: doc_period must be int, got {row['doc_period']!r}")
        documents.append(Document(**{name: row[name] for name in _DOCUMENT_FIELDS}))
    return documents
