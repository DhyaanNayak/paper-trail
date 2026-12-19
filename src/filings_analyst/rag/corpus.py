"""PDF -> per-page text -> fixed-size chunks. Pages are 0-indexed (pypdf), matching the eval."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class Chunk:
    doc_name: str
    page: int
    idx: int
    text: str
    section: str = ""
    kind: str = "text"
    context: str = ""  # a field, not part of ``text``, so a later variant can swap it
    # Access metadata (``rag.access``): owner tenant, permission groups inside it (empty: whole tenant), and the
    # accession of an amendment that supersedes this filing (empty: current). Defaults = public, current filing.
    tenant: str = "public"
    acl: tuple[str, ...] = ()
    superseded_by: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.acl, tuple):  # JSON round-trips give a list; keep the dataclass hashable
            object.__setattr__(self, "acl", tuple(self.acl))

    @property
    def id(self) -> str:
        return f"{self.doc_name}:{self.page}:{self.idx}"

    @property
    def embedded_text(self) -> str:
        return f"{self.context}\n{self.text}" if self.context else self.text


def extract_pages(pdf_path: Path) -> list[str]:
    """Text of each page; list index == 0-based page number."""
    return [page.extract_text() or "" for page in PdfReader(pdf_path).pages]


def load_pages(pdf_path: Path, doc_name: str, cache_dir: Path) -> list[str]:
    """``extract_pages`` with the result cached at ``<cache>/pages/<doc_name>.jsonl``."""
    cached = Path(cache_dir) / "pages" / f"{doc_name}.jsonl"
    if cached.exists():
        with cached.open(encoding="utf-8") as f:
            return [json.loads(line)["text"] for line in f if line.strip()]
    pages = extract_pages(pdf_path)
    cached.parent.mkdir(parents=True, exist_ok=True)
    tmp = cached.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for n, text in enumerate(pages):
            f.write(json.dumps({"page": n, "text": text}, ensure_ascii=False) + "\n")
    tmp.replace(cached)
    return pages


def windows(raw: str, size: int, overlap: int) -> list[tuple[int, str]]:
    """Whitespace-normalized fixed character windows as (window number, text); empty windows skipped."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError(f"need size > 0 and 0 <= overlap < size, got size={size} overlap={overlap}")
    text = " ".join(raw.split())
    out: list[tuple[int, str]] = []
    for idx, start in enumerate(range(0, len(text), size - overlap)):
        window = text[start:start + size].strip()
        if window:
            out.append((idx, window))
        if start + size >= len(text):
            break
    return out


def chunk_pages(doc_name: str, pages: list[str], size: int = 1500, overlap: int = 200) -> list[Chunk]:
    """Fixed character windows inside one page; whitespace-normalized, empty windows skipped."""
    return [Chunk(doc_name, page, idx, window) for page, raw in enumerate(pages) for idx, window in windows(raw, size, overlap)]
