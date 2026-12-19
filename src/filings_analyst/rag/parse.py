"""Docling conversion -> cached element stream at ``<cache>/docling/<doc_name>.jsonl``.

One JSON element per line in reading order: ``{"page": int (0-based), "kind": heading|text|table|caption,
"level": int|null, "text": str}``. Tables are markdown. Pages match the pypdf pages of ``corpus.load_pages``.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from filings_analyst.rag import corpus

try:
    import resource  # Unix only; used for the peak-RSS diagnostic
except ImportError:  # Windows
    resource = None

KINDS = ("heading", "text", "table", "caption")
_TEXT_LABELS = {"text", "paragraph", "list_item", "footnote", "code", "formula", "reference"}


@dataclass(frozen=True)
class Element:
    page: int
    kind: str
    level: int | None
    text: str


def elements_path(cache_dir: Path, doc_name: str) -> Path:
    return Path(cache_dir) / "docling" / f"{doc_name}.jsonl"


def make_converter():
    """Docling PDF converter with OCR off (the PDFs have a text layer)."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions(do_ocr=False)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def convert(converter, pdf_path: Path, n_pages: int) -> list[Element]:
    """Docling items in reading order; page_no is 1-based there, so shift and check against the pypdf count."""
    doc = converter.convert(pdf_path).document
    out: list[Element] = []
    for item, _ in doc.iterate_items():
        label = str(getattr(item.label, "value", item.label))
        if label in ("section_header", "title"):
            kind, level = "heading", (item.level if label == "section_header" else 0)
        elif label == "table":
            kind, level = "table", None
        elif label == "caption":
            kind, level = "caption", None
        elif label in _TEXT_LABELS:
            kind, level = "text", None
        else:
            continue
        if not item.prov:
            raise ValueError(f"{pdf_path.name}: {label} item without a page")
        page = item.prov[0].page_no - 1
        if not 0 <= page < n_pages:
            raise ValueError(f"{pdf_path.name}: Docling page {page} outside the {n_pages} pypdf pages")
        text = item.export_to_markdown(doc=doc) if kind == "table" else item.text
        if text.strip():
            out.append(Element(page, kind, level, text.strip()))
    return out


def write_elements(path: Path, elements: list[Element]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for e in elements:
            f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_elements(path: Path) -> list[Element]:
    with path.open(encoding="utf-8") as f:
        return [Element(**json.loads(line)) for line in f if line.strip()]


def load_cached_elements(doc_name: str, cache_dir: Path) -> list[Element]:
    path = elements_path(cache_dir, doc_name)
    if not path.exists():
        raise SystemExit(f"no Docling elements for {doc_name} in {cache_dir}: run `fa-rag parse` first")
    return read_elements(path)


def parse_doc(converter, pdf_path: Path, doc_name: str, cache_dir: Path) -> tuple[bool, float, int]:
    """Convert and cache one doc unless cached. Returns (converted, seconds, pypdf pages)."""
    n_pages = len(corpus.load_pages(pdf_path, doc_name, cache_dir))
    path = elements_path(cache_dir, doc_name)
    if path.exists():
        return False, 0.0, n_pages
    start = time.monotonic()
    write_elements(path, convert(converter, pdf_path, n_pages))
    return True, time.monotonic() - start, n_pages


_worker_converter = None


def _parse_in_worker(job: tuple[Path, str], cache_dir: Path) -> tuple[str, bool, float, int, float]:
    """One doc in a pool worker (its converter is built once per process); also its peak RSS so far in MB."""
    global _worker_converter
    if _worker_converter is None:
        _worker_converter = make_converter()
    pdf_path, doc_name = job
    converted, secs, pages = parse_doc(_worker_converter, pdf_path, doc_name, cache_dir)
    if resource is None:
        return doc_name, converted, secs, pages, 0.0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    return doc_name, converted, secs, pages, rss / (1024 * 1024 if sys.platform == "darwin" else 1024)


def parse_docs(jobs: list[tuple[Path, str]], cache_dir: Path, workers: int) -> Iterator[tuple[str, bool, float, int, float]]:
    """(doc_name, converted, seconds, pages, worker peak RSS MB) per doc, in input order, over ``workers`` processes."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(_parse_in_worker, jobs, [cache_dir] * len(jobs))
