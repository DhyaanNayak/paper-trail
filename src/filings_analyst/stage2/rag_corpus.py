"""The stage 2 corpus seen through the ``fa-rag`` / ``fa-eval`` interfaces (``--corpus stage2``).

Questions are the golden set as ``financebench.Question`` rows (evidence page = citation unit; an unanswerable question
has no evidence). Chunks are the frozen ``template`` / ``--min-chars 300`` chunks of every parsed filing, so the index
built here and by ``python -m filings_analyst.stage2 index`` is the same cache entry (``data/stage2/cache``), separate
from the FinanceBench index in ``data/rag-cache``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from filings_analyst.eval import golden
from filings_analyst.eval.financebench import Question
from filings_analyst.rag.corpus import Chunk
from filings_analyst.stage2 import corpus
from filings_analyst.stage2.companies import BY_KEY

DATA_DIR = Path("data/stage2")
CACHE = DATA_DIR / "cache"
CHUNKER, MIN_CHARS = corpus.CHUNKER, corpus.MIN_CHARS


def questions(golden_path: Path = golden.DEFAULT_PATH) -> list[Question]:
    return golden.as_questions(golden.load_golden(golden_path))


def check_chunking(chunker: str, min_chars: int, size: int = corpus.SIZE, overlap: int = corpus.OVERLAP) -> None:
    """The stage 2 chunks are fixed to the frozen config; any other request is an error, not a silent substitution."""
    if (chunker, min_chars, size, overlap) != (CHUNKER, MIN_CHARS, corpus.SIZE, corpus.OVERLAP):
        raise SystemExit(f"--corpus stage2 is chunked with --chunker {CHUNKER} --min-chars {MIN_CHARS} --size {corpus.SIZE} "
                         f"--overlap {corpus.OVERLAP} only (got {chunker}, {min_chars}, {size}, {overlap})")


def chunks(data_dir: Path | None = None) -> list[Chunk]:
    return corpus.build_chunks(data_dir or DATA_DIR)


def documents(data_dir: Path | None = None) -> list[SimpleNamespace]:
    """Objects with ``doc_name`` (what ``predictions.load_predictions`` checks retrieved pages against)."""
    return [SimpleNamespace(doc_name=d["doc_name"]) for d in corpus.read_docs(data_dir or DATA_DIR)]


def extra_names(doc_names: set[str]) -> dict[str, set[str]]:
    """Company key -> display names, the stage 2 counterpart of FinanceBench's ``company`` metadata (``--aliases meta``)."""
    from filings_analyst.rag.query import company_key

    return {k: {BY_KEY[k].name} for k in {company_key(n) for n in doc_names} if k in BY_KEY}
