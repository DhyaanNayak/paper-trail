"""Build the chunk list for a chunking variant: the one place docs, metadata and context lines meet chunking."""

from __future__ import annotations

from pathlib import Path

from filings_analyst.eval.financebench import Question, load_documents, pdf_path
from filings_analyst.rag import chunking, context, corpus, parse


def doc_names(questions: list[Question]) -> list[str]:
    return sorted({n for q in questions for n in (q.doc_name, *(e.doc_name for e in q.evidence))})


def load_metas(root: Path, names: list[str]) -> dict[str, str]:
    """doc name -> template meta line ("company | FYyear | form"); a doc without document information is a KeyError."""
    docs = {d.doc_name: d for d in load_documents(root)}
    metas = {}
    for n in names:
        if n not in docs:
            raise KeyError(f"no document information for doc {n!r}")
        metas[n] = chunking.template_meta(docs[n].company, docs[n].doc_period, docs[n].doc_type)
    return metas


def build_chunks(
    root: Path, cache: Path, questions: list[Question], size: int, overlap: int, chunker: str, context_model: str, min_chars: int = 0,
) -> list[corpus.Chunk]:
    """Chunks of every referenced doc under ``chunker``. ``llm`` reads the context cache of ``context_model``.
    ``min_chars`` > 0 merges small chunks (see ``chunking.merge_small_chunks``); not for ``llm`` (context lines key on chunk ids)."""
    if min_chars and chunker in ("naive", "llm"):
        raise SystemExit(f"--min-chars does not apply to the {chunker} chunker")
    names = doc_names(questions)
    metas = load_metas(root, names) if chunker in ("template", "llm") else {}
    cached: dict[str, context.CacheRow] = {}
    fix = f"run `fa-rag context --root {root} --cache {cache} --context-model {context_model}` first"
    if chunker == "llm":
        path = context.cache_path(cache, context_model)
        if not path.exists():
            raise SystemExit(f"no context cache for model {context_model} ({path}): {fix}")
        cached = context.load_cache(path)
    chunks: list[corpus.Chunk] = []
    for name in names:
        if chunker == "naive":
            pages = corpus.load_pages(pdf_path(root, name), name, cache)
            chunks.extend(corpus.chunk_pages(name, pages, size, overlap))
            continue
        elements = parse.load_cached_elements(name, cache)
        if chunker == "llm":
            jobs = context.build_jobs(name, elements, metas[name], size, overlap)
            lines = context.valid_contexts(cached, jobs)
            if len(lines) < len(jobs):
                raise SystemExit(f"{name} has chunks without a context line for model {context_model}: {fix}")
            chunks.extend(chunking.chunk_elements(name, elements, "llm", "", size, overlap, lines))
        else:
            doc_chunks = chunking.chunk_elements(name, elements, chunker, metas.get(name, ""), size, overlap)
            chunks.extend(chunking.merge_small_chunks(doc_chunks, min_chars))
    return chunks
