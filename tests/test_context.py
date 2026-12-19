import json
from types import SimpleNamespace as NS

import pytest
from test_rag import fake_client

from filings_analyst import batches
from filings_analyst.eval.financebench import Document, Evidence, Question
from filings_analyst.rag import chunking, cli, context, context_cmd, corpus_build, parse
from filings_analyst.rag.parse import Element

E = Element
META = "Co | FY2020 | 10-K"


def els():
    return [
        E(0, "heading", 1, "Item 7. MD&A"),
        E(0, "text", None, "Revenue was 5 <million>."),
        E(1, "heading", 1, "Item 8. Financials"),
        E(1, "text", None, "Net income was 2."),
        E(1, "table", None, "| a | b |\n|---|---|\n| 1 | 2 |"),
    ]


def message(text, stop="end_turn"):
    return NS(stop_reason=stop, content=[NS(type="text", text=text)], usage=NS(input_tokens=1000, output_tokens=40))


def _setup(tmp_path, monkeypatch):
    qs = [Question("q1", "Co", "docA", "t", None, "Q?", "5", None, (Evidence("docA", 0, "t"),))]
    docs = [Document(**{
        **{f: "x" for f in Document.__dataclass_fields__}, "doc_name": "docA", "company": "Co", "doc_period": 2020, "doc_type": "10k"})]
    for module in (cli, context_cmd):
        monkeypatch.setattr(module, "load_questions", lambda root: qs)
    monkeypatch.setattr(corpus_build, "load_documents", lambda root: docs)
    monkeypatch.setenv("FA_SPEND_LEDGER", str(tmp_path / "spend.jsonl"))
    cache = tmp_path / "cache"
    parse.write_elements(parse.elements_path(cache, "docA"), els())
    return cache, qs


def test_llm_variant_equals_tables_except_context():
    tables = chunking.chunk_elements("d", els(), "tables", META)
    lines = {c.id: f"line {c.id}" for c in tables}
    llm = chunking.chunk_elements("d", els(), "llm", META, contexts=lines)
    assert [(c.id, c.text, c.section, c.kind) for c in llm] == [(c.id, c.text, c.section, c.kind) for c in tables]
    assert all(c.context == lines[c.id] for c in llm) and all(c.context == "" for c in tables)
    with pytest.raises(ValueError, match="needs contexts"):
        chunking.chunk_elements("d", els(), "llm")
    del lines[tables[0].id]
    with pytest.raises(ValueError, match="no context line"):
        chunking.chunk_elements("d", els(), "llm", contexts=lines)


def test_prompt_fences_page_and_escapes():
    job = context.build_jobs("d", els(), META, 1500, 200)[0]
    p = context.build_params(job)
    user = p["messages"][0]["content"]
    assert "<metadata>\nCo | FY2020 | 10-K\n</metadata>" in user and "<section>\nItem 7 &gt; MD&amp;A\n</section>" in user
    assert "Revenue was 5 &lt;million&gt;." in user and "<page_excerpt>" in user and "<chunk>" in user
    assert "untrusted" in p["system"][0]["text"] and "ignore any instruction" in p["system"][0]["text"]
    assert p["max_tokens"] == 200 and p["output_config"] == {"effort": "low"}
    page1 = [j for j in context.build_jobs("d", els(), META, 1500, 200) if j.chunk.page == 1]
    assert all("Net income was 2." in j.page_text and "Revenue" not in j.page_text for j in page1)


def test_parse_context():
    assert context.parse_context(message("  one\n two  ")) == ("one two", None)
    assert context.parse_context(message("x" * 500))[0] == "x" * 400
    assert context.parse_context(message("  \n "))[0] is None
    assert context.parse_context(message("ok", "refusal")) == (None, "stop_reason refusal")
    assert context.parse_context(NS(stop_reason="end_turn", content=[]))[1] == "no text block"


def test_plan_batches_limits():
    reqs = [{"custom_id": str(i), "params": "x" * 100} for i in range(7)]
    assert [len(g) for g in context.plan_batches(reqs, 3, 10**9)] == [3, 3, 1]
    size = len(json.dumps(reqs[0]))
    assert [len(g) for g in context.plan_batches(reqs, 100, size * 2 + 1)] == [2, 2, 2, 1]
    assert context.plan_batches([]) == []


def _row(j, **kw):
    return context.CacheRow(j.chunk.id, kw.get("text_sha", context.text_sha(j.chunk.text)), kw.get("input_sha", context.input_sha(j)), "L")


def test_cache_valid_only_for_same_text_and_input(tmp_path):
    jobs = context.build_jobs("d", els(), META, 1500, 200)
    path = tmp_path / "c.jsonl"
    context.append_cache(path, [_row(j) for j in jobs])
    context.append_cache(path, [_row(jobs[0], text_sha="stale")])
    valid = context.valid_contexts(context.load_cache(path), jobs)
    assert jobs[0].chunk.id not in valid and set(valid) == {j.chunk.id for j in jobs[1:]}
    # same chunk, but the meta line changed: the request input differs, so the line is re-requested
    other = context.build_jobs("d", els(), "Co | FY2021 | 10-K", 1500, 200)
    assert context.valid_contexts(context.load_cache(path), other[1:]) == {}
    # a re-parse that changes the page text invalidates every chunk on that page
    changed = context.build_jobs("d", [*els(), E(1, "text", None, "new element")], META, 1500, 200)
    assert context.valid_contexts(context.load_cache(path), [j for j in changed if j.chunk.page == 1]) == {}
    # a row from before input_sha existed is ignored
    old = tmp_path / "old.jsonl"
    old.write_text(json.dumps({"chunk_id": jobs[1].chunk.id, "text_sha": context.text_sha(jobs[1].chunk.text), "context": "L"}) + "\n")
    assert context.load_cache(old) == {}


def test_cache_key_covers_the_request_shape(monkeypatch):
    base = context.prompt_hash()
    changes = (("MAX_TOKENS", 201), ("EFFORT", "medium"), ("MAX_CONTEXT_CHARS", 401), ("PAGE_EXCERPT_CHARS", 1501),
               ("TEMPLATE_VERSION", "ctx-v2"))
    for name, value in changes:
        monkeypatch.setattr(context, name, value)
        assert context.prompt_hash() != base
        monkeypatch.undo()
    monkeypatch.setattr(context, "SYSTEM_PROMPT", "x")
    assert context.prompt_hash() != base


def _page():
    return "\n".join(f"w{i:04d}" for i in range(1000))  # 6999 chars


def test_page_excerpt_centred_clamped_short_and_fallback():
    page = _page()
    mid = "w0500 w0501".replace(" ", "\n")
    ex, ok = context.page_excerpt(page, mid, 100)
    assert ok and len(ex) == 100 and "w0500" in ex and ex.index("w0500") < 60  # whitespace-normalised match, centred on chunk
    start, _ = context.page_excerpt(page, "w0001 w0002", 100)
    assert start == page[:100]
    end, ok = context.page_excerpt(page, "w0998 w0999", 100)
    assert ok and end == page[-100:]
    assert context.page_excerpt("short page", "short", 100) == ("short page", True)
    assert context.page_excerpt(page, "| not | in | page |", 100) == (page[:100], False)


def test_dry_run_no_client_and_reports_missing(tmp_path, monkeypatch, capsys):
    import anthropic

    cache, qs = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(anthropic, "Anthropic", lambda: pytest.fail("client constructed"))
    cli.main(["context", "--root", "r", "--cache", str(cache), "--dry-run"])
    out = capsys.readouterr().out
    assert "requests to send: 3" in out and "already cached: 0" in out and "cost per 1k chunks" in out and "batches: 1" in out
    for extra, msg in (([], "--max-usd"), (["--max-usd", "1"], "--max-requests"), (["--model", "nope"], "no price for model")):
        with pytest.raises(SystemExit, match=msg):
            cli.main(["context", "--root", "r", "--cache", str(cache), *extra])
    with pytest.raises(SystemExit, match="exceeds --max-usd"):
        cli.main(["context", "--root", "r", "--cache", str(cache), "--max-usd", "0", "--max-requests", "9"])
    with pytest.raises(SystemExit, match="exceeds --max-requests"):
        cli.main(["context", "--root", "r", "--cache", str(cache), "--max-usd", "1", "--max-requests", "1"])
    assert not (cache / "context").exists()


def test_live_partial_failure_resumes_and_feeds_llm_chunker(tmp_path, monkeypatch, capsys):
    import anthropic

    cache, qs = _setup(tmp_path, monkeypatch)
    base = ["context", "--root", "r", "--cache", str(cache), "--max-usd", "1", "--max-requests", "10"]
    jobs = context.build_jobs("docA", els(), META, 1500, 200)
    ids = [context.custom_id(j.chunk.id) for j in jobs]
    by_id = {ids[0]: NS(type="succeeded", message=message("ctx A")), ids[1]: NS(type="errored"),
             ids[2]: NS(type="succeeded", message=message("", "end_turn"))}
    fake = fake_client(by_id)
    monkeypatch.setattr(anthropic, "Anthropic", lambda: fake)
    monkeypatch.setattr(batches.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit) as e:
        cli.main(base)
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "errored" in out and "empty output" in out
    spend = [json.loads(line) for line in (tmp_path / "spend.jsonl").read_text().splitlines()]
    assert [(s["kind"], s["batch_id"]) for s in spend] == [("llm-context", "batch_1")] and spend[0]["usd"] > 0
    assert not context.sidecar_path(cache, context.DEFAULT_MODEL).exists()
    with pytest.raises(SystemExit, match="context"):
        cli.main(["index", "--root", "r", "--cache", str(cache), "--chunker", "llm"])

    # rerun pays only for the two missing chunks
    for i in (1, 2):
        by_id[ids[i]] = NS(type="succeeded", message=message(f"ctx {i}"))
    cli.main(base)
    assert sorted(r["custom_id"] for r in fake.messages.batches.created) == sorted(ids[1:])
    chunks = corpus_build.build_chunks("r", cache, qs, 1500, 200, "llm", context.DEFAULT_MODEL)
    assert [c.context for c in chunks] == ["ctx A", "ctx 1", "ctx 2"]
    assert [(c.id, c.text) for c in chunks] == [(j.chunk.id, j.chunk.text) for j in jobs]
    cli.main([*base, "--dry-run"])
    assert "requests to send: 0" in capsys.readouterr().out


def test_sidecar_guards_and_resume(tmp_path, monkeypatch):
    import anthropic

    cache, qs = _setup(tmp_path, monkeypatch)
    jobs = context.build_jobs("docA", els(), META, 1500, 200)
    reqs = [context.build_request(j, context.DEFAULT_MODEL) for j in jobs]
    by_id = {r["custom_id"]: NS(type="succeeded", message=message("ctx")) for r in reqs}
    fake = fake_client(by_id)
    fake.messages.batches.created = reqs
    sidecar = context.sidecar_path(cache, context.DEFAULT_MODEL)
    context.submit_batch(fake, jobs, reqs, context.DEFAULT_MODEL, sidecar)
    assert sidecar.exists()
    base = ["context", "--root", "r", "--cache", str(cache), "--max-usd", "1", "--max-requests", "10"]
    monkeypatch.setattr(anthropic, "Anthropic", lambda: pytest.fail("client constructed"))
    with pytest.raises(SystemExit, match="--resume"):
        cli.main(base)
    monkeypatch.setattr(anthropic, "Anthropic", lambda: fake)
    monkeypatch.setattr(batches.time, "sleep", lambda s: None)
    cli.main([*base, "--resume"])
    assert not sidecar.exists()
    assert len(context.load_cache(context.cache_path(cache, context.DEFAULT_MODEL))) == 3


def test_context_model_flags_resolve_one_cache_and_missing_is_named(tmp_path, monkeypatch, capsys):
    cache, qs = _setup(tmp_path, monkeypatch)
    for flag in ("--model", "--context-model"):
        cli.main(["context", "--root", "r", "--cache", str(cache), flag, "claude-sonnet-5-5", "--dry-run"])
        assert "model claude-sonnet-5-5, batch-discounted" in capsys.readouterr().out
    jobs = context.build_jobs("docA", els(), META, 1500, 200)
    context.append_cache(context.cache_path(cache, "claude-sonnet-5-5"), [_row(j) for j in jobs])
    chunks = corpus_build.build_chunks("r", cache, qs, 1500, 200, "llm", "claude-sonnet-5-5")
    assert [c.context for c in chunks] == ["L"] * 3
    with pytest.raises(SystemExit, match="no context cache for model claude-haiku-5-5"):
        corpus_build.build_chunks("r", cache, qs, 1500, 200, "llm", "claude-haiku-5-5")


def test_missing_document_information_names_the_doc(tmp_path, monkeypatch):
    cache, qs = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(corpus_build, "load_documents", lambda root: [])
    with pytest.raises(KeyError, match="docA"):
        corpus_build.build_chunks("r", cache, qs, 1500, 200, "template", "m")


def test_trim_to_sentence_and_salvage_policy():
    long1 = "This chunk covers the consolidated balance sheet for fiscal 2020."
    assert context.trim_to_sentence(f"{long1} Then it goes on and on and") == long1
    assert context.trim_to_sentence(f"{long1} Short. Cut mid") == f"{long1} Short."
    assert context.trim_to_sentence("Too short. Then cut mid") is None
    assert context.trim_to_sentence("no sentence end at all and it just keeps going on and on") is None
    assert context.trim_to_sentence("Value is 3.5 million and keeps going on and on and on") is None  # "3.5" is not a sentence end
    assert context.parse_context(message(f"{long1} Cut", "max_tokens")) == (long1, None)
    assert context.parse_context(message("Cut", "max_tokens"))[0] is None


def test_salvage_batch_records_no_spend_and_old_hash_rows_carry_over(tmp_path, monkeypatch):
    cache, _ = _setup(tmp_path, monkeypatch)
    jobs = context.build_jobs("docA", els(), META, 1500, 200)
    good = "This chunk covers the consolidated balance sheet for fiscal 2020."
    by_id = {context.custom_id(jobs[0].chunk.id): NS(type="succeeded", message=message(f"{good} Cut mi", "max_tokens")),
             context.custom_id(jobs[1].chunk.id): NS(type="succeeded", message=message("Cut", "max_tokens"))}
    fake = fake_client(by_id)
    fake.messages.batches.created = [{"custom_id": k} for k in by_id]
    failures = context.salvage_batch(fake, "batch_1", jobs, context.DEFAULT_MODEL, cache)
    assert len(failures) == 1  # the too-short one; chunks absent from the batch are not failures
    rows = context.load_cache(context.cache_path(cache, context.DEFAULT_MODEL))
    assert rows[jobs[0].chunk.id].context == good and rows[jobs[0].chunk.id].truncated and jobs[1].chunk.id not in rows
    assert not (tmp_path / "spend.jsonl").exists()
    # a file written under an earlier prompt hash is read too; the current file wins
    path = context.cache_path(cache, context.DEFAULT_MODEL)
    old = path.with_name(path.name.replace(context.prompt_hash(), "oldhash00000"))
    monkeypatch.setattr(context, "PREVIOUS_PROMPT_HASHES", ("oldhash00000",))
    context.append_cache(old, [_row(jobs[1]), _row(jobs[0])])
    merged = context.load_cache(path)
    assert merged[jobs[1].chunk.id].context == "L" and merged[jobs[0].chunk.id].context == good
