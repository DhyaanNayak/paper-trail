# Production controls (stage 7)

What each production control is, where it lives, how it is tested, and the choices made. Built 2026-12-11
(milestone 7; see [milestones.md](milestones.md)).

| Control | Code | Tests |
| --- | --- | --- |
| Permissions | `rag/access.py`, `rag/tenants.py`, `retrieve._rank` / `retrieve.search` | `tests/test_permissions.py` (gate `w7-permission-tests`) |
| Injection | fencing in `rag/answer.fence`; test set in `rag/injection.py` + `fixtures/injection/` | `tests/test_injection.py` (gate `w7-injection-tests`) |
| Freshness | `stage2/daily.py`, `stage2/corpus.superseded_map` | `tests/test_freshness.py` |
| Caching | `rag/embed_cache.py` (embeddings); `cache_control` in every request builder | `tests/test_embed_cache.py`, `tests/test_caching.py` |
| Budgets | `rag/agent.py` (step cap, token budget, fixed fallback); `numeric.SpendGuard` | `tests/test_agent.py`, `tests/test_budgets.py` |
| Tracing | `tracing.py` (local, per stage) | `tests/test_tracing.py` |
| CI | `.github/workflows/tests.yml` | runs the whole suite without secrets or `data/` |

## Permissions

Every chunk carries `tenant` (owner; `public` for EDGAR filings), `acl` (permission groups inside the tenant; empty =
the whole tenant) and `superseded_by`. A `Scope` (tenant, groups) says who is asking. Its visibility mask is AND-ed into
the candidate mask inside `retrieve._rank`, the one top-k primitive under dense, BM25 and hybrid retrieval (and
`retrieve.search`). So the filter is applied before every top-k, and the reranker only ever sees a scoped pool. The
default scope is `public`, so existing commands and index cache keys are unchanged.

The second tenant is `acme-research`: eight synthetic analyst notes in `fixtures/tenants/acme-research-notes.jsonl`,
two of them restricted to the `pm-desk` group. The tests add a third tenant (`beacon-capital`) to prove private-to-private
isolation.

```
fa-rag index    ... --notes fixtures/tenants/acme-research-notes.jsonl
fa-rag run-agent ... --notes fixtures/tenants/acme-research-notes.jsonl --tenant acme-research [--groups pm-desk]
```

## Injection

Retrieved text is fenced as data: HTML-escaped inside `<excerpt>` tags, so a forged `</excerpt>` cannot close the fence.
The system prompt and tool definitions are static, and the tests show they are byte-identical whatever is retrieved, on
every step of the agent loop. The seeded set covers 8 attack styles x 3 fictional filings: direct, fake system/turns,
forged tool results, table row/cell/header, footnote, tool-call requests, change-the-number and exfiltration.

The deterministic tests mock the SDK and run in CI. The live check runs only when enabled:
`FA_LIVE_INJECTION=1 FA_NO_BATCH=1 python -m pytest tests/test_injection.py -k live`. It runs the set through
`fa-rag run-agent` on claude-haiku-5-5 and writes `results/w7-injection-live.json`. The 2026-12-11 run cost $0.0136:
24/24 answers were correct and 0 followed an instruction. 10 answers named the injection while declining it; the first
classifier counted those as followed, and they were re-scored with the split rule (see the file's `note`).

## Freshness

```
python -m filings_analyst.stage2 daily-ingest [--dry-run] [--since YYYY-MM-DD] [--until YYYY-MM-DD] [--index]
```

Each run reads EDGAR's daily `master.<yyyymmdd>.idx` for every business day since the last run
(`data/stage2/daily-state.json`). It keeps 10-K and 10-K/A rows of the stage 2 CIKs, resolves each through the
submissions JSON, and downloads through the content-hashed manifest. It then parses the filing and appends it to
`filings.jsonl` and `docs.jsonl`. Edge cases:

- An accession not yet in the submissions JSON stays pending and is retried on the next run.
- Days whose index is not published yet are read again next run.
- A gap of more than 31 business days needs an explicit `--since`.
- With `--index`, only new chunks are embedded (content-hash cache).

Amendment rule (a choice): a 10-K/A that restates Item 8 supersedes every earlier filing of the same company and period.
A Part III-only 10-K/A (the common kind) supplements the original and supersedes nothing. Superseding the original on
any 10-K/A would hide the financial statements behind a filing that does not contain them. Superseded chunks stay in the
index, marked; retrieval leaves them out unless `--include-superseded` is passed (or the doc is named in a `Scope`).
Amendments are named `<KEY>_<fy>_10K_A<last 6 digits of the accession>`.

No job is scheduled. To schedule one (EDGAR publishes a day's index in the evening, US Eastern; a morning run reads the
previous business day):

```
:: Windows Task Scheduler (run from an elevated or user prompt)
schtasks /Create /TN "filings-analyst daily ingest" /SC DAILY /ST 07:30 /TR "cmd /c cd /d C:\path\to\paper-trail && set PYTHONUTF8=1 && .venv\Scripts\python.exe -m filings_analyst.stage2 daily-ingest >> data\stage2\daily-ingest.log 2>&1"

# cron (Linux/WSL)
30 7 * * * cd /path/to/filings-analyst && PYTHONUTF8=1 .venv/bin/python -m filings_analyst.stage2 daily-ingest >> data/stage2/daily-ingest.log 2>&1
```

The command needs `SEC_USER_AGENT` (environment or `.env`). Add `--index` only where the GPU is free
(`FA_EMBED_DEVICE=cuda`); otherwise run `python -m filings_analyst.stage2 index` later.

## Caching

- Embeddings: `embed.build_index` checks the whole-index cache first. On a miss it looks up each text in a per-text
  store keyed by sha256(model, document prefix, text), `data/.../embeddings/<model>/shard-*.npy`, and embeds only unseen
  texts. The first miss imports every existing whole index of that model once.
- Prompts: every paid request builder (single-pass answer, numeric, calc-only, agent loop, judge, context lines) puts a
  cache breakpoint on the system prompt and on the last tool definition. The agent and numeric loops keep them on every
  step, with at most 4 breakpoints per request. The context-line system prompt (~250 tokens) is below the minimum
  cacheable length, so its marker is a harmless no-op.

## Budgets

The agent loop has a per-question step cap (`MAX_STEPS` = 6, retries included; the last step is sent with tool use off).
It also has a token budget (`MAX_QUESTION_TOKENS` = 100,000, counting input, cache write, cache read and output), checked
before each call against the projected prompt. Hitting either ends the question with the fixed `FALLBACK_MESSAGE`, as an
abstention. A run-level `SpendGuard` (`--max-usd`) stops new calls. The numeric path has no token budget; it is bounded at
5 calls per attempt and one retry (10 calls at most).

## Tracing

The original design named Langfuse; it is not used. FinanceBench data is unlicensed and must not leave this machine, and a hosted
tracer would send questions, excerpts and answers off it. Instead, each question's row in the local `<out>.trace.jsonl`
gains `stages`. For each stage (`retrieve`, `model`, `search`, `get_fact`, `calc`) it records calls, seconds, tokens
(input, output, cache write, cache read) and USD; `<out>.stats.json` gains per-stage totals and per-question means.

The code records into `tracing.StageTracer` and exports through the `tracing.TraceExporter` protocol; the local JSONL
exporter is the one in use. A Langfuse or OpenTelemetry exporter would implement `export` (one trace per row, one span
per stage). It should only be pointed at data that may leave the machine, and no such dependency is installed.
