# Setup and command reference

The full command reference, moved from the README. Commands use `uv run`; where uv is not on PATH,
`.venv/Scripts/python.exe -m <module>` works the same way (for example `python -m filings_analyst.eval.cli score ...`
for `fa-eval score ...`). Set `PYTHONUTF8=1` on Windows.

Back to the [README](../README.md). Results and decisions: [report.md](report.md).

## Evaluation harness

FinanceBench data is cloned into `data/financebench` (gitignored; the upstream repo has no license, so it is never committed):

```
git clone https://github.com/patronus-ai/financebench.git data/financebench
git -C data/financebench checkout --detach cc39aeb
uv run pytest -q                      # unit tests
uv run fa-eval validate               # load 150 questions, open all PDFs, check evidence pages
uv run fa-eval oracle --out preds.jsonl && uv run fa-eval score --predictions preds.jsonl --out results/oracle.json
```

The prediction JSONL contract is documented in `src/filings_analyst/eval/predictions.py`. Structured numeric answers are graded on `result`. The legacy fallback grades the last number in `answer`; free-text golds are counted as `needs_judge`.

Scorer readings: `fa-eval score` is strict by default (a numeric gold's written decimals are its precision; this is the headline). `--gold-padding tolerant` is the opt-in second reading: trailing zeros after the decimal point of a gold are read as padding (`$4321.00` as `$4321`); judge verdicts are unchanged. `python -m filings_analyst.eval.padding_rescore --write` re-scores every ablation row both ways ($0) and stores the `tolerant` column in `results/w8-ablation.json`.

### Judge

Free-text golds (`needs_judge`) are graded by Claude Haiku 5.5 through the Message Batches API. Set `ANTHROPIC_API_KEY` (env or `.env`).

```
uv run fa-eval judge --predictions preds.jsonl --cache data/runs/judgments.jsonl --dry-run   # pending count, no API call
uv run fa-eval judge --predictions preds.jsonl --cache data/runs/judgments.jsonl             # batch, appends to cache
uv run fa-eval score --predictions preds.jsonl --out results/run.json --judgments data/runs/judgments.jsonl
uv run fa-eval judge-sample --predictions preds.jsonl --cache data/runs/judgments.jsonl --n 50 --out labels.csv
uv run fa-eval calibrate --labels labels.csv      # after filling human_verdict (correct|incorrect)
```

Calibrating the judge (does it tell right from wrong?): `perturb` writes a gold/wrong mix plus `preds.jsonl.kinds.json`; judge it as above; then label a blind sample and compare.

```
uv run fa-eval perturb --out data/runs/perturbed.jsonl [--seed 0]    # kinds: gold, numeric, polarity, swap, truncate
uv run fa-eval judge --predictions data/runs/perturbed.jsonl --cache data/runs/judgments.jsonl
uv run fa-eval judge-sample --predictions data/runs/perturbed.jsonl --cache data/runs/judgments.jsonl --stratify kind --kinds data/runs/perturbed.jsonl.kinds.json --blind --out labels.csv
uv run fa-eval calibrate --labels labels.csv --key labels.key.csv     # fill human_verdict first
```

`--blind` hides the judge's verdict (kept in `labels.key.csv`). `calibrate` prints kappa, judge precision/recall for "correct", and agreement per kind; `truncate` is deliberately ambiguous, so your label decides: its per-kind stats measure your labels, not judge quality. Calibration covers free-text answers only (numeric golds are scored deterministically).

Judgments are keyed by sha256(model, prompt version, question, gold, answer), so edited answers are re-judged. `acc(all)` is shown only when every answered question is graded.

## Naive RAG baseline

Fixed 1500-char chunks (200 overlap, never across pages), dense-only search (fastembed `BAAI/bge-small-en-v1.5`), one index over all 84 docs, answered by Haiku 5.5 through the Batches API. Writes a predictions JSONL that `fa-eval score` / `fa-eval judge` read.

```
uv run fa-rag index --root data/financebench --cache data/rag-cache          # extract, chunk, embed (cached)
uv run fa-rag run --out data/runs/naive.jsonl --dry-run                      # request count + estimated USD, no client
uv run fa-rag run --out data/runs/naive.jsonl --max-requests 150 [--max-usd 0.25] [--k-chunks 10]
uv run fa-rag run --out data/runs/naive.jsonl --resume-batch ID              # collect a batch from <out>.batch.json
uv run fa-rag retrieve --out data/runs/retr.jsonl [--retriever dense|bm25|hybrid] [--filter none|company|company-year|company-year-type]   # $0: retrieval metrics only
uv run fa-rag retrieve --out data/runs/retr.jsonl --split dev --ks 10,50,100 --report data/runs/ceiling.json   # per-split R@k + ceiling diagnostics
uv run fa-rag context --dry-run                                         # LLM context-line ablation: chunks, requests, batches, estimated USD (no client)
uv run fa-rag context --max-usd 2 --max-requests 30000 [--resume]              # Haiku writes one line per chunk; then index/run with --chunker llm
```

`--retriever` (default `dense`): `bm25` is an in-memory BM25 over the chunk texts; `hybrid` fuses dense and BM25 top-50 by reciprocal rank fusion (k=60). `--filter` (default `none`) restricts candidates, before top-k, to the companies and fiscal years a rule-based parse finds in the question text (`company-year` falls back to the company mask if no chunk matches the years; no company parsed means no restriction). The year window is `--year-window` (comma-separated filing-year offsets applied to each parsed fiscal year, default `0,1`: a 10-K for FY y is named y or y+1). Company names come from the doc_names of the indexed corpus, which is the 84 PDFs the questions reference, so the company set is derived from the gold docs; matching is generic normalisation (lowercase, `&`/`and` and punctuation dropped, spaces removed on word-aligned spans) with no hand alias table, so nicknames ("JnJ", "JPM") do not match. Amounts (`$3M`) and lower-case single words (`building block`) are not company names. Hybrid hit scores in `<out>.retrieval.jsonl` are RRF scores (not cosine/BM25). Defaults reproduce the baseline exactly. `run` takes both flags and records them in `<out>.batch.json`. `retrieve` writes an all-abstained predictions JSONL (retrieved pages only) and prints R@10, hit@10, MRR plus parse diagnostics; gold doc fields are used only for those diagnostics, never for retrieval.

Stage 3 retrieval flags (all opt-in; defaults reproduce the baseline). Shared by `index`, `run`, `retrieve`:
- `--min-chars N` merges chunks under N characters into a same-page, same-section neighbour (0 = off). `--chunker template` needs `fa-rag parse`.
- `--fusion rrf|wrrf|score`, `--dense-weight W` (dense weight for `wrrf`/`score`; sparse gets 1-W), `--bm25-stopwords` (strip filler words from the BM25 query).
- `--rerank MODEL` re-scores candidates with a fastembed cross-encoder (e.g. `BAAI/bge-reranker-base`); `--rerank-depth N` (default 50) is the candidate pool.
- `--embed-model NAME` swaps the fastembed embedding model (keys the index cache).
- `--aliases docname|meta|edgar` adds company-name sources cumulatively. `edgar` needs `SEC_USER_AGENT` in `.env` and caches `data/edgar/company_tickers.json`.
- `--filter company-year-type` also restricts by filing type parsed from the question.
- `retrieve --split all|dev|test` uses the fixed 75/75 split in `docs/splits/financebench-dev-test.json` (question ids only); `--ks` takes comma-separated k and retrieves max(ks); `--report PATH` writes ceiling diagnostics JSON.
- `fa-eval score --split-file docs/splits/financebench-dev-test.json` adds per-split scorecards under `splits`.

Caches (under gitignored `data/`): page text `data/rag-cache/pages/<doc>.jsonl`; index `data/rag-cache/index/<model>-<sha16>.npy` + `.chunks.jsonl`, keyed by model and every chunk's id and text (a changed chunking makes a new index; a hit never re-embeds). Extra outputs: `<out>.retrieval.jsonl` (chunk ids + scores per question), `<out>.batch.json` (pending batch, removed once collected).

Cost gate: live runs need `--max-requests` and refuse if the estimate (chars/4 input, 300 output tokens per request, batch-discounted) exceeds `--max-usd` (default 0.25). Failed requests are written as abstentions, listed, and make the exit code 1. `latency_s` is null (batch latency is not per question).

## XBRL numeric path (stage 4)

Facts come from SEC companyfacts, stored in Postgres 17 (Docker). The numeric answerer calls `get_fact` (value for a company, concept and period) and `calc` (whitelisted `Decimal` arithmetic; fractional `**` and `sqrt` with guards, |exponent| <= 64; `#n` refers to the n-th successful tool output of the question at full precision, so results are not retyped); a numeric answer whose number is not the output of one of those calls in its own trace is rejected, retried once, then recorded as abstained.

Config, from `.env` (never committed): `FA_PG_PASSWORD` (read by `compose.yml`, required) and `FA_PG_DSN` (connection string for the client; unset means `fa-xbrl` and the `pg` tests skip or exit). Unit tests do not need the database. Postgres runs in the Ubuntu WSL distro, bound to `127.0.0.1:5432`:

```
docker compose up -d  # run in the repository root inside WSL
uv run fa-xbrl init                  # apply schema (idempotent)
uv run fa-xbrl fetch                 # companyfacts for the corpus companies -> data/xbrl/ (needs SEC_USER_AGENT)
uv run fa-xbrl load                  # upsert cached facts into Postgres
uv run fa-xbrl coverage              # numeric-gold questions whose inputs are all available (per-question lines: dev only)
FA_NO_BATCH=1 uv run fa-rag run-numeric --out data/runs/w4.jsonl --max-requests 150 [--ids a,b] [--no-get-fact] [--dry-run]   # same retrieval flags as `run`
uv run fa-eval score --predictions data/runs/w4.jsonl --traces data/runs/w4.jsonl.trace.jsonl --out results/w4.json --judgments data/runs/judgments.jsonl [--min-chars 300]
```

`score --min-chars N` must match the run's index (stage 5 runs use 300); the calc audit rebuilds chunks with it, and 0 gives false C2 hits. `run-numeric` makes direct (full-price) Messages calls, so it refuses to run without `FA_NO_BATCH=1`; `--max-usd` (default 0.50) caps it (a 150-question run estimates ~$0.56, so pass 0.70). It writes the predictions plus `<out>.trace.jsonl` (every tool call and output per question). `fa-eval score --traces` recomputes the rule from the traces and adds `numeric_tool_call_rate`, tool-call counts, retries and `abstained_after_rejection`, plus the calc audit: `calc_audit` counts per class (A get_fact value, B calc over traceable operands, C1 quoted literal, C2 laundered literal, D untraceable operand, E calc with no literal or no matching call) and `overall.model_computed_numeric` (= C2 + D; gate checks `w5-no-model-arithmetic` and `w8-no-model-arithmetic` require 0). `--no-get-fact` is the calc-only variant (operands must come from chunks). Prompts are `numeric-v3` and `numeric-v3-calc-only`; the audit counts `#n` references as traced. 30 of 32 corpus companies have XBRL (ACTIVISIONBLIZZARD has a CIK override in `xbrl/fetch.py`; FOOTLOCKER is delisted and still needs one).

`get_fact` runs need Postgres up for the whole run, and the Ubuntu WSL VM idles out with no `wsl.exe` client attached: hold one open (`wsl -d Ubuntu -- sleep 7200 &`) or every question fails with a DB timeout (`facts.connect` times out after 10s x3 and fails that question only).

Live runs need `FA_EMBED_DEVICE=cuda` and, on Windows, PATH entries `.venv\Lib\site-packages\nvidia\cu13\bin\x86_64` and `.venv\Lib\site-packages\nvidia\cudnn\bin`; without them retrieval silently falls back to CPU (~55 min vs ~9 for 150 questions). DB-backed tests skip unless `FA_PG_DSN` is exported in the shell.

## Spend cap

Every paid batch (`fa-rag run`, `fa-eval judge`) checks its dry-run estimate, times 1.5 for headroom, against the project cap ($60 since 2026-12-11; `budget.CAP_USD`) before it creates the batch. It records the measured cost after collecting results, in `results/spend.jsonl` (tracked so spend is auditable from a clean checkout; append-only, idempotent on batch ID).

```
uv run fa-budget                    # spent vs cap, by kind
FA_BUDGET_USD=10 uv run fa-rag ...  # lower cap for one run; FA_SPEND_LEDGER overrides the ledger path
```

The Console organization's spend limit is the backstop.

## EDGAR fetcher

Set `SEC_USER_AGENT="Name email"` in `.env`; SEC requires a contact. Requests are rate-limited to 8/s and retried with backoff on 429/5xx.

```
uv run fa-edgar list AAPL MSFT --years 5                  # 10-Ks filed in the last 5 years
uv run fa-edgar fetch AAPL --form 10-K --form 10-Q --years 2   # download primary docs into data/edgar/
```

Files land in `data/edgar/<cik>/<accession>/<doc>`, with a sha256 row per download in `data/edgar/manifest.jsonl`. Re-runs skip files whose hash matches and refetch corrupt ones. `--max-filings` (default 50) caps one fetch. Only `filings.recent` from the submissions API is read.

## Stage 2 corpus (40 companies, 10-K, EDGAR HTML)

Companies, filing selection and the citation unit: [docs/stage2-companies.md](stage2-companies.md). Golden set: [docs/golden-set.md](golden-set.md). Everything lands under gitignored `data/stage2`, `data/edgar`, `data/xbrl`, `data/golden`.

```
python -m filings_analyst.stage2 select          # five latest original 10-Ks per company -> data/stage2/filings.jsonl
python -m filings_analyst.stage2 fetch           # download into data/edgar (rate-limited, sha256 manifest)
python -m filings_analyst.stage2 parse           # HTML -> elements with citation units (data/stage2/elements, docs.jsonl)
python -m filings_analyst.stage2 chunks          # frozen chunker (template, --min-chars 300): counts only, $0
python -m filings_analyst.stage2 xbrl-fetch && fa-xbrl load && python -m filings_analyst.stage2 xbrl-coverage
python -m filings_analyst.stage2 golden-review   # validate the golden set, write data/golden/review.csv and review.html
FA_EMBED_DEVICE=cuda python -m filings_analyst.stage2 index    # embed (GPU) -> data/stage2/cache/index
```

EDGAR HTML has no pages: a chunk's `page` is its citation unit (a heading-bounded run of a filing; see the doc), so ids read `APPLE_2026_10K:39:0`.

## Milestone gate

Milestone and success-criterion status is computed, not written by hand. `docs/milestones.toml` lists machine checks per milestone (the `week` field numbers the milestone; metric thresholds over tracked `results/*.json`, tests that must run and pass, the spend ledger, document text, human sign-offs). Evidence must be committed (local commits count), so the gate gives the same answer on any checkout. Changes to the criteria file and to `docs/signoffs.jsonl` are made by the repo owner only.

```
uv run python -m filings_analyst.gate week 1        # PASS|FAIL|WAIVED per check; exit 1 on any FAIL
uv run python -m filings_analyst.gate all
uv run python -m filings_analyst.gate status --write    # regenerate the status table in docs/milestones.md
uv run python -m filings_analyst.gate status --verify   # exit 1 if that block is stale
uv run python -m filings_analyst.gate signoff w1-console-spend-limit --by NAME [--note TEXT]   # interactive terminal only
```

A `metric` check with `waiver = true` that misses its threshold is WAIVED only if a sign-off `<id>-waiver` exists; it is shown as WAIVED, never PASS, and a missing or untracked file cannot be waived. A malformed criteria file exits 2 naming the offending id.
