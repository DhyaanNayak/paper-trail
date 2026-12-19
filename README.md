# Paper Trail

**84.6% numerical accuracy on FinanceBench** · 44 of 52 numerical questions correct

Paper Trail answers questions about SEC 10-K and 10-Q filings. It retrieves filing pages, looks up structured
XBRL facts and runs decimal calculations. The agent cites its evidence or abstains when it cannot support an answer.

![Accuracy on the 52 numeric questions, strict scorer. Haiku: single pass without tools .442 (23 of 52), calculator only .481 (25), XBRL facts plus calculator .808 (42), agent loop with both tools .827 (43). Sonnet: single pass without tools .365 (19), agent loop with both tools .846 (44).](results/plots/readme/numeric.png)

## What made the difference?

With retrieval and Haiku held fixed, adding a calculator improved the numerical score from **23/52 to 25/52**.
Giving the model access to XBRL facts alongside the calculator brought it to **42/52**. In this experiment,
finding the right inputs made a much bigger difference than adding arithmetic alone.

| Strict numeric score | Correct | Accuracy |
|---|---:|---:|
| Haiku with retrieved text | 23/52 | 44.2% |
| Haiku with calculator | 25/52 | 48.1% |
| Haiku with XBRL and calculator | 42/52 | 80.8% |
| Haiku agent with both tools | 43/52 | 82.7% |
| **Sonnet agent with both tools** | **44/52** | **84.6%** |

**Overall accuracy was 70.7% (106/150)** on the same Sonnet run. The 52 questions above have numeric
reference answers. They are a subset of the 150. The other 98 include questions that require interpretation.

> **Scope of the results.** These are [recorded strict scores](results/w8-headline.json) over the 84 filings
> referenced by the benchmark. Early decisions used all 150 questions and one later tie used test performance.
> The run predates the signed-value and display checks below. Its original traces are unavailable for replay.
> The figures describe that experiment. Accuracy with the revised verifier remains unmeasured.

[Architecture](#how-it-works) · [Failure analysis](#a-second-finding-better-retrieval-did-not-mean-better-answers) · [Run locally](#run-it) · [Technical report](docs/report.md)

## How it works

```mermaid
flowchart TD
  subgraph Sources
    PDF[SEC filings] --> Pages[Parse sections and tables] --> Index[Dense index]
    X[XBRL company facts] --> DB[(Postgres)]
  end
  Q[Financial question] --> Filter[Company, year and form] --> Rank[Rerank 50 candidates]
  Index --> Rank
  Rank -->|10 chunks| A[Agent]
  A <--> Search[Search filing pages]
  Search --> Index
  A <--> Facts[Get financial fact]
  DB --> Facts
  A <--> Calc[Decimal calculator]
  A --> Check{Citations, formula and signed figure valid?}
  Check -->|Pass| Answer[Cited answer with review flags]
  Check -->|First rejection| A
  Check -->|Rejected again| Stop[Abstain]
  A -->|Budget exhausted| Stop
```

### Worked example

*Illustrative figures for a fictional company.* What was its FY2023 operating margin?

| Step | Evidence or operation |
|---|---|
| Retrieve | The annual income statement identifies the fiscal period and reporting units. |
| Look up | Operating income is $12 billion (`f1`) and revenue is $80 billion (`f2`). |
| Calculate | `f1 / f2 * 100` returns `15`. The definition records operating income divided by revenue. |
| Verify | The cited calculation, structured percentage and displayed value agree. |
| Answer | **15%** with references to the supporting facts and calculation. |

1. **Parse.** The question is parsed into company, fiscal year and form filters, with EDGAR company names and tickers
   as aliases.
2. **Retrieve.** Filtered dense search (bge-small) over section-aware chunks, each carrying a template context line,
   then bge-reranker-base over the top 50, keeping 10 chunks. Frozen at stage 3; the stage 3 choices were made on dev.
   The index is a closed corpus: only the 84 filings the 150 questions reference, searched under the question's
   company, year and form filters.
3. **Answer.** One Claude conversation per question with three tools: `search` for more text, `get_fact` for XBRL
   facts and `calc` for arithmetic. Each question is capped at 6 model calls and 100,000 tokens (150,000 for Sonnet in
   the final build).
4. **Check.** Code checks that every citation points at a page or tool call the agent was shown, that a numeric
   answer's figure equals the output of the tool call it names, and that a derived figure states its formula. A
   failing answer is retried once, then abstains.
5. **Flag.** Each answer carries review flags: signals computed from its trace (hedges, caveats, retries,
   unsupported inputs) and one Haiku verification call that checks the answer against its cited pages.

Production controls are in [docs/production-controls.md](docs/production-controls.md): tenant permissions applied
before every top-k, so the reranker never sees another tenant's chunks; retrieved text fenced and escaped against
prompt injection; prompt caching; per-question and per-run budgets; daily EDGAR ingest in which a 10-K/A supersedes
the original; local per-stage tracing.

## Overall results and cost

Haiku answered **101/150** correctly at $0.0015 per question. Sonnet answered five more at $0.0276,
about **18 times the answer cost**. For a workload of 100,000 questions at those rates, that would be roughly
$150 versus $2,760 before judging and infrastructure. The table reports one set of 150 predictions per row.

![Accuracy against cost per question on a log scale. Haiku 5.5 rises from .360 for the stage 1 baseline to .447 single pass, .607 with the numeric path and .673 with the agent loop, all under $0.002 per question. Sonnet 5.5 single pass scores .453 at about $0.015; the Sonnet agent loop scores .707 strict and .753 tolerant at about $0.028.](results/plots/readme/headline.png)

| FinanceBench, 150 questions | Dev (75) | Test (75) | All, strict | All, tolerant | Numeric (52) | $/question |
|---|---|---|---|---|---|---|
| **Sonnet 5.5, agent loop (headline)** | **.667** | **.747** | **.707** | .753 | .846 | $0.0276 |
| Haiku 5.5, agent loop | .667 | .680 | .673 | .727 | .827 | $0.0015 |
| Sonnet 5.5, single pass, same retrieval | .440 | .467 | .453 | .487 | .365 | $0.0149 |
| Haiku 5.5, stage 1 naive baseline | .320 | .400 | .360 | .393 | .442 | $0.0004 |

Dev, test and numeric columns use the strict scorer, and an abstention counts as wrong. Cost is the mean answer cost
per question, judge excluded; the single-pass rows ran on the Batches API at half price. Every row is in
[results/w8-ablation.json](results/w8-ablation.json), which names the result file behind it.

A Sonnet single pass over the same retrieved pages scores .453. The Haiku agent loop scores .673 at a tenth of that
cost. Most of the measured gain came from how the system finds and computes figures.

**Two scorer readings.** FinanceBench writes rounded gold answers with padded zeros, for example "$4321.00" for a
figure of 4,321. The strict scorer was fixed at stage 1, before any of these results existed. It reads those zeros as
stated precision, so an exact $4,321.4M fails. Strict stays the headline. The opt-in padding-tolerant scorer
(`fa-eval score --gold-padding tolerant`) reads trailing fraction zeros as padding. On the headline run that changes 7
answers, all from wrong to right (.707 to .753). Both readings are computed by code from the same saved answers.

## Engineering decisions

The project ran as eight milestones, built between 2026-11-27 and 2026-12-12. Each had exit checks written down in
advance, and each change was measured on all 150 questions against the step before it. Ids and file names such as
`w8-ablation.json` and the gate's "week N" labels number the milestones; they are not calendar weeks.

![Strict accuracy after each kept stage, with the padding-tolerant reading as a lighter cap: stage 1 baseline .360 (tolerant .393), template context line .433 (.460), frozen retrieval .447 (.480), numeric path .607 (.653), Haiku agent loop .673 (.727), Sonnet agent loop .707 (.753). A dashed line marks the .560 target, 20 points above the baseline.](results/plots/readme/stages.png)

| Stage | Dev | Test | All, strict | All, tolerant | $/question |
|---|---|---|---|---|---|
| Stage 1 naive baseline: fixed 1,500-character chunks, dense search, Haiku | .320 | .400 | .360 | .393 | $0.00035 |
| Section-aware chunks with a template context line (company, form, period, section) | .413 | .453 | .433 | .460 | $0.00058 |
| Company, year and form filters plus a cross-encoder reranker; retrieval frozen here | .400 | .493 | .447 | .480 | $0.00076 |
| Numeric path: XBRL facts in Postgres and an exact calculator | .613 | .600 | .607 | .653 | $0.00128 |
| Agent loop with `search`, `get_fact` and `calc`, Haiku | .667 | .680 | .673 | .727 | $0.00152 |
| The same agent loop on Sonnet (headline) | .667 | .747 | .707 | .753 | $0.0276 |

Tried and dropped along the way: table chunks on their own (.253), context lines written by a model instead of a
template (.433, no gain and an API cost), sparse plus dense hybrid search (+.02 on dev, within noise), and a
calculator without XBRL facts (.453). Dropped later: a retrieval config with much higher recall, 20 chunks instead of
10, a concise-answer prompt, a metric-definitions block, a larger step budget and visual page retrieval. Each is
covered below or in the [report](docs/report.md#ablation-table).

At 75 questions per split, one question is 1.3 points, so single rows are noisy. The dev/test split was made at
stage 3, so the stage 1 and 2 choices above (chunking and the template context line) were made on all 150
questions; their dev and test columns were computed later from the same answers. Later choices were made on dev (see
[How correctness is checked](#how-correctness-is-checked) for the one exception).

## The finding that shaped the project

**How the arithmetic is checked.** With retrieval frozen at stage 3, Haiku answered 23 of the 52
numeric questions correctly. From stage 4 on, a numeric answer is a structured result that must name the tool call
behind its figure: `get_fact`, which reads one of about 30 standard XBRL concepts from Postgres, or `calc`, which does
exact decimal arithmetic and can refer to earlier results. Code checks that the figure equals that call's output. An
answer that fails the check is retried once, then abstains.

This moved accuracy more than any other change in the project: +.16 on all 150 questions, and numeric accuracy from
.442 to .808. The calculator alone was not enough (.481); the gain needed the facts too. The larger model without
tools did no better on numbers than the small one (.365 against .442).

The historical verifier accepted 93/93 answers classified as numeric. That count includes numerical answers to
questions with text references. The old check ignored signs and could accept text contradicting a structured result.
**93/93 is not a verified rate for the current implementation.** The original calculation audit found the following.

- 63 of the 93 are real calculations over traceable inputs. The other 30 are a single number, copied from a retrieved
  passage, the question or an earlier tool output, passed through `calc` unchanged: not computed by the model, but only
  as right as its reading of the passage.
- The revised checker requires a single unambiguous figure for numeric results, including a matching sign and scale.
  It also checks answers with detectable numbers even if the numeric flag is false. Dates and citations are filtered.
  Ambiguous displays can cause retries or abstentions. The parser cannot establish the meaning of arbitrary prose.
- A `get_fact` value traces to an XBRL fact and the accession number of its filing, not to a page.
- Citations are checked for form: each evidence item must name a page of an excerpt the model was shown, or a
  successful tool call, and the answer's `[n]` markers must point at those items. Whether a quote appears verbatim on
  its page is recorded, not enforced, and no check reads whether the cited page supports the claim.

### A second finding: better retrieval did not mean better answers

Evidence-page recall at 10 was the project's weakest number, so at stage 8 about 50 retrieval configurations were tuned
on dev: a multi-query dense pool of 100, routing to the primary financial statements, and two cross-encoders. Recall
rose from .613 to .760 (on test, the honest estimate, +.114). Answer accuracy did not move:

| Agent loop | Frozen retrieval | Tuned retrieval | Change |
|---|---|---|---|
| Recall at 10, all 150 | .613 | .760 | +.147 |
| Haiku, all 150, strict | .673 | .693 | dev -2 questions, test +5 |
| Sonnet, all 150, strict | .707 | .700 | 11 questions gained, 12 lost |

Re-judging the same Haiku answers twice more moved the dev gap between the two configs from -2 to 0 and 0 questions,
so the dev difference is judge noise. The tuned config also costs a median 5.7 s of uncached retrieval per question,
against 0.64 s, so the frozen retrieval stayed.

Reading the headline run's 44 wrong answers by hand shows why. One primary cause per question:

![Primary cause of each of the headline run's 44 wrong answers: metric defined differently from the gold 13, evidence retrieved but answer or verdict wrong 8, correct but rejected by the strict scorer because of a padded gold 7, evidence page not retrieved 7 (highlighted), correct in substance but rejected by the judge 5, ran out of step or token budget 4.](results/plots/readme/failures.png)

Only 7 of 44 (16%) are retrieval misses. The largest group is metric definitions: the gold uses one formula for a
quick ratio, working capital or inventory turnover, and the answer uses another common one. Another 12 are correct in
substance and were rejected by the strict scorer or the judge. More recall cannot fix either group. The ids for every
class are in `failure_breakdown_headline` in [results/w8-ablation.json](results/w8-ablation.json).

## How correctness is checked

A filings assistant that is wrong in fluent prose is worse than one that says "not found". These checks sit behind
the numbers above:

- **A fixed dev/test split, from stage 3 on.** The 150 questions are split 75/75 in
  [docs/splits/financebench-dev-test.json](docs/splits/financebench-dev-test.json). The split was made at stage 3, so
  the targets and the stage 1 and 2 choices (chunking, the template context line) were made on all 150 questions;
  their dev and test columns were recomputed later from the same answers. From stage 3 on, choices were made on dev.
  Test was read for the chosen configs and for some candidates reported beside them, and nothing was tuned on it,
  with one exception: in the retrieval tuning, a candidate that tied the proposed config on dev was rejected because
  it scored one question lower on test ([docs/recall-experiments.md](docs/recall-experiments.md)).
- **Noise measured before differences were read.** Re-judging the same answers moves a 75-question split by up to 2
  questions (judge noise). Re-running the same agent moves it by about 3 (generation noise). In the last round of
  stage 8 a change had to gain at least 3 dev questions in both of two judge passes to be kept. None did.
- **Rules enforced in code, not in the prompt.** Every numeric answer names its tool call, and the calculator audit
  classifies every `calc` call: model-computed figures in the headline run, 0. Citations are checked against the pages
  and tool calls the agent was shown. The limits of both checks are listed under
  [the finding that shaped the project](#the-finding-that-shaped-the-project).
- **Scoring.** Numeric golds are scored by code with a tolerance. Free-text answers are graded by a Haiku judge. At
  stage 1 I reviewed 50 judged free-text answers with a model's verdict already shown and agreed with all 50 (sign-off
  in [docs/signoffs.jsonl](docs/signoffs.jsonl)). That review was not blind, and no agreement statistic is committed.
  The strict scorer was fixed before any results. The tolerant reading is a separate column, with unit tests for the
  cases that must still fail.
- **A second question set.** The historical Stage 2 study used 146 questions over 200
  newer 10-Ks from 40 companies: 124 answerable and 22 unanswerable. The dataset is omitted from this release. Nothing was tuned on it. Numeric golds were
  verified by code. A model then rechecked every question blind, without the golds, and the disagreements were
  resolved over four versions. It has not been checked by a person. Sonnet scores .992 on it, and 0 of the 22
  unanswerable questions got a wrong answer.
- **Injection tests.** Eight attack styles seeded into three synthetic filings. The live Haiku check followed 0 of 24
  and gave the true figure in 24 of 24.
- **Milestone gate.** Every milestone has exit checks in [docs/milestones.toml](docs/milestones.toml): metric thresholds
  over committed result files, test files that must pass, the spend ledger and recorded sign-offs. A missed check can
  only be waived by a recorded sign-off, and then shows as WAIVED, never PASS. The status table in
  [docs/milestones.md](docs/milestones.md) is generated, and `python -m filings_analyst.gate status --verify` fails if
  it is stale. It records the historical project state. The export omits the private spend ledger, so it cannot reproduce the original ledger check. Milestones 5, 6 and 8 remain incomplete.

## Run it

Needs Python 3.12 or later, [uv](https://docs.astral.sh/uv/), an Anthropic API key for paid runs, and Docker for
Postgres (the XBRL facts).

```bash
uv sync --frozen --extra plot
uv run --frozen --extra plot pytest -q tests/test_release.py  # scorecards, splits and README
uv run --frozen --extra plot pytest -q          # no data, key or database needed; tests that need them skip
```

**Data.** FinanceBench is not included in this repository, and its upstream repository has no licence that permits
redistribution. Get it from its source (https://github.com/patronus-ai/financebench) and place it under
`data/financebench`. Then:

```bash
uv run --frozen fa-eval validate   # load the 150 questions and open the PDFs
```

Postgres in WSL, CUDA on Windows, the EDGAR fetcher, the stage 2 corpus, the spend cap and the milestone gate are
covered in [docs/setup.md](docs/setup.md). Set `FA_EMBED_DEVICE=cuda` with the CUDA and cuDNN DLL folders on PATH, or
the embedder falls back to the CPU without saying so.

## Reproduce the results

### Prepare the corpus and index

After validation, configure `FA_PG_PASSWORD`, `FA_PG_DSN` and `SEC_USER_AGENT` following
[setup](docs/setup.md). Run from the repository root with Docker available.

```bash
docker compose up -d
uv run --frozen fa-xbrl init
uv run --frozen fa-xbrl fetch
uv run --frozen fa-xbrl load
uv run --frozen fa-rag parse
uv run --frozen fa-rag index --chunker template --min-chars 300
```

### Run a new evaluation

Set `ANTHROPIC_API_KEY` for generation and judging. The original Sonnet answers cost about $4.14 plus judging.
Use the original **100,000 tokens per question** explicitly. The current Sonnet default is 150,000.
This uses the historical retrieval settings with today's stricter validation and revised prompt.
Use a new output name each time. Add `--dry-run` to the agent command to estimate spend before generation.

```bash
FA_NO_BATCH=1 uv run --frozen python -m filings_analyst.rag.cli run-agent --chunker template --min-chars 300 \
  --retriever dense --aliases edgar --filter company-year-type --rerank BAAI/bge-reranker-base --rerank-depth 50 \
  --k-chunks 10 --model claude-sonnet-5-5 --max-question-tokens 100000 --out data/runs/sonnet-replay.jsonl --max-requests 150 --max-usd 16
uv run --frozen python -m filings_analyst.eval.cli judge --predictions data/runs/sonnet-replay.jsonl \
  --cache data/runs/sonnet-replay.judgments.jsonl
uv run --frozen python -m filings_analyst.eval.cli score --predictions data/runs/sonnet-replay.jsonl \
  --judgments data/runs/sonnet-replay.judgments.jsonl --split-file docs/splits/financebench-dev-test.json \
  --traces data/runs/sonnet-replay.jsonl.trace.jsonl --chunker template --min-chars 300 --out results/sonnet-replay.json
```

- `--model claude-haiku-5-5` gives the Haiku row. `--recall-config ens-mq100-route-div1` in place of the retriever
  and reranker flags gives the tuned retrieval.
- Add `--gold-padding tolerant` to `score` for the second reading.
  With the original private run files (omitted here), `python -m filings_analyst.eval.padding_rescore --write` recomputes it for every row from the saved predictions, at
  no cost, after checking that the strict reading reproduces each recorded accuracy.
- Postgres must be running for `get_fact`.
- The charts in this README: `uv run --extra plot python scripts/make_readme_plots.py`. It reads only
  `results/w8-ablation.json`.

The reviewer-flag runs and the remaining commands are in the [report](docs/report.md#reproduce).

## Repository

| Path | What |
|---|---|
| `src/filings_analyst/rag/` | Parsing, chunking, retrieval and reranking, the agent loop (`agent.py`), answer checks, review flags and verification |
| `src/filings_analyst/xbrl/` | XBRL facts loaded into Postgres, `get_fact` and `calc` |
| `src/filings_analyst/eval/` | FinanceBench loading, the strict and tolerant scorers, the judge, the dev/test split, the calc audit, the recall experiments |
| `src/filings_analyst/stage2/` | The 200-filing EDGAR corpus, its HTML parser, daily ingest |
| `src/filings_analyst/visual/` | The stage 6 visual retrieval experiment (dropped) |
| `src/filings_analyst/gate.py`, `budget.py` | The milestone gate and the spend cap |
| `tests/` | Unit tests, including permissions, injection and repository rules; the API is mocked |
| `results/` | Scorecards, the ablation, latency and review-flag results, and the README charts |
| `scripts/make_readme_plots.py` | Builds the README charts from `results/w8-ablation.json` |
| [docs/report.md](docs/report.md) | Every number, with the result file behind it |
| [docs/milestones.md](docs/milestones.md) | The eight milestones and their generated check status |
| [docs/recall-experiments.md](docs/recall-experiments.md) | The retrieval tuning: about 50 configs, chosen on dev |
| [docs/week-6-visual.md](docs/week-6-visual.md) | The visual retrieval experiment and why it was dropped |
| [docs/golden-set.md](docs/golden-set.md) | How the stage 2 question set was built and checked |

## How this was built

I designed Paper Trail as a series of controlled experiments. I chose the project, set the build plan (eight milestones with exit checks written in
advance) and decided which approaches to retain. For example, I kept the frozen retrieval after the higher-recall configuration failed to improve answers consistently. My sign-offs are recorded in `docs/signoffs.jsonl`. Claude Code agents
wrote the code, the tests and the first drafts of the documents, and ran the experiments. I read the code and checked
the results before accepting them. The paid runs used my own Anthropic account under the spend cap in `budget.py`, and
the local work ran on my own machine. I used Codex for the release review, verifier corrections, tests and documentation.

## Licence

MIT, see [LICENSE](LICENSE). It covers the code. FinanceBench and the SEC filings are not
included in this repository and are not covered by this licence.

## Limits

- **Provenance is checked only in part.** Code enforces the tool-call rule on numeric answers and the form of
  citations. It does not establish whether all prose is accurate, whether quotes are verbatim, or whether a cited page
  supports the claim. 30 of the headline's 93 numeric figures are single numbers copied from a passage, the question
  or an earlier tool output and passed through `calc`.
- **Closed corpus.** The index holds only the 84 filings the 150 questions reference, and retrieval filters by company,
  year and form. Recall and accuracy are measured over this closed set of gold filings, which is easier than retrieval
  over all of a company's filings. The size of that effect was not measured.
- **Recall at 10 is .657 against a target of .90.** It is .613 from the initial retrieval; the rest comes from the
  agent's own searches. The tuned config reaches .760 and is not used, for the reasons above.
- **Median latency is 6.3 s against a 6 s target.** That is end to end over 50 questions, with a p95 of 13.6 s. The 41
  questions answered without a follow-up search have a median of 5.7 s. Model calls dominate, at about 2 s each.
- **The golden set is too easy.** Sonnet scores .992 on it against .707 on FinanceBench, a gap of .285 where the plan
  allowed .10. Most of its questions were generated from the same XBRL facts the tools read, and they name the
  company, concept and year. It catches regressions; it does not measure accuracy on analyst-style questions.
- **Reviewer flags miss their targets.** A person is meant to review every answer, and the system flags its own weak
  ones. On the 75 test questions of the final build it flags 35% of answers and catches 64% of the answers that are not
  correct, against a target of 80%. Unflagged answers are 83.7% correct, against a target of 95%. Definition mismatches
  are consistent with their own evidence, so nothing flags them.
- **Several ideas did not pay off.** The tuned retrieval, 20 chunks, a concise prompt, a metric-definitions block, a
  larger step budget and visual page retrieval (ColQwen2, about 13.5 GPU hours for the corpus) were each tested and
  dropped. None cleared the noise on dev answer accuracy.
- **Grading.** 12 of the headline's 44 wrong answers are correct in substance. The judge was checked only by my
  non-blind review of 50 single-pass answers at stage 1, with no agreement figure, and has not been re-checked on
  agent answers.
- **One small benchmark.** All accuracy numbers come from 150 public FinanceBench questions. A third of them have long
  free-text golds ("domain-relevant", .56 on the headline run). One question is 0.7 points over all 150 and 1.3 points
  on a split.
- **No user interface.** The system runs from the command line. Vectors are kept in numpy files with exact search,
  which is fine at this corpus size but is not a vector database.
