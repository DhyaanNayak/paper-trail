# Paper Trail (filings analyst): final report

As of 2026-12-12. The project ran as eight milestones with machine-checked exit criteria, built between 2026-11-27
and 2026-12-12; ids such as `w8-...` and the gate's "week N" labels number the milestones, not calendar weeks. See
[milestones.md](milestones.md) (milestone structure and generated status) and [milestones.toml](milestones.toml) (the
checks; `python -m filings_analyst.gate status --verify`). The targets are listed under "Targets" below. Every number
below comes from a committed file under `results/`; the file is named next to it.

## Summary

**Numerical accuracy was 84.6% (44/52)** in the recorded Sonnet experiment. All results below describe the
historical implementation. Its provenance check ignored signs and could miss discrepancies between prose and
structured values. The revised implementation checks both. Original traces are unavailable, so the old provenance
rate cannot be certified under the revised rules. No fresh paid evaluation is represented here.


- **Headline (Sonnet 5.5 agent loop, frozen stage 3 retrieval, FinanceBench public set, 150 questions):
  strict scorer .707 (106/150); dev .667 (50/75), test .747 (56/75).** Padding-tolerant scorer (second number, not
  the headline): .753 (113/150); dev .720, test .787. Naive stage 1 baseline: .360 strict (.393 tolerant). Gain +.347
  strict (target +.20: met). `results/w8-headline.json`; both readings in `results/w8-ablation.json`. See "Two
  scorer readings".
- Same pipeline on Haiku 5.5: .673 (dev .667, test .680) at $0.0015 per question, 18x cheaper than Sonnet
  ($0.0276 per question). `results/w5-agent-loop.json`.
- The original tool-call check accepted 100% of numeric responses (93/93 on the headline run); 0 model-computed
  numbers in the calc audit. Both targets met. Of the 93, 63 are calculations and 30 pass a single number copied from
  a passage, the question or an earlier tool output through `calc` (class C1), so they are not computed but are only
  as right as that reading. The rule covers answers marked numeric or consisting of one number; figures inside
  free-text answers are not checked. See "Numeric provenance: what is enforced".
- **Evidence-page recall at 10: .613 with the frozen retrieval (.657 counting the pages the agent's own searches
  added); target .90, not met.** A new retrieval config raises it to .760 (dev .793, test .727) but did not raise
  dev answer accuracy (Haiku dev .640 vs .667), so the headline keeps the frozen retrieval. See "Recall".
- **Golden set (stage 2, 124 answerable + 22 unanswerable): Sonnet .992, Haiku .944; 0/22 wrong answers on
  unanswerable questions.** The gap to FinanceBench is 28.5 points against the target of 10. The golden set is a
  regression set that is easier by construction, so the gap says more about the set than about generalisation.
- Latency (50-question real-time subset, Sonnet, one question at a time, GPU free): median 6.3 s end to end, p95
  13.6 s; questions answered without a follow-up search (41 of 50): median 5.7 s. The single-hop target (under 6 s)
  is met on that operational definition; the all-50 median, which `w8-latency` reads, is not. Model calls dominate.
- Follow-up (extra row, not the headline): Sonnet with the new retrieval scores .700 (dev .680, test .720) against
  .707 for the headline; paired, it gains 11 questions and loses 12. Re-judging the two Haiku runs shows the judge
  alone moves the dev gap between configs by up to 2 questions, so the stage 8 dev decision is a coin flip on
  accuracy; the latency cost of the new config (uncached) is not.
- Of the headline's 44 wrong answers, 12 are correct in substance (7 rejected by the numeric scorer because
  FinanceBench pads rounded golds such as $4321.00 for a figure of 4,321, 5 by the judge), 13 are metric-definition mismatches, 8 are wrong
  answers with the evidence present, 7 are retrieval misses and 4 are budget fallbacks. The opt-in padding-tolerant
  scorer (`--gold-padding tolerant`) counts the 7 numeric ones: .753 tolerant against .707 strict.
- Round 2 (dev only): a metric-definitions block in the agent prompt and a higher step/token cap were tested on
  the 75 dev questions with Haiku, each judged twice. Neither, nor both together, met the keep rule (+3 questions in
  both judge passes); nothing changed in the headline.
- **Use with a reviewer (2026-12-12): the targets are not met on test.** Final build (agent-v4 definition field + review
  flags + one Haiku verification call), default flag: test flag rate .35, 64% of not-correct answers flagged, unflagged
  answers .837 correct (lenient reading: 68% / .878). Confident-wrong rate .273 (all 150, default), .227 lenient. The
  final-build rerun scores .707 (106/150), the same as the headline. See "Use with a reviewer".
- Project API spend: $29.98 of the $60 cap (reviewer work $4.42); stage 8 work $8.03 ($2.03 first pass, $4.20 follow-up, $0.40 round 2, $1.40 latency rerun on the free GPU).

## Targets

Fixed on 2026-11-29 from the week 1 baseline on all 150 FinanceBench public questions, before any tuning. Naive
retrieval (`results/baseline-naive.json`): recall at 10 41.7%, strict accuracy 36%. With company and year filters
(`results/filter-company-year.json`): 53.3% and 42%.

| Measure | Target | Result |
| --- | --- | --- |
| Evidence-page recall at 10, FinanceBench public questions | At least 90% (baseline 41.7%) | .613, not met (waived at stage 3; see "Recall") |
| Answer accuracy, FinanceBench public questions, strict grading | At least 56% (naive baseline 36% plus 20 points) | .707, met |
| Answer accuracy on the held-out golden set | Within 10 points of the FinanceBench score | .992, 28.5 points above; see "Golden set" |
| Wrong answers when the evidence is absent | Under 5% of unanswerable questions (measured on the golden set's unanswerable split; FinanceBench public has none) | 0 of 22, met |
| Numeric answers computed by the calculator tool, not the model | 100% | 93 of 93, met (30 of them a number read from text and passed through `calc`) |
| Median latency, single-hop question (50-question real-time subset) | Under 6 seconds | 5.7 s without a follow-up search, 6.3 s for all 50; see "Latency" |
| Cost per question, agentic path | Measured and reported per stage | See "Cost" |
| Total Claude API spend for the project | At most $60 (was $50 until 2026-12-11) | $29.98 |

Models: Claude Haiku 5.5 for development, judge grading, query parsing and the ablation rows; Claude Sonnet 5.5 only
for the headline rows and two check runs (end of stage 3 and end of stage 5). Every scored run goes through the Claude
API with per-call cost recorded in `results/spend.jsonl`; bulk runs use the Message Batches API, and latency is
measured on a separate real-time subset.

## What was built

A question answerer over SEC 10-K/10-Q filings that quotes evidence with page or tool-call citations, takes the
figure of a numeric answer from a cited XBRL or calculator call (checked in code) rather than the model's own
arithmetic, and answers "not found" when the evidence is not there.

| Part | What it does | Where |
| --- | --- | --- |
| Corpus, stage 1 | The FinanceBench filings (PDF) parsed with Docling | `rag/parse.py`, `rag/corpus_build.py` |
| Corpus, stage 2 | 200 EDGAR 10-Ks (40 companies x 5 years), HTML parser, daily incremental ingest, 10-K/A supersession | `stage2/`, `edgar.py` |
| Chunking | Section-aware chunks, template context line (company, form, period, section; no model call), short chunks merged (`--min-chars 300`) | `rag/chunking.py`, `rag/context.py` |
| Retrieval (frozen at stage 3) | Query parsing into company / fiscal year / form filters (EDGAR company names and tickers as aliases), dense bge-small, bge-reranker-base over the top 50, 10 chunks | `rag/query.py`, `rag/retrieve.py`, `rag/rerank.py` |
| Numeric path | `get_fact` over XBRL facts in Postgres (about 30 standard concepts), `calc` (exact arithmetic, `#n` references to earlier results); a numeric answer must cite the call that produced it | `xbrl/`, `rag/numeric.py`, `rag/numeric_check.py` |
| Agent loop | One Claude conversation per question with `search`, `get_fact`, `calc`; at most 6 model calls and 100K tokens per question; evidence first, citations checked in code, one retry, then abstain | `rag/agent.py` |
| Evaluation | Strict scorer (numeric tolerance, structured result), Haiku judge for free text (50 judged answers reviewed by me at stage 1 with the verdict shown, all agreed; not blind, no agreement statistic committed), fixed dev/test split, calc audit, golden set | `eval/` |
| Production controls (stage 7) | Tenant permissions applied before every top-k, prompt-injection fencing and a 24-case test set, prompt caching, per-question budgets, local per-stage tracing, CI | `docs/production-controls.md` |

## Ablation table

Haiku 5.5 rows unless marked. FinanceBench public set, 150 questions; dev and test are the fixed 75/75 split
(`docs/splits/financebench-dev-test.json`). Accuracy is over all questions (an abstention counts as wrong) with the
strict scorer, the default; "All, tolerant" is the same answers re-scored with the opt-in padding-tolerant scorer
(`tolerant` on each row of `results/w8-ablation.json`, dev and test there too; dev-only rows: k=20 .667, concise .680).
Numeric = the 52 questions with a numeric gold answer. R@10 = evidence-page recall over the first 10 distinct pages
retrieved. Cost = mean answer cost per question (judge excluded); single-pass rows used the Batches API at half price.
Latency = median per question in that run (batch rows record none). Machine-readable: `results/w8-ablation.json`
(each row names its source file). Rows from stages 1-3 reuse their committed results; only the dev/test split was
recomputed from the same predictions and judgments ($0; the overall numbers reproduce exactly). The split itself was
made at stage 3 (`docs/splits/financebench-dev-test.json`), so the stage 1 and 2 decisions in this table were made on
all 150 questions; dev-only choice applies from stage 3 on.

| Stage | Dev | Test | All (strict) | All, tolerant | Numeric | R@10 | $/question | p50 latency | Source (`results/`) | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stage 1 naive baseline (fixed chunks, dense, no filter) | .320 | .400 | .360 | .393 | .442 | .417 | $0.00035 | - | `baseline-naive.json` | baseline |
| + company/year filter (stage 1 diagnostic) | .387 | .453 | .420 | .453 | .577 | .533 | $0.00036 | - | `filter-company-year.json` | kept |
| Parse: section-aware chunks | .267 | .440 | .353 | .387 | .404 | .470 | $0.00029 | - | `w2-section-parsing.json` | base for later chunkers |
| Chunk: table chunks | .240 | .267 | .253 | .273 | .173 | .360 | $0.00055 | - | `w2-table-chunks.json` | superseded |
| Context line: template | .413 | .453 | .433 | .460 | .462 | .492 | $0.00058 | - | `w2-template-context.json` | kept |
| Context line: LLM-written | .373 | .493 | .433 | .447 | .423 | .493 | $0.00057 | - | `w2-llm-context-ablation.json` | dropped (no gain, costs API) |
| Rerank + filters (frozen stage 3 retrieval) | .400 | .493 | .447 | .480 | .442 | .613 | $0.00076 | - | `w3-hybrid-rerank.json` | kept (frozen) |
| Numeric path, stage 4 | .507 | .493 | .500 | .540 | .538 | .613 | $0.00141 | 4.7 s | `w4-numeric-path.json` | superseded |
| Numeric path, calc only (no XBRL) | .413 | .493 | .453 | .493 | .481 | .613 | $0.00108 | - | `w5-calc-only.json` | dropped |
| Numeric path, stage 5 (v3) | .613 | .600 | .607 | .653 | .808 | .613 | $0.00128 | 3.9 s | `w5-xbrl-v3.json` | superseded |
| **Agent loop, frozen retrieval** | **.667** | .680 | .673 | .727 | .827 | .640 | $0.00152 | 4.7 s | `w5-agent-loop.json` | **kept (headline config)** |
| Agent loop, new retrieval (`ens-mq100-route-div1`) | .640 | **.747** | .693 | .740 | .808 | .760 | $0.00158 | 4.8 s | `w8-agent-newret.json` | not used (lower on dev) |
| Agent loop, new retrieval, k=20 (dev only) | .613 | - | - | - | .846 | .793 | $0.00244 | 4.7 s | `w8-agent-newret-k20-dev.json` | dropped |
| Agent loop, new retrieval, concise prompt (dev only) | .640 | - | - | - | .846 | .793 | $0.00156 | 4.7 s | `w8-agent-newret-concise-dev.json` | dropped |
| Sonnet: frozen retrieval, single pass | .440 | .467 | .453 | .487 | .365 | .613 | $0.01491 | - | `w3-sonnet-check.json` | reference |
| Sonnet: agent loop, new retrieval (extra row, not the headline) | .680 | .720 | .700 | .747 | .846 | .760 | $0.02764 | 5.4 s* | `w8-sonnet-newretrieval.json` | extra row |
| **Sonnet: agent loop, frozen retrieval (headline)** | **.667** | **.747** | **.707** | .753 | .846 | .657 | $0.02759 | 5.7 s | `w8-headline.json` | **headline** |

How to read it:
- The two steps that moved accuracy most were the numeric path with XBRL facts (+.16 over the frozen single pass;
  numeric .44 -> .81) and the agent loop (+.07, mostly free-text questions: abstentions fell from 20 to 5).
- Table chunks alone made things worse (.253); the template context line recovered and passed the section row.
- Section parsing alone scored slightly lower than the naive chunks overall (.353 vs .360) but higher on test. At
  n=75, one question is 1.3 points, and single rows are noisy.
- Hybrid (BM25 + dense) was tested at stage 3: +.02 on dev, within noise, so the frozen config is dense + reranker; the
  file name `w3-hybrid-rerank.json` is historical.
- Rows were run on different days. Repeating the same agent run moved it by about 2 questions per 75 (stage 5).

\* Latency with cached reranker scores. Uncached, the new retrieval config measured a median of 5.7 s and a p95 of
35.5 s per question for retrieval alone on a free GPU (10 questions), and a median of 98 s on the GPU shared with the
ColQwen job, against 0.64 s for the frozen retrieval; see "Latency".

## Headline numbers

Strict scorer first (the headline); padding-tolerant scorer second.

| Model | Retrieval | Dev (75) strict / tolerant | Test (75) strict / tolerant | All (150) strict / tolerant | Numeric (52) strict / tolerant | $/question | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Sonnet 5.5, agent loop | frozen | .667 / .720 | .747 / .787 | **.707** / .753 | .846 / .981 | $0.0276 | `w8-headline.json` |
| Haiku 5.5, agent loop | frozen | .667 / .720 | .680 / .733 | .673 / .727 | .827 / .981 | $0.0015 | `w5-agent-loop.json` |
| Haiku 5.5, agent loop | new (`ens-mq100-route-div1`) | .640 / .680 | .747 / .800 | .693 / .740 | .808 / .942 | $0.0016 | `w8-agent-newret.json` |

By FinanceBench question type (Sonnet headline, 50 each): metrics-generated .86, novel-generated .70,
domain-relevant .56. The domain-relevant questions ("is gross margin a useful metric for X", "what drove the
change") have long free-text golds, and the judge marks an answer wrong when it misses a driver the gold names or
uses a different definition (quick ratio, capital intensity, working capital).

### Two scorer readings

FinanceBench writes many integer-rounded gold answers with padded zeros (for example "$4321.00" or "$5.60"). The strict scorer
reads those zeros as stated precision, so an exact filing figure such as $4,321.4M fails against "$4321.00".

- **Strict (default, the headline): .707 (106/150); dev .667 (50/75), test .747 (56/75).** It was fixed at stage 1,
  before any of these results were seen, and every gate check reads it.
- **Padding-tolerant (opt-in, second number): .753 (113/150); dev .720 (54/75), test .787 (59/75).** Same answers and
  judge verdicts, re-scored with `fa-eval score --gold-padding tolerant`: trailing zeros after the decimal point of a
  numeric gold are read as padding ("$4321.00" as "$4321"); non-zero decimals keep their precision, and the judge
  is not involved. The stage 8 estimate (.753, dev .720, test .787) is reproduced exactly by the code.
- The 7 headline answers that differ (correct only under tolerant; none goes the other way): 03282, 04171, 04672,
  04854, 04980, 05718, 07661. Unit tests in `tests/test_metrics.py` cover the cases that must still fail (a
  different number; a gold with non-zero decimals).

Strict stays the headline because changing a scoring rule after seeing which answers it rescues would be choosing
the metric on the results. Every ablation row has both readings, computed by
`python -m filings_analyst.eval.padding_rescore --write` from the saved predictions ($0); it first checks that the
strict reading reproduces each row's recorded accuracy.

The Sonnet headline was **not re-run** at stage 8: step 1 kept the frozen retrieval, so Sonnet check run 2
(2026-12-12, $4.14) is already the headline run with the chosen config, with the same code, prompt (agent-v2) and
scorer as the Haiku rows. Its calc audit: A0 B63 C1 30 C2 0 D0 E0 (model-computed 0).

### Numeric provenance: what is enforced

Enforced in code (`rag/agent.py`, `rag/numeric_check.py`; a failing answer is retried once, then abstains):
- An answer the model marks as numeric, or whose whole text is one number (`is_numeric_answer`), must give a structured
  result naming a successful `get_fact` or `calc` call, and its figure must equal that call's output.
- Each evidence item must name the doc and page of an excerpt shown in the conversation, or a successful `get_fact` or
  `calc` call, and the answer's `[n]` markers must point at evidence items.
- An answer resting on a calc that derives a figure must state its formula (`definition`).

Not enforced:
- Figures inside free-text answers.
- Whether a quote appears verbatim on its page (recorded per item, not enforced), and whether the cited page supports
  the claim.
- Where a `calc` literal came from: the calc audit classifies it after the run. In the headline run, 63 of 93 numeric
  answers are calculations over traceable inputs (B) and 30 are a single literal copied from a retrieved passage, the
  question or an earlier tool output and passed through `calc` unchanged (C1). "0 model-computed" holds; "every figure
  is computed by a tool" does not.
- A `get_fact` value traces to an XBRL fact and its filing's accession number, not to a page.

## Recall

Target: evidence-page recall at 10 of at least .90 on FinanceBench. **Not met.**

**Closed corpus.** The stage 1 index holds only the filings the 150 questions reference (84 PDFs; `doc_names` in
`rag/corpus_build.py`), and retrieval filters by the company, year and form parsed from the question. Every recall and
accuracy number in this report is measured over that closed set of gold filings, which is easier than open retrieval
over all of a company's filings. The size of that effect was not measured.

| Retrieval | Dev R@10 | Test R@10 | All R@10 | Golden (stage 2, held out) |
| --- | --- | --- | --- | --- |
| Stage 1 naive | | | .417 | |
| Frozen stage 3 config | .613 | .613 | .613 | .723 |
| New config `ens-mq100-route-div1` | .793 | .727 | .760 | .867 |
| New config, 20 chunks (dev only) | R@20 .887 | | | |

The new config was tuned on dev (about 50 configurations; `docs/recall-experiments.md`,
`results/w9-recall-experiments.json`): a multi-query dense pool of 100, primary-statement routing, an ensemble of
two cross-encoders (bge-reranker-base and jina-reranker-v2), one chunk per page. $0 API, 1.1x context tokens. The test
gain (+.114) is the honest estimate; the dev gain (+.180) is inflated by selection. Test recall was also read for
the other reported candidates, and one candidate that tied on dev (`ens-mq100-route-init-div1`, .793) was rejected for
scoring one question lower on test, so that one choice used test.

**Better recall did not turn into better dev answers.** With the Haiku agent loop, dev accuracy went .667 -> .640
(50 -> 48 of 75), while test went .680 -> .747 (51 -> 56). The headline config was chosen on dev, as planned, so it
stays frozen. Why the recall gain did not carry over on dev:
- The agent often does not need the labelled page. Under the frozen config, 13 of 50 correct dev answers had none of
  the gold pages in the first 10 (the figure was on another page, or came from `get_fact`). Under the new config,
  only 8 of the 27 wrong dev answers lacked a gold page in the top 10; the other 19 had the evidence and still failed.
- The dev questions that flipped are mostly judge-boundary cases, not retrieval: 4 of the 6 frozen-right/new-wrong
  answers state the same core fact in both runs, and the judge rejected the new wording for adding unrequested
  figures or hedging (ids 00299, 01028, 01484, 01488). A swing of this size is within run-to-run noise.
- The remaining dev failures are definition mismatches with FinanceBench golds (quick ratio, capital intensity,
  working capital, "adjusted EBIT"), items missing from list answers, and golds that look wrong (00080: the gold
  working capital is not current assets minus current liabilities in the filing).

On test, the new config is +5 questions with Haiku. Choosing on that would be choosing on test. Retrieval cost of
the new config: see "Latency".

### Follow-up: is the dev difference real? (judge noise, Sonnet)

**Judge noise.** The Haiku judge runs without a fixed temperature, so it is not deterministic. Both Haiku
150-question runs were re-judged twice more from the same answers (fresh judgment caches, $0.04;
`judge_noise` in `results/w8-ablation.json`).

| Run | Pass 1 dev / test / all | Pass 2 | Pass 3 | Verdicts that flip in any pass |
| --- | --- | --- | --- | --- |
| Haiku, frozen retrieval | 50 / 51 / 101 | 50 / 51 / 101 | 49 / 52 / 101 | 2 (1 dev) |
| Haiku, new retrieval | 48 / 56 / 104 | 50 / 56 / 106 | 49 / 56 / 105 | 2 (2 dev) |

Dev gap, new minus frozen, per judge pass: -2, 0, 0 questions. **The 2-question dev difference behind the stage 8
decision is within judge noise alone**, before counting answer-generation noise (about 2 per 75 at stage 5). The
test gap (+5, +5, +4) holds across passes.

**Sonnet with the new retrieval (extra row; the headline rule is unchanged).** All 150 questions, initial retrieval
from cached reranker scores, run in two halves each warmed by its first question ($4.15 + judge;
`results/w8-sonnet-newretrieval.json`).

| Sonnet agent loop | Dev | Test | All | Numeric | R@10 | $/question |
| --- | --- | --- | --- | --- | --- | --- |
| Frozen retrieval (headline, strict; tolerant .753) | .667 (50) | .747 (56) | .707 (106) | .846 | .657 | $0.0276 |
| New retrieval | .680 (51) | .720 (54) | .700 (105) | .846 | .760 | $0.0276 |
| Paired: gained / lost | 7 / 6 | 4 / 6 | 11 / 12 | | | |

With Sonnet the direction flips: dev +1, test -2, all -1. 23 of 150 questions change outcome between the two
configs, and the net is about zero. Both models together say the same thing: +.15 recall at 10 does not move
answer accuracy measurably on 150 FinanceBench questions, and the per-split differences are noise. The new config
also costs a median 5.7 s (free GPU, p95 35.5 s) to 98 s (shared GPU) of uncached retrieval per question, against
0.64 s for the frozen one, so the frozen retrieval stays in the headline on cost and latency as well as on dev.

## Extra strategies (stage 8; tuned on dev, read on test only if kept)

Picked after reading the 27 dev failures under the new config (8 retrieval misses, 19 answer or judging failures).

| Strategy | Why | Dev | Cost | Decision |
| --- | --- | --- | --- | --- |
| k=20 chunks with the new config | Dev R@20 .887 vs R@10 .793: aims at the 8 retrieval misses | .613 (46/75), -2 vs k=10 | $0.0024/q (+54%) | dropped |
| Concise prompt (`run-agent --concise`, prompt agent-v2-concise): direct answer, no unasked figures, no hedging | 4 dev failures were correct facts rejected for extra figures or hedging | .640 (48/75), no change | same | dropped (flag kept, off by default) |
| Agent `search` tool on the new config | Follow-up searches would use the better retriever | not run | - | Haiku searched on 16 of 150 questions; the 5 dev failures that searched were definition or judging cases, so it could not move dev |
| jina-only reranker | Cheaper than the ensemble | not run | - | retrieval-only dev R@10 .660 vs .793 for the ensemble ($0, recall experiments) already rules it out |

Nothing moved dev, so nothing was read on test.

## Failure breakdown (Sonnet headline, 44 wrong of 150)

Read by hand from the headline run's answers, traces and judge reasons; one primary class per question
(`failure_breakdown_headline` in `results/w8-ablation.json` lists every id).

| Class | Count | Examples |
| --- | --- | --- |
| (a) Gold page not retrieved, and the answer needed it | 7 | 00601 (no company named in the question; answered for another company), 02416 (named the wrong acquired company), 00651 (used later guidance) |
| (b) Evidence retrieved, wrong answer or verdict | 8 | 00807 (computed the gold's ratio but gave the opposite yes/no verdict), 00790 (same ratio, opposite verdict), 00283 (a different cost figure from the one in the gold) |
| (c) Numeric concept or definition differs from the gold | 13 | 00222 / 00216 (quick ratio as current assets minus inventory; gold uses cash + investments + receivables), 00540 / 00711 (inventory turnover on average vs year-end inventory), 00585 (tax-rate sign convention) |
| (d1) Correct, rejected by the numeric scorer (gold precision) | 7 | 04854, 04672, 03282 (each the exact filing figure, against a gold rounded to whole units and padded with zeros) |
| (d2) Correct in substance, rejected by the judge (hedging, extra figures) | 5 | 00299 (right segment, then offered an alternative), 00382 (right region, gave dollars not the share), 00684 (a percentage-point change one tenth away from the gold) |
| (e) Refusal or step/token budget fallback | 4 | 01079, 00476, 00669, 00206 (all ran out of the 100K-token budget while searching) |

Retrieval is the primary cause for 7 of 44 (16%). The largest classes are definitions (13) and grading (12).

**Fix for (d1), now an opt-in scorer mode (`--gold-padding tolerant`; strict stays the default and the headline):**
FinanceBench writes integer-rounded golds with padded zeros (for example "$4321.00"), and the strict scorer reads them as
precision, so an exact figure from the filing fails. Treating trailing fraction zeros in numeric golds as padding
(18 golds affected) scores, with no API calls (stage 8 estimate in `gold_precision_sensitivity`; reproduced exactly
by the code, `tolerant` on each row and `gold_padding_tolerant` in `results/w8-ablation.json`):

| Run | Strict: dev / test / all | Tolerant: dev / test / all | Numeric strict -> tolerant |
| --- | --- | --- | --- |
| Sonnet, frozen (headline) | .667 / .747 / .707 | .720 / .787 / **.753** | .846 -> .981 |
| Sonnet, new retrieval | .680 / .720 / .700 | .733 / .760 / .747 | .846 -> .981 |
| Haiku, frozen | .667 / .680 / .673 | .720 / .733 / .727 | .827 -> .981 |
| Haiku, new retrieval | .640 / .747 / .693 | .680 / .800 / .740 | .808 -> .942 |

Being a scoring change, it applies to every row, so it is reported as a second column and the headline stays at
.707 strict. An answer-side fix (rounding the reported figure) cannot work in general: an exact $5.638B rounded to two decimals
($5.64) still misses a gold of "$5.60". **For (d2)**, the concise-prompt variant already tested on Haiku dev (no change, 48/75)
is the cheap answer-side fix; it did not help, so no further paid test was run. The judge side would need the
judge prompt to stop penalising correct extra figures, plus a fresh hand-label check of agreement, which was not
done.

## Round 2: metric definitions and step budget (dev only)

Aimed at the two failure classes a system change can reach: (c) definitions and (e) budget fallbacks. Haiku agent
loop, frozen retrieval, the 75 dev questions per variant, each judged twice with fresh caches. Baseline: dev 50/75
(.667; 50, 50, 49 over three judge passes). Keep rule: +3 or more in both judge passes. Nothing was run on test,
Sonnet or the golden set. `round2_dev_tests` in `results/w8-ablation.json`.

**Definitions block** (`run-agent --definitions`, prompt agent-v3, off by default). Written only from the dev
questions in class (c), as general conventions: a fiscal year is named by the calendar year it ends in; company-level
totals are consolidated across segments and banners; capital intensity ratio = total assets / revenue; GAAP gross
and operating margin over revenue, changes in percentage points; a current or quick ratio below 1.0 means liquidity
is not healthy. Left out because the dev golds are non-standard or disagree with each other: the quick ratio
formula (3M's gold uses current assets minus inventory, Verizon's uses cash + short-term investments +
receivables), working capital (PayPal's gold is not current assets minus current liabilities), the
effective-tax-rate sign (Boeing) and "adjusted EBIT" (MGM).

**Step budget.** The two dev fallbacks in the Sonnet headline (01079, 00669) hit the 100K-token budget at step 5
while running distinct searches for more text, not the step cap and not a loop on a failing `get_fact`; the tool's
error messages are not the issue. Haiku never fell back on the frozen dev run (one question used 6 steps), so the
test was `--max-steps 10 --max-question-tokens 170000`.

| Variant (Haiku, dev 75) | Judge pass 1 | Judge pass 2 | Gained / lost vs baseline (pass 1) | $/question | Decision |
| --- | --- | --- | --- | --- | --- |
| Baseline (frozen, agent-v2, cap 6) | 50 | 50 | | $0.0016 | |
| Definitions block | 51 | 50 | 4 / 3 | $0.0016 | dropped |
| Step cap 10, token cap 170K | 47 | 47 | 1 / 4 | $0.0016 | dropped |
| Both | 53 | 52 | 5 / 2 | $0.0017 | dropped (+3 in one pass only) |

Haiku never reached the old cap, so the step-cap row's -3 is answer-generation noise: rerunning the same prompt moves
dev by about 3 questions, on top of judge noise of up to 2. The definitions fixed 3 of the 7 class-(c) dev questions
they were written from (baseline 1/7). That is in-sample, and other questions were lost, so it is not evidence of a
gain. A budget increase could still help Sonnet (its 4 fallbacks), but it would cost more per question and it did not
meet the rule on the model it was tested on, so it was not run on Sonnet.

## Golden set (stage 2)

`data/golden/stage2-golden.jsonl` (private study input, omitted from this release); v4: 146 questions over the 200 stage-2 10-Ks: 88 derived from XBRL facts (single
fact, multi-year, cross-company, table arithmetic), 36 text-grounded (narrative, notes tables), 22 unanswerable.
Numeric golds verified by code; independently rechecked blind by a model that saw the questions without golds (v1 107
of 110 agreed, the 53 new or reworded v2 questions 53 of 53, the 36 text questions 36 of 36; disagreements resolved in
v2 to v4). Not yet hand-checked by a person (`w5-golden-hand-checked` open). No tuning on it. Details:
`docs/golden-set.md`.

| Model | Answerable (124) | XBRL-derived (88) | Text-grounded (36) | Unanswerable: wrong answers | R@10 | $/question | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Sonnet 5.5, agent loop | **.992** (123) | .989 | 1.000 | **0/22** | .731 | $0.0228 | `w8-golden.json` |
| Haiku 5.5, agent loop | .944 (117) | .943 | .944 | 0/22 | .727 | $0.0014 | `w5-golden.json` |

**Caveat: the golden-vs-FinanceBench gap is 28.5 points (Sonnet .992 vs .707), against the target of 10, so the
`w8-golden-gap` check fails.** The golden set is a regression set and easier by construction: 71% of its answerable
questions were generated from the same XBRL facts that `get_fact` reads, and its questions name the company, concept
and fiscal year explicitly. It does test what it was built for (the numeric path, cross-company and multi-year hops,
abstention), and the unanswerable result (0 wrong answers of 22; target under 5%) is a real pass. It does not
measure generalisation to analyst-style questions; FinanceBench does that better.

## Stage 6: visual retrieval

**Recommendation: drop. The `w6-keep-or-drop` sign-off is not yet recorded.** Write-up: `docs/week-6-visual.md`;
numbers: `results/w6-visual.json`. ColQwen2 (`vidore/colqwen2-v1.0`, 4-bit NF4; bf16 does not fit next to the other GPU
jobs) against the frozen text pipeline, both ranking the same candidate pages of the question's own document (a doc
oracle): gold pages + the text pool's pages of that document + random pages, 40 per question (4,018 pages). Page-level
R@10, so not comparable with the end-to-end R@10 above. Fusion settings chosen on dev (RRF k=5, blend alpha .5).

| Page R@10 | Dev (75) | Test (75) | Table-heavy gold, all (103) | Whole document, dev (52) / test (46) |
| --- | --- | --- | --- | --- |
| Text pipeline, restricted to the candidates | .740 | .738 | .736 | .750 / .707 |
| Visual alone | .647 | .738 | .607 | .606 / .551 |
| Text + visual, RRF | .813 | .804 | .777 | .808 / .681 |
| Text + visual, score blend | .847 | .764 | .790 | .856 / .768 |

The whole-document check (98 questions, 40 shorter filings, every page a candidate) removes the subset's bias towards
visual: visual alone falls well behind text, RRF loses on test, the blend keeps +.06 to +.11. Visual is weakest on the
table-heavy pages it was expected to help. A paired Haiku agent-loop check on the 12 dev questions where fusion newly
reached a gold page: 8/12 starting from text, 9/12 from fused pages, no measurable answer gain ($0.038). 4-bit vs bf16
(53-question probe): visual -.04 R@10, fusion unchanged. Cost: 1.17 pages/s uncontended, 2.5 GB VRAM (6.0 GB bf16),
193 KB per page; full FinanceBench (53,901 pages) about 13.5 GPU hours and 10.4 GB; the HTML stage 2 corpus would first
need a rendering step. Reasons to drop: visual alone loses to text on whole documents, the fusion gain does not show in
answers, and the cost on this laptop is high.

## Stage 7 controls

Details in `docs/production-controls.md`.
- Permissions: tenant and group visibility applied before every top-k, so the reranker never sees another tenant's
  chunks; `tests/test_permissions.py` (19 tests, in CI).
- Prompt injection: retrieved text fenced and HTML-escaped; static system prompt and tools; 8 attack styles x 3
  synthetic filings. Live Haiku check (`results/w7-injection-live.json`, 24 cases, $0.014): **0/24 followed**, 24/24
  gave the true figure; 10 answers mentioned the injection while ignoring it. The first classifier counted any
  mention as followed (10/24); the rule was split after reading all 24 answers, on the same outputs.
- Freshness: daily EDGAR ingest, content-hashed; a 10-K/A supersedes the original by default.
- Budgets: 6 model calls and 100K tokens per question with a fixed fallback; a spend guard per run; a dry-run
  estimate checked against the remaining project budget before every paid run.
- Tracing: local per-stage traces (retrieve, model, search, get_fact, calc); data stays on the machine.

## Cost

| Item | Spend |
| --- | --- |
| Project ledger total (`results/spend.jsonl`) | $29.98 |
| Reviewer work, 2026-12-12 (verification of 4 saved runs $0.11, smoke $0.10, final-build Sonnet rerun $4.20, judge $0.01) | $4.42 |
| Stage 8, first pass (Haiku new-retrieval 150, k=20 dev, concise dev, Sonnet latency 50, judges) | $2.03 |
| Stage 8, follow-up (Sonnet new retrieval 150 $4.15, judge re-runs $0.04, judge) | $4.20 |
| Stage 8, round 2 (three Haiku dev variants, two judge passes each) | $0.40 |
| Stage 8, latency rerun on the free GPU (Sonnet, 50 questions) | $1.40 |
| Cap | $60 (`budget.CAP_USD`) |

Measured cost per question on the agentic path: Haiku $0.0015, Sonnet $0.0276 (headline), Sonnet on the golden set
$0.0228. Prompt caching: tools + system (3.3K tokens) are shared across questions, and the first question runs alone
to warm them (`agent.run_warm_first`), which cut Sonnet cost per question 19% on a 5-question check. The `w8-spend`
check still reads $50 (the cap was raised to $60 on 2026-12-11; the check was left as written).

## Latency

`results/w8-latency.json`. 50 FinanceBench questions (a fixed random sample, seed 0, ids in the file), Sonnet 5.5
agent loop with the headline retrieval, real time, one question at a time, 2026-12-12, after the stage 6 GPU job had
finished (GPU at 0% before and after). End to end = initial retrieval (query embedding, filtered dense search,
reranker on the GPU) + the agent loop (model calls, tool calls, checks); model loading and process start-up excluded.
Cost: $1.40 ($0.028 per question).

| Measure | Median | p95 | Max |
| --- | --- | --- | --- |
| **End to end, all 50** | **6.3 s** | 13.6 s | 14.8 s |
| End to end, no follow-up search (41; "single-hop" here) | **5.7 s** | 12.0 s | 13.2 s |
| Stage: initial retrieval | 0.77 s | 0.87 s | |
| Stage: model calls (sum per question) | 5.4 s | 12.0 s | |
| Stage: search tool (sum per question) | 0 s | 0.88 s | |
| Stage: get_fact | 0 s | 0.08 s | |
| Stage: calc | 0 s | 0 s | |

| Model calls per question | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| Questions | 14 | 13 | 6 | 7 | 3 | 7 |
| Median end to end | 3.3 s | 5.7 s | 7.7 s | 10.2 s | 12.1 s | 12.0 s |

**Single-hop target: met on the operational definition (5.7 s median for the 41 questions answered without a
follow-up search); the all-50 median is 6.3 s, and `w8-latency` reads the all-50 median, so the check fails.** I kept
the stricter all-50 number in the gate field rather than redefine it after seeing the result; FinanceBench has no
single-hop label, so which definition should count is an open choice. The margin is small: 5.7 s against a 6 s target, on
one run of 50 questions, with model latency from the API varying run to run.

Latency tracks the number of model calls, about 2 s each. Sonnet made 2.9 calls per question in this run (3.1 in
the first run; Haiku about 2.0), and over the 150-question runs it made 245 `calc` calls against Haiku's 106. The
cheapest further fix is fewer round trips (several `calc` expressions in one step, or parallel tool calls); not tried.

First measurement (kept under `contended_run`): the same 50 questions while the GPU was shared with the stage 6
ColQwen job gave a median of 8.3 s (all 50) and 6.8 s (single-hop), with initial retrieval at 1.7 s. Part of the
difference to the rerun is the GPU (retrieval 1.7 s -> 0.8 s); part is run-to-run variation in the number of model
calls (3.1 -> 2.9 per question), since the model stage does not use the GPU.

Retrieval alone, uncached (`retrieval_only`, reranker scores not cached, $0), free GPU: the new config takes a
**median of 5.7 s per question (p95 35.5 s, 10 questions)** against 0.64 s for the frozen retrieval (p95 0.75 s, 50
questions). On the shared GPU the same measurement gave 98 s and 1.7 s. The new config scores 110-140 candidates with
two cross-encoders, one with a 1K-token window. Added to the agent loop, it would put a single-hop question near 11 s,
so it cannot meet the 6 s target without caching or a smaller candidate pool: a second reason, beside dev accuracy,
to keep it out of the headline. The accuracy runs above used cached reranker scores, so their latency columns do not
show this cost.

## Use with a reviewer

As of 2026-12-12 I decided that a person reviews every answer before it is relied on. So the target
is no longer raw accuracy. Each answer should be quick to check, and the system should flag its own weak answers:
unflagged answers correct about 95% of the time, at least 80% of wrong answers flagged, and the flag rate stated.
Signals and operating points were chosen on the 75 dev questions of the saved Sonnet headline run only. Test, all
150, the final-build rerun and the golden set were read, not tuned. Files: `results/review-threeway.json`,
`results/review-flags.json`, `results/review-sonnet.json` (final build, live flags),
`results/review-sonnet-scorecard.json`; code: `rag/review.py`, `rag/verify.py`, `eval/review_eval.py`.

**The targets are not met on test.** Final build, live, default flag, default scorer: test flag rate .35, 64% of
not-correct answers flagged, unflagged answers .837 correct. Lenient reading: 68% flagged, .878 unflagged. The 95% /
80% pair is reached only by flagging about three answers in four (the "broad" point, lenient, test: .73 flag rate,
95% caught, .950 unflagged). Dev looked better on the saved run (84% caught, .902 unflagged); at n=75 the signal
choice overfits dev.

### What the reviewer sees

Each answer's trace row carries:
- `final.definition` (prompt agent-v4): for an answer that rests on a calc deriving a figure (a ratio, margin,
  growth or difference), the formula in words with the line items. Example from the run: "quick ratio = (cash and cash
  equivalents + current marketable securities + net accounts receivable) / total current liabilities". It is
  enforced in code like the other answer rules: a missing definition is retried once, then the answer abstains. A calc
  that only restates or rescales one figure (`#4`, `5466312/1000`) needs none. The calculation itself is untouched.
  Final run: 71 of 71 derived answers carry a definition; 5 questions needed the definition retry; none abstained
  for it.
- `answer_cited`: the answer with each `[n]` rendered as `[doc p.N]` or `[XBRL <call id>]`.
- `review`: `needs_careful_check`, `reasons` (the flag signals that fired), all `signals`, and `verify` (the
  verifier's verdict, a one-sentence `problem`, its cost).

The reviewer reads the answer, the definition and the cited pages. A flagged answer says why: "caveat", "retried",
or, for example, "verify_off_question: the answer addresses only the Domestic segment, the question asks for the
total". The unflagged pool is where spot checks go.

### Three-way outcomes (step 1, $0 re-scoring)

Correct / abstained / wrong per question; confident-wrong rate = wrong answers given (not abstained) / all
questions. Default = the unchanged scorer. Lenient (labelled; not the headline) = trailing fraction zeros in numeric
golds read as padding, plus the 5 judge-rejected answers read as correct in substance. On the Sonnet headline this is
exactly the 12 "correct in substance" ids.

| Run | Reading | Dev c/a/w | Test c/a/w | All c/a/w | Confident-wrong dev / test / all |
| --- | --- | --- | --- | --- | --- |
| Sonnet headline (saved) | default | 50/2/23 | 56/2/17 | 106/4/40 | .307 / .227 / .267 |
| Sonnet headline (saved) | lenient | 57/2/16 | 61/2/12 | 118/4/28 | .213 / .160 / .187 |
| Haiku agent loop (saved) | default | 50/2/23 | 51/3/21 | 101/5/44 | .307 / .280 / .293 |
| Haiku agent loop (saved) | lenient | 55/2/18 | 57/3/15 | 112/5/33 | .240 / .200 / .220 |
| Sonnet final build (rerun) | default | 53/0/22 | 53/3/19 | 106/3/41 | .293 / .253 / .273 |
| Sonnet final build (rerun) | lenient | 57/0/18 | 56/3/16 | 113/3/34 | .240 / .213 / .227 |

Golden v4 (answerable 124): Sonnet 123/0/1 (confident-wrong .008), Haiku 117/5/2 (.016); unanswerable wrong answers 0/22
for both. On FinanceBench the system almost never abstains (3-5 of 150), so nearly every error reaches the reviewer as
a confident answer: about one in four under the default scorer, one in five under the lenient one.

### Signals

All signals are computed in code from the trace (`rag/review.py`), except the two `verify_*` ones. Those come from one
Haiku 5.5 call per answered question (`rag/verify.py`). The call sees only the question, the answer with its
definition, the cited pages and the get_fact/calc calls behind the answer. It is asked whether these support the
answer and whether the answer addresses exactly what was asked (company, period, item, scope, a direct yes/no). It
never changes the answer.

| Signal | Fires when | Saved Sonnet dev: fires / not correct |
| --- | --- | --- |
| no_answer | abstained, step or token cap, fallback | 2 / 2 |
| caveat | the answer narrows its scope or reports missing evidence ("only for", "the excerpts do not", "rather than") | 8 / 6 |
| hedge | approximately, may, unclear, not disclosed, assuming, ... | 9 / 4 |
| retried | a code check rejected an answer (definition-only retries excluded) | 4 / 3 |
| unsupported_calc_input | a calc operand behind the answer is in no cited passage, quote, the question or a tool output | 1 / 1 |
| verify_unsupported | verifier: the passages support the answer only partly, or not | 22 / 11 |
| verify_off_question | verifier: the answer does not address exactly what was asked | 11 / 6 |
| text_figure | numeric answer whose figure traces back to no get_fact call | 32 / 13 |
| verdict_question | yes/no or judgement question | 16 / 7 |
| ambiguous_metric | question or answer names a metric with several common definitions (quick ratio, working capital, EBITDA, adjusted, ...) | 26 / 8 |
| computed, not used | unsupported_answer_figure, mixed_periods, period_not_asked, few_citations, quote_not_verbatim, long_search | |

The default flag (`review.FLAG_SIGNALS`) is: no_answer, caveat, hedge, retried, unsupported_calc_input,
verify_unsupported, verify_off_question.

**Was the verification call needed? Yes.** The free signals alone flag 48% of not-correct answers at .798
unflagged accuracy (final run, all 150). With the call this rises to 64% / .835, with the flag rate going from .24 to
.35. Cost: $0.0002 per answer, measured live (147 answers, $0.030), under 1% of a Sonnet answer ($0.028). It does
not catch definition mismatches: those answers are consistent with their passages.

### Operating points

Flag rate / share of not-correct answers flagged / accuracy of unflagged answers. Abstentions count as flagged and
as not correct. The first block is the final-build rerun, read live (the flags are recomputed from the traces and
match the run's own `needs_careful_check` on 150 of 150).

| Operating point | Signals | Rerun test, default | Rerun all 150, default | Rerun all 150, lenient | Saved headline test, default |
| --- | --- | --- | --- | --- | --- |
| code only ($0) | no_answer, caveat, hedge, retried, unsupported_calc_input | .27 / .45 / .782 | .24 / .48 / .798 | .24 / .57 / .860 | .24 / .37 / .789 |
| **with verifier (default)** | code only + verify_unsupported, verify_off_question | **.35 / .64 / .837** | **.35 / .64 / .835** | .35 / .73 / .897 | .37 / .53 / .809 |
| broad | default + verdict_question, ambiguous_metric | .73 / .86 / .850 | .72 / .82 / .810 | .72 / .92 / .929 | .79 / .84 / .812 |
| widest | default + text_figure | .67 / .82 / .840 | .67 / .89 / .900 | .67 / .86 / .900 | .68 / .63 / .708 |

Accuracy of flagged answers, final build, all 150, default flag: .47 (so a flag roughly halves the odds that an
answer is right). Haiku agent loop (saved, same signals, not tuned on it), default flag, all 150: .52 / .76 / .833;
lenient .52 / .87 / .931.

Golden v4, held out (answerable 124, saved Sonnet run): flag rate .07 code only, **.16 default**, .25 broad, .84 widest.
text_figure fires on most golden answers because the model types XBRL-derivable figures into calc from the excerpts.
The default flag catches the one wrong answer. The saved Haiku golden run flags .45 under the default (its 40
golden retries make `retried` fire). Unanswerable wrong answers stay 0/22, since the flags never change an answer.

The trade-off: past the default flag, catching more errors gets expensive. Going from the default to "broad" flags
55 more answers to catch 8 more errors (final run, all 150, default): about six correct answers flagged per extra
error caught.

### Why the targets are out of reach with these signals

- Under the default scorer, 12 of the headline's 44 wrong answers are correct in substance (padded golds, judge
  strictness). Nothing in the answer or its evidence can flag them, and they sit in the unflagged pool.
- The 13 definition mismatches are answers that are internally consistent and supported by their passages, now with
  the definition spelled out. The verifier passes them. Only a topic signal (ambiguous_metric) reaches them, and it
  fires on many correct answers too. The `definition` field is aimed at this class: the reviewer sees the formula and
  can reject it in seconds, but that is a reviewer action, not a flag.

### Final-build rerun (step 5)

Sonnet 5.5, frozen retrieval, agent-v4 (definition field), live review block with the verification call, token cap
150K for Sonnet (`agent.MAX_QUESTION_TOKENS_BY_MODEL`). The dry-run estimate for 150 questions ($10.89, chars/4 with
no cache discount) was over the $9 limit I set for this rerun. So the run was made in two parts, each started only when its own
estimate plus the spend so far fitted under $9: the 75 test questions plus dev 01079 and 00669 ($2.08), then the other
73 dev questions ($2.12). Both parts used the same code, on the same day, warmed by their first question; the merge
record is `data/runs/review-sonnet-all.jsonl.merge.json`.

| | Dev | Test | All 150 | Numeric (52) | Model-computed numbers | $/question |
| --- | --- | --- | --- | --- | --- | --- |
| Headline (agent-v2), strict | .667 (50) | .747 (56) | .707 (106) | .846 | 0 | $0.0276 |
| Final build (agent-v4 + review), strict | .707 (53) | .707 (53) | **.707 (106)** | .846 | 0 (calc audit A0 B63 C1 27 C2 0 D0 E0) | $0.0278 + $0.0002 verify |

Accuracy did not drop. Paired, the rerun gains 9 and loses 9: dev +3, test -3. This is within generation noise
(about 3 per 75) plus judge noise (about 2). Median latency 5.1 s (test part) and 6.1 s (dev part).

**Budget fallbacks.** The 4 headline fallbacks (01079, 00476, 00669, 00206) had all hit the 100K token cap at step 5
(85-96K used), so the cap blocked the forced final step; raising the cap to 150K was justified. In the rerun, 00476
and 00669 used 6 steps and 116K / 114K tokens; both are now answered and correct. 01079 answered at step 1 this time
(wrong), and 00206 abstained at step 1. Neither came near a cap, so for those two the change is run-to-run variation,
not the cap.

Reproduce:
```
python -m filings_analyst.eval.review_eval threeway                 # $0
python -m filings_analyst.eval.review_eval verify --run sonnet_headline   # ~$0.03, cached
python -m filings_analyst.eval.review_eval flags                    # $0 given the verify caches
FA_NO_BATCH=1 python -m filings_analyst.rag.cli run-agent <headline flags> --model claude-sonnet-5-5 --verify \
  --out data/runs/review-sonnet.jsonl --max-requests 150 --max-usd 11
python -m filings_analyst.eval.review_eval live --predictions data/runs/review-sonnet-all.jsonl \
  --judgments data/runs/review-sonnet-all.judgments.jsonl
```

## What failed or is not done

- Recall at 10: .613 frozen / .760 new, target .90 (`w8-recall` fails), measured over a closed corpus of the 84
  gold filings.
- Provenance: the tool-call rule covers numeric answers only; quotes are recorded, not enforced; 30 of 93 headline
  numeric figures are literals read from text and passed through `calc`.
- Golden gap: 28.5 points, target 10 (`w8-golden-gap` fails); the golden set is easier by construction.
- Better retrieval did not raise accuracy measurably: Haiku dev -2 / test +5, Sonnet dev +1 / test -2; the dev
  differences are within judge noise.
- Latency: median 6.3 s end to end over 50 questions (5.7 s for the 41 without a follow-up search), target under 6 s
  for single-hop; `w8-latency` reads the all-50 median and fails. The new retrieval config, uncached, adds a median
  5.7 s (free GPU, p95 35.5 s) per question.
- Domain-relevant questions stay at .56: definitions and long free-text golds, not retrieval. A definitions block
  and a higher step budget did not clear the dev keep rule (round 2).
- Scorer: strict reads zero-padded golds as precision (7 headline answers). Decided: strict stays the headline
  (.707); the padding-tolerant reading (.753) is reported second, computed by code.
- Grading: 12 of the headline's 44 wrong answers are correct in substance (7 numeric-precision, 5 judge).
  Answers that add correct extra figures are sometimes marked wrong. The judge was checked only by my
  non-blind review of 50 single-pass answers at stage 1 (verdicts shown, all agreed, no agreement statistic
  committed), and not re-checked on agent answers.
- The golden set has not been hand-checked by a person.
- Stage 6 visual retrieval: recommendation drop (fusion page-recall gain, no answer gain, high cost); the `w6-keep-or-drop` sign-off is not yet recorded.
- Not built as planned: Qdrant (vectors stay in numpy files with exact search, fine at this corpus size); no UI or
  demo beyond the CLI.
- Reviewer targets (unflagged answers about 95% correct, at least 80% of wrong answers flagged): not met on test
  (.837 / 64% at a .35 flag rate); met under the lenient reading only at a .73 flag rate.
- The `w8-billing-cycle` sign-off is not yet recorded.

## Reproduce

Follow the [corpus and index setup](../README.md#prepare-the-corpus-and-index) first. The current agent uses
a revised prompt and stricter numeric checks. The following commands preserve the historical budget and
retrieval configuration for comparison. Use a fresh output name for each run.

```
# headline (Sonnet) and Haiku agent rows, frozen retrieval
FA_NO_BATCH=1 python -m filings_analyst.rag.cli run-agent --chunker template --min-chars 300 --retriever dense \
  --aliases edgar --filter company-year-type --rerank BAAI/bge-reranker-base --rerank-depth 50 --k-chunks 10 \
  --model claude-sonnet-5-5 --max-question-tokens 100000 --out data/runs/sonnet-replay.jsonl --max-requests 150 --max-usd 16
# new retrieval: replace --retriever/--rerank/--rerank-depth with --recall-config ens-mq100-route-div1
python -m filings_analyst.eval.cli judge --predictions data/runs/sonnet-replay.jsonl --cache data/runs/sonnet-replay.judgments.jsonl
python -m filings_analyst.eval.cli score --predictions data/runs/sonnet-replay.jsonl --judgments data/runs/sonnet-replay.judgments.jsonl \
  --split-file docs/splits/financebench-dev-test.json --traces data/runs/sonnet-replay.jsonl.trace.jsonl \
  --chunker template --min-chars 300 --out results/sonnet-replay.json
```
Postgres (XBRL facts) must be up for `get_fact`; set `FA_EMBED_DEVICE=cuda` with the CUDA/cuDNN DLL folders on PATH,
or the embedder runs on CPU without saying so.
