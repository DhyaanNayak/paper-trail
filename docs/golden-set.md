# Golden set (stage 2)

The set is original to this project, built from public SEC filings. This release includes only aggregate results and methodology. The private question set and changelogs are unavailable. Loader: `src/filings_analyst/eval/golden.py`.

**Status (v4, 2026-12-12): 146 questions, 124 answerable + 22 unanswerable.** How it was checked:
- Every XBRL-derived numeric gold is recomputed by code from the XBRL operands and found in the quoted table row of the filing (432 quoted number cells found verbatim in the raw filing HTML); every unanswerable question is checked by code against the corpus and the XBRL fact store.
- Independent blind recheck by a model, which saw the questions without the golds: v1 107 of 110 agreed (v2 fixed the rest), the 53 new or reworded v2 questions 53 of 53, the 36 text-grounded questions 36 of 36; the 5 v3 replacements were rechecked mixed with 6 answerable decoys. Disagreements were resolved in v2 to v4.
- Hand check by a person: **not recorded yet.** The gate check `w5-golden-hand-checked` stays open until that sign-off is recorded (see "Hand check" below).

Caveat: this is a regression set and easier than FinanceBench by construction (Sonnet .992 here vs .707 strict on FinanceBench): 71% of its answerable questions come from the XBRL facts the `get_fact` tool reads, and the questions name company, concept and fiscal year explicitly.

## Drafted 2026-12-11

110 questions, 22 per category, over the 200 stage 2 filings (`docs/stage2-companies.md`). No FinanceBench question was reused or paraphrased.

| Category | What it asks | How the gold was verified |
| --- | --- | --- |
| `single_fact` | one line item, one company, one fiscal year | XBRL fact as filed in that 10-K, and the same number found in a table row of that filing whose label matches the line item |
| `multi_year` | percent change, absolute change, or three-year total for one company, each year taken from its own 10-K | as above, per year; one XBRL tag across the years |
| `cross_company` | difference, ratio or sum of one line item for two companies, same fiscal year | as above, per company |
| `table_arithmetic` | a ratio or difference of two line items in one filing (margins, effective tax rate, current ratio, free cash flow, payout, debt to equity) | both operands as above, in the same filing |
| `unanswerable` | well-formed, but the evidence is not in the corpus: a corpus company's fiscal year before the corpus window (2014-2017), or a company that is not in the corpus | the number a correct answer needs (from XBRL company facts) appears in none of the relevant corpus filings at millions, thousands or billions scale |
| `unanswerable` (`not_reported`, v2) | an in-corpus company and an in-window year, but a figure that company does not report (R&D at a retailer or railroad, inventories at a payments or REIT company, gross profit at a carrier or utility) | no XBRL concept for it in fiscal year +/-1, no table row labelled with it, and no dollar amount within 200 characters of its name in the filing text |

## v2 (2026-12-11)

v1 is kept as `data/golden/stage2-golden-v1.jsonl`; per-id changes are in `data/golden/CHANGELOG-v2.md`. From the blind recheck: 15 dropped (two three-year sums of balance-sheet stocks, two cross-company pairs that were not like for like, one derivable "unanswerable", and 10 easy unanswerables replaced), 2 regolded (J&J sales now both years from the restated FY2024 10-K; CVS/Dow on net income attributable to each company), 36 reworded (definitions made explicit: attributable vs total net income, consolidated, gross vs net purchases, continuing operations, line-item names; precision stated on every percentage and ratio; wording varied), 15 new (2 multi-year, 2 cross-company, 11 in-window unanswerables). Unanswerable split: 5 out-of-window, 6 outside-company, 11 not-reported. Each row carries `operands` (tag, fiscal year, accession, value) and `formula`; the v2 build re-reads every operand from XBRL, checks it is in the quoted row, and recomputes the gold.

**v2.1 (after the second blind pass, 53/53 agreed):** the three inventory unanswerables (s2-un-29..31: "none / zero" was as defensible as "not found") and Duke gross profit (s2-un-33: constructible as revenue less fuel) were replaced by R&D questions s2-un-34..37; s2-my-08 now asks for the increase in dividends paid as a positive amount. v2.0 is kept as `data/golden/stage2-golden-v2.0.jsonl`. Known issue after the first scored run: the 5 out-of-window questions are answerable from the XBRL store (it holds every year).

**v3 (2026-12-12):** the first scored run answered 4 of 22 unanswerable questions with true pre-2021 values from the XBRL fact store, which holds each company's full history: the out-of-window questions were mislabelled. v3 checks every unanswerable question by code against both the corpus and the Postgres fact store (every alias of the concept, fiscal and calendar labels); 5 of 22 failed (all 5 out-of-window, including one the system abstained on) and were replaced by out-of-corpus companies whose facts are not loaded (s2-un-38..42). Unanswerable split: 11 outside-company, 11 not-reported. v2.1 is kept as `data/golden/stage2-golden-v2.1.jsonl`; per-id changes in `data/golden/CHANGELOG-v3.md`. A blind pass over the 5 replacements (mixed with 6 answerable decoys) is in `data/golden/blind/v3-questions.jsonl`.

**v4 (2026-12-12):** adds the 36 text-grounded answerable questions (`narrative`, `notes_table`, ids s2-nr-*/s2-nt-*, from `data/golden/stage2-golden-text.jsonl`, blind-checked 36/36, free-text golds judged): 146 questions, 124 answerable. v3 kept as `data/golden/stage2-golden-v3.jsonl`; `data/golden/CHANGELOG-v4.md`.

Verification counts: 88 `xbrl+text`, 22 `absence`, 0 by reading. (XBRL-derived 110; the text questions are verified by reading, see their rows.) A further cross-check found every number cell of every quoted row (432 cells) verbatim in the raw filing HTML. Questions are drafted from templates over XBRL facts (one wording per form, rotated), so they read uniformly; rewording by hand is fine as long as the gold does not change.

## Row schema (JSONL, one object per line)

| Field | Meaning |
| --- | --- |
| `id` | `s2-<sf|my|cc|ta|un>-NN` |
| `category` | one of the five above |
| `question` | the question text; names the fiscal year and, for numeric golds, the unit and rounding |
| `answer` | gold as text: `$12,345 million`, `-6.4%`, `1.13`, `$10.45`; `UNANSWERABLE` for the unanswerable category |
| `answerable` | `false` exactly for `unanswerable` |
| `value`, `unit`, `scale` | exact gold before display rounding; `USD` / `USD/share` / `percent` / `ratio`; `millions` / `units`; null when unanswerable |
| `companies` | `[{key, cik, name}]` (an outside company has `key` "" and `cik` null) |
| `fiscal_years` | the company's own fiscal year labels (`dei:DocumentFiscalYearFocus`) |
| `evidence` | `[{doc_name, accession, unit, citation, quote, header, url}]`: `unit` is the citation unit (see `docs/stage2-companies.md`), `quote` the verbatim table row, `header` the table's first row, `url` the filing on sec.gov. Empty when unanswerable |
| `derivation` | XBRL tag, fiscal year, accession and value of each operand, and the formula |
| `verification` | `{method: xbrl+text|absence|reading, date}` |
| `operands`, `formula` | v2: each operand `{tag, fy, accession, value}` and the formula the gold is computed with |
| `unanswerable_kind` | v2: `out_of_window` (none left in v3), `outside_company` or `not_reported` (reported per kind by `python -m filings_analyst.eval.cli score --golden`) |

`golden.as_questions` maps rows to `financebench.Question`, so the existing scorer and page-recall metrics apply with `(doc_name, unit)` in place of `(doc_name, page)`. Numeric golds parse with `metrics.parse_single_number`; questions state their unit ("in USD millions").

## Running and scoring

`--corpus stage2` on `fa-rag index|retrieve|run|run-numeric|run-agent` swaps in the golden questions and the stage 2 chunks (frozen chunking only) and moves the cache to `data/stage2/cache`, so the FinanceBench index is never touched. The company filter already allows several parsed companies, so cross-company questions keep both companies' filings; `get_fact` resolves the 25 new companies from Postgres.

```
# retrieval only, $0 (answerable questions; unanswerable ones have no evidence to recall)
python -m filings_analyst.rag.cli retrieve --corpus stage2 --chunker template --min-chars 300 --retriever dense --aliases edgar --filter company-year-type --rerank BAAI/bge-reranker-base --rerank-depth 50 --k-chunks 10 --out data/runs/s2-retrieve.jsonl
# agent loop (paid; FA_NO_BATCH=1, Postgres up)
python -m filings_analyst.rag.cli run-agent --corpus stage2 <same retrieval flags> --out data/runs/s2-agent.jsonl --max-requests 110 --max-usd N
# score: answerable questions in the scorecard; the unanswerable split under "unanswerable" and in the gate file
python -m filings_analyst.eval.cli score --golden data/golden/stage2-golden.jsonl --predictions data/runs/s2-agent.jsonl --traces data/runs/s2-agent.jsonl.trace.jsonl --chunker template --min-chars 300 --out results/s2-agent.json --unanswerable-out results/w5-unanswerable.json
```

Unanswerable scoring (`eval/unanswerable.py`): a prediction that is not abstained and has answer text or a numeric result is a wrong answer; `overall.wrong_answer_rate` = wrong / n (gate `w5-unanswerable`, < 0.05). Any missing prediction makes the rate null, so an incomplete run cannot pass. `by_kind` splits `out_of_window` (corpus company, earlier year) from `outside_company`.

## Hand check

```
.venv/Scripts/python.exe -m filings_analyst.stage2 golden-review     # validate, rewrite data/golden/review.csv and review.html
```

`review.html` shows one card per question (quote, link to the filing, derivation); record `correct` / `wrong` / `unclear` in the `verdict` column of `review.csv` (UTF-8 with BOM, opens in Excel). For a number, open the link and search for one number of the quoted row.

Known soft spots for the reviewer: line-item names differ across companies (a bank's "premises and equipment" answers "net property, plant and equipment"; "total revenue" is each company's top revenue line, e.g. "Net sales"); some quotes come from the MD&A or equity statement rather than the primary statement, where the same figure appears; units after the last `Item` heading (financial statements placed after Item 15/16) carry that item's label.
