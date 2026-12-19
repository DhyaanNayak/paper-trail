# Stage 2 corpus: companies, filings, citation unit

Chosen 2026-12-11. The list is code: `src/filings_analyst/stage2/companies.py`.

## Companies (40)

Rule used: large US filers with full XBRL company facts, every GICS sector represented, 15 companies that are also in FinanceBench (so stage 2 overlaps the tuned corpus a little and the same company key is used in both) and 25 that are not (so the golden set mostly measures companies the pipeline was never tuned on). Fiscal year ends vary on purpose (January retailers, June, September, October), because fiscal vs calendar year is one of the domain's known traps.

| Key | Ticker | CIK | Sector | FinanceBench |
| --- | --- | --- | --- | --- |
| 3M | MMM | 66740 | Industrials | yes |
| AMAZON | AMZN | 1018724 | Consumer Discretionary | yes |
| AMD | AMD | 2488 | Information Technology | yes |
| AMERICANEXPRESS | AXP | 4962 | Financials | yes |
| BOEING | BA | 12927 | Industrials | yes |
| COCACOLA | KO | 21344 | Consumer Staples | yes |
| COSTCO | COST | 909832 | Consumer Staples | yes |
| CVSHEALTH | CVS | 64803 | Health Care | yes |
| JOHNSON_JOHNSON | JNJ | 200406 | Health Care | yes |
| JPMORGAN | JPM | 19617 | Financials | yes |
| LOCKHEEDMARTIN | LMT | 936468 | Industrials | yes |
| MICROSOFT | MSFT | 789019 | Information Technology | yes |
| NIKE | NKE | 320187 | Consumer Discretionary | yes |
| PEPSICO | PEP | 77476 | Consumer Staples | yes |
| VERIZON | VZ | 732712 | Communication Services | yes |
| APPLE | AAPL | 320193 | Information Technology | no |
| ALPHABET | GOOGL | 1652044 | Communication Services | no |
| NVIDIA | NVDA | 1045810 | Information Technology | no |
| CONOCOPHILLIPS | COP | 1163165 | Energy | no |
| CHEVRON | CVX | 93410 | Energy | no |
| NEXTERAENERGY | NEE | 753308 | Utilities | no |
| DUKEENERGY | DUK | 1326160 | Utilities | no |
| UNITEDHEALTH | UNH | 731766 | Health Care | no |
| MERCK | MRK | 310158 | Health Care | no |
| ABBOTT | ABT | 1800 | Health Care | no |
| PROCTERGAMBLE | PG | 80424 | Consumer Staples | no |
| HOMEDEPOT | HD | 354950 | Consumer Discretionary | no |
| TARGET | TGT | 27419 | Consumer Staples | no |
| MCDONALDS | MCD | 63908 | Consumer Discretionary | no |
| STARBUCKS | SBUX | 829224 | Consumer Discretionary | no |
| CATERPILLAR | CAT | 18230 | Industrials | no |
| DEERE | DE | 315189 | Industrials | no |
| UNIONPACIFIC | UNP | 100885 | Industrials | no |
| UPS | UPS | 1090727 | Industrials | no |
| VISA | V | 1403161 | Financials | no |
| BANKOFAMERICA | BAC | 70858 | Financials | no |
| COMCAST | CMCSA | 1166691 | Communication Services | no |
| DISNEY | DIS | 1744489 | Communication Services | no |
| DOW | DOW | 1751788 | Materials | no |
| PROLOGIS | PLD | 1045609 | Real Estate | no |

Left out on purpose: Exxon Mobil (its ticker now maps to a new holding-company CIK with a short filing history), Honeywell (mid-separation in 2026), Linde (Irish domicile), and FinanceBench's Foot Locker (delisted, no CIK match).

## Filings

`python -m filings_analyst.stage2 select` takes, per company, the five original 10-Ks (no 10-K/A) with the latest report periods, reading older submission pages when `filings.recent` is short (banks). Result on 2026-12-11: 200 filings, 1.02 GB of HTML, fiscal years 2021-2026 depending on the year end. The fiscal year in each doc name is the filing's own `dei:DocumentFiscalYearFocus` (Target's year ending 2026-01-31 is `TARGET_2025_10K`).

## Citation unit

EDGAR HTML has no pages. The parser (`stage2/htmlparse.py`) splits each filing into **units**: a unit starts at every `Item N.` heading, and at any other heading once the current unit holds 1,500 characters; a unit that reaches 8,000 characters closes at the next element (tables are never split). Units are numbered from 0 in document order. A citation is **(accession, unit)**, shown as `APPLE_2026_10K u39 (Item 8)`. The unit is stored in `Element.page` and therefore in `Chunk.page` and the chunk id (`doc:unit:idx`), so the existing retrieval and page-recall code works unchanged with units in place of PDF pages. Each filing's units (item, first heading, size) are in `data/stage2/elements/<doc>.units.jsonl`. Units are stable for a given filing because the parse is deterministic and the source file is content-hashed in `data/edgar/manifest.jsonl`; a parser change can renumber them, so golden-set evidence records the quote as well as the unit.

## Known parse limits

- `CONOCOPHILLIPS_2021_10K` (Certent-generated) lays tables out as positioned `div`s, not `table` elements: its tables come through as one text line per cell, so table chunks are missing for that filing.
- McDonald's 10-Ks are written as an annual report without `Item` headings; units still break at headings, but `item` is empty.
