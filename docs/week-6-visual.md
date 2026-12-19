# Stage 6: visual retrieval experiment (ColQwen page images vs the text pipeline)

As of 2026-12-12. Milestone 6: "ColQwen page-image retrieval against the text pipeline on table-heavy pages"; exit check
"a results table, and a decision to keep or drop it". Results: `results/w6-visual.json` (ids and numbers only).
This note gives a recommendation; the keep-or-drop sign-off (`w6-keep-or-drop`) is not yet recorded.

## Setup

- **Model:** `vidore/colqwen2-v1.0` (ColQwen2, 2B, LoRA on `vidore/colqwen2-base`), via colpali-engine 0.3.18. Newer
  late-interaction models exist (colqwen2.5-v0.2 3B, Tomoro/OpenSearch ColQwen3 4B); they do not fit in bf16 next to the
  other GPU jobs on the 8 GB RTX 5060, so the 2B model is the one tested. Main runs use **4-bit NF4** loading
  (bitsandbytes) because another experiment held 5.7 to 7 GB of the card; bf16 needs 6.0 GB peak. A 53-question
  probe compares the two (below).
- **Separate venv:** `.venv-visual` (torch 2.13.0+cu130, colpali-engine, bitsandbytes, pypdfium2). The main venv has a
  CPU torch build, and colpali-engine would have replaced it, so the main venv is unchanged. Gitignored.
- **Pages:** rendered with pypdfium2 at 108 dpi, resized by the processor to its budget (mean 754 visual tokens per
  page). PNGs and fp16 multi-vectors are cached by content hash under `data/visual-cache/` (gitignored).
- **Code:** `src/filings_analyst/visual/` (`subset`, `fusion`: pure and tested; `colqwen`: GPU, runs in `.venv-visual`;
  `experiment`: candidate sets, text rankings, metrics; `answer_check`: the Haiku check). Retrieval defaults unchanged.

### Candidate pages (like for like)

Indexing every page is too slow, so each question gets a candidate set **inside its own document**: its gold pages, the
document's pages in the frozen text pipeline's depth-50 reranked pool, and seeded random pages of the same document up
to 40 (fewer when the document is shorter). 150 questions, 84 documents, **4,018 distinct pages**, mean 36.6 candidates
per question. Both systems rank the same candidates:

- **text:** the frozen config (bge-small dense, EDGAR aliases, company-year-type filter, bge-reranker-base over a depth-50
  pool) restricted to the candidates' chunks; pages ordered by best reranked chunk, other candidates by dense similarity.
- **visual:** MaxSim of the question's token vectors against each page's patch vectors.
- **rrf:** reciprocal rank fusion of the two page rankings; **blend:** alpha x minmax(text) + (1 - alpha) x minmax(visual).
  k = 5 and alpha = .5 were chosen on dev (grids 5/10/20/40/60 and 0 to 1 by .1); test was not used for any choice.
- **text_unrestricted** (reference): the frozen pipeline over the whole filtered corpus, as it runs today.

Metrics are page-level: R@k over the top k distinct pages, hit@10, MRR. (The frozen pipeline's own R@10 counts the
pages of its top 10 chunks: .613 unrestricted, .683 restricted.) Table-heavy: a gold page whose Docling table characters
are at least half its parsed characters (122 of 168 gold pages); a question is in the slice when any gold page is.

Two biases to keep in mind. Both systems are told the right document (a doc oracle), so absolute numbers are higher than
open-corpus ones. And the candidates contain the text pipeline's own hard negatives (its pool pages) but not the visual
model's, which flatters visual. The whole-document check below removes the second bias for 98 questions.

## Results (subset, 4-bit, page R@10 / hit@10 / MRR)

| Split | Slice | n | text unrestricted | text | visual | rrf (k=5) | blend (a=.5) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev | overall | 75 | .640 / .680 / .312 | .740 / .773 / .377 | .647 / .720 / .386 | .813 / .867 / .425 | **.847 / .907 / .450** |
| dev | table-heavy gold | 53 | .660 / .717 / .284 | .755 / .792 / .326 | .594 / .679 / .298 | .783 / .849 / .371 | **.840 / .906 / .404** |
| dev | multi-page gold | 20 | .350 / .500 / .232 | .525 / .650 / .259 | .625 / .900 / .337 | **.700 / .900 / .340** | .625 / .850 / .316 |
| test | overall | 75 | .631 / .680 / .364 | .738 / .787 / .430 | .738 / .773 / .443 | **.804 / .840 / .517** | .764 / .813 / .510 |
| test | table-heavy gold | 50 | .637 / .700 / .336 | .717 / .780 / .363 | .620 / .660 / .311 | **.770 / .800 / .420** | .737 / .800 / .441 |
| test | multi-page gold | 15 | .356 / .600 / .191 | .356 / .600 / .206 | **.556 / .733 / .324** | .489 / .667 / .307 | .489 / .733 / .296 |

R@1 / R@5 (all 150): text .237 / .583, visual .256 / .506, rrf .300 / .616, blend .310 / .657.

The 22 questions whose gold page is missing from the text pool (stage 3 group C): with the gold forced into the
candidates, restricted text reaches R@10 .295, visual .629, rrf .538, blend .386. Visual finds these pages more often,
but the comparison is the most favourable one for visual (its competitors are text's confusers plus random pages).

Hit@10 changes against restricted text (questions): visual +12 / -16 on dev, +11 / -12 on test; rrf +9 / -2 dev,
+7 / -3 test; blend +11 / -1 dev, +4 / -2 test.

### Whole-document check (98 questions, 40 documents, every page a candidate)

Same settings (k = 5, alpha = .5, not re-tuned). The 40 documents were chosen for most questions per extra page, so
they lean to shorter filings (mean 116 candidates per question; 3,769 pages).

| Split | n | text | visual | rrf | blend | same 98 questions on the subset: text / visual / blend |
| --- | --- | --- | --- | --- | --- | --- |
| dev | 52 | .750 | .606 | .808 | **.856** | .769 / .692 / .875 |
| test | 46 | .707 | .551 | .681 | **.768** | .779 / .725 / .790 |
| table-heavy gold, all | 57 | .754 | .421 | .684 | **.822** | .795 / .553 / .822 |
| multi-page gold, all | 11 | .318 | .439 | **.485** | .439 | .348 / .485 / .439 |

With every page in play, visual alone drops by .09 to .17 and falls well behind text; RRF no longer beats text on test.
The score blend keeps a gain: +.106 dev, +.061 test over restricted text.

### Table-heavy pages: the hypothesis does not hold

The design expected page images to help most on table-heavy pages. They help least: visual alone is below text on that
slice in every run (subset .607 vs .736, all 103 questions; whole document .421 vs .754). Financial statement pages
look alike as images (same grid, same headings across years and statements), and the distinguishing tokens are numbers
and row labels, which the text reranker reads directly. Where visual adds something is multi-page and text-missed
questions, i.e. ranking diversity, not table reading.

### Precision probe (53 questions, 691 pages, 17 short documents)

| | visual R@10 dev / test | blend R@10 dev / test | peak VRAM | pages/s |
| --- | --- | --- | --- | --- |
| bf16 | .885 / .864 | .962 / .815 | 5,988 MiB | 1.18 |
| 4-bit NF4 | .846 / .827 | .962 / .815 | 2,498 MiB | 1.17 |

4-bit costs about .04 R@10 for visual alone and nothing measurable after fusion. Throughput is the same: page
preprocessing and the vision tower dominate, not weight size.

### Answer-quality check (step 4)

Run because fusion beat text on dev by more than .07 R@10. 12 dev questions where a fused ranking newly put a gold page in
the top 10, each answered twice by the existing Haiku agent loop (search, get_fact, calc), starting from (A) the restricted
text top 10 chunks or (B) the best chunk of each fused top-10 page. Result: **A 8 / 12, B 9 / 12** (one question
flipped to correct, none to wrong). One question of twelve is not evidence of an answer gain. Spend $0.0354 agent +
about $0.003 judge, logged in `results/spend.jsonl`.

## Cost

| Item | Value |
| --- | --- |
| Indexing throughput | 1.17 pages/s uncontended (4-bit and bf16 alike); 0.64 pages/s while sharing the GPU; rendering +0.046 s/page |
| Query latency | encode 150 ms (bf16) to 190 ms (4-bit) median; MaxSim in numpy 99 ms for 37 pages, 176 ms for 116 pages |
| Peak VRAM | 2.5 GB (4-bit), 6.0 GB (bf16); the text embedder and reranker need the same card |
| Index size | 754 vectors x 128 dims per page = 193 KB/page (fp16); PNG cache ~215 KB/page |
| Full FinanceBench (368 PDFs, 53,901 pages) | ~12.8 h encode + 0.7 h render; 10.4 GB vectors (+11.6 GB PNGs if kept) |
| Stage 2 (200 EDGAR HTML filings) | ~27,800 page equivalents (93.6M parsed chars at 3,364 chars per PDF page): ~6.6 h, 5.4 GB. Needs a headless browser (Playwright/Chromium print-to-PDF) per filing, then rasterising; the page breaks are the renderer's, so "page" ids would not match the filer's pagination |
| Serving | a multi-vector index (Qdrant multivector or PLAID-style) instead of brute-force MaxSim beyond a few hundred pages |

## Recommendation: drop from the pipeline; keep the harness

Reasons:

1. Visual alone is worse than the text pipeline as soon as it competes with its own confusers (whole document:
   .580 vs .730 R@10 over 98 questions), and worst on the table-heavy pages it was meant to help.
2. The gain is in fusion only (blend +.06 to +.11 R@10, doc oracle), and the paired answer check shows no measurable
   answer gain (9 vs 8 of 12). Why is not measured here; one candidate cause is that the agent loop can search
   again when its first excerpts miss.
3. The cost is large for this laptop: about 13 GPU hours and 10 GB to index FinanceBench, a rendering pipeline for the
   HTML stage 2 corpus that does not exist yet, a second 2.5 to 6 GB model on an 8 GB card already shared by the
   embedder and reranker, and a multi-vector index.
4. Not measured: open-corpus retrieval (all candidates came from the right document) and documents longer than those in
   the whole-document check. Both would likely lower visual further.

The fusion gain does say the text page ranking has headroom (multi-page and text-missed questions). Cheaper text-side
levers aim at the same gap (page aggregation, page-diversified top 10: `docs/recall-experiments.md`). Revisit visual
retrieval only if a larger answer-level check shows a gain, or on hardware where a second model is free.

An alternative: keep visual as an opt-in fallback for multi-page questions only. Against it:
no router for "multi-page" exists, the slice is small (35 questions), and the whole-document numbers on it are n = 11.

## Reproduce

```
.venv/Scripts/python.exe -m filings_analyst.visual.experiment prepare --target 40          # CPU, ~25 min
PYTHONPATH=src .venv-visual/Scripts/python.exe -m filings_analyst.visual.colqwen --quant 4bit --batch 2 --need-mib 1900
.venv/Scripts/python.exe -m filings_analyst.visual.experiment evaluate --model-slug vidore-colqwen2-v1-0-4bit --run-name subset-4bit
# whole-document check: prepare --full, colqwen --plan data/visual-cache/plan-full40.json --suffix=-full,
# evaluate --full --only <scores file> --rrf-k 5 --alpha 0.5
FA_NO_BATCH=1 .venv/Scripts/python.exe -m filings_analyst.visual.answer_check --max-usd 0.25
```

`.venv-visual`: Python 3.13 venv; `pip install torch==2.13.0+cu130 torchvision==0.28.0+cu130 --index-url
https://download.pytorch.org/whl/cu130`, then `colpali-engine==0.3.18 pypdfium2 bitsandbytes==0.51.0` (colpali-engine
pulls the CPU torch from PyPI; reinstall the cu130 wheel with `--force-reinstall --no-deps` afterwards). The model loads
with `use_kernels=False` (the hub kernels need triton, which has no Windows wheel).
