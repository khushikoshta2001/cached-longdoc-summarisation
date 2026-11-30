# CachED reproduction: end-to-end long-document summarization with gradient caching

A reproduction of **"End-to-End Long Document Summarization using Gradient Caching"** (Saxena, Tang & Keller,
*TACL* 2025, vol. 13, pp. 1271–1297, [doi:10.1162/tacl.a.40](https://doi.org/10.1162/tacl.a.40)), plus the
three upgrades the authors list as future work. Official code: `github.com/saxenarohit/CachED`.

**Status.** Every number in the Results section comes from a file in [`results/`](results/) and each table
names its source. Tables are empty until a real run fills them.

## What CachED does

A 1,024-position encoder cannot train on a 10,000-token document. CachED splits the input into chunks,
encodes each separately, concatenates the hidden states for the decoder (fusion-in-decoder), and makes the
whole thing trainable without ever holding every chunk's activations in memory:

1. encode each chunk under `no_grad`, keeping only its output states;
2. concatenate, run the decoder, backprop to those states and **cache the gradient** there;
3. re-encode each chunk with grad and inject its slice of the cached gradient.

Peak memory becomes that of a single chunk plus the decoder, at the cost of running the encoder twice.

## The correctness property, and why it needs a test

The paper derives that this yields the exact gradient (its Eq. 3) but publishes no numerical check, and the
released code contains none. Our test asserts that the cached procedure and a naive full forward/backward
of the *same chunked-encoder model* leave identical `.grad` on every parameter, in fp32, to a tight
tolerance — including with dropout active.

Two details decide whether that equality holds. Both are handled here and, as far as we can tell from
reading it, neither is handled in the released code
(details and quotes in [`literature/official_code_notes.md`](literature/official_code_notes.md)):

- **Dropout RNG.** The encoder runs twice per step. With dropout on, the two passes draw different masks
  unless the RNG is controlled, so pass 3 differentiates a different function than the decoder saw — a
  silently biased gradient. We save the CPU/CUDA RNG state before each chunk's first encode and restore it
  before that chunk's re-encode. A deliberate negative-control test breaks the restore and asserts the
  gradients then **diverge**, so the dropout test cannot pass vacuously (e.g. because dropout was off).
- **The shared embedding.** BART ties the token embedding across encoder, decoder and output head. The
  released code calls `encoder.zero_grad()` after the decoder backward, which also discards the gradient the
  decoder just deposited on that shared matrix. We never zero between passes, and a test pins both
  contributions down.

**Chunk positions.** Each chunk is a separate encoder call on `[BOS] + body + [EOS]`, so position ids restart
at 0 in every chunk. This is the paper's deliberate choice ("we do not modify the positional encoding of the
underlying model"), which is what makes the method backbone-agnostic: the decoder's cross-attention carries
no positional bias over the source, so cross-chunk order is conveyed by content, not position. Chunk
boundaries are planned once in [`src/cached/chunking.py`](src/cached/chunking.py) and consumed by **both**
the forward concatenation and the backward gradient scatter, so the two cannot drift apart — in the released
code they are written twice and disagree for the final chunk.

## Systems

All systems share the backbone (`facebook/bart-base`), data, seed, optimizer, schedule and step budget.

| ID | System | What it tests |
|---|---|---|
| `trunc` | BART-base on the first 1024 tokens | the paper's truncated baseline |
| `cached` | CachED: non-overlapping chunks, whole document | the reproduction |
| `naive` | the same chunked model, one full forward/backward | what the cache saves (it OOMs on long inputs — that is the result) |
| `overlap` | **U1**: `stride < window` | do overlapping chunks help? |
| `fusion` | **U2**: a learned transformer layer over mean-pooled chunk vectors, added back to token states | the authors' stated limitation that chunks are encoded independently |
| `cached_mn` | CachED on Multi-News with fixed windows | the baseline U3 is measured against |
| `docid` | **U3**: article-aligned chunk boundaries + document-ID embeddings on Multi-News | does telling the model where articles begin help? |

`cached_mn` exists because comparing `docid` (Multi-News) against `cached` (GovReport) would compare
different test sets and different reference summaries. The reporting code **raises** rather than compare two
systems trained on different datasets.

**U2 is a strict addition.** The fusion layer's output projection is zero-initialised, so at initialisation
it leaves the loss bit-identical to the `cached` baseline (there is a test for this). Any measured change is
therefore attributable to what the layer learns, not to perturbing the pretrained encoder.

## Honest positioning of the upgrades

U1 and U2 are **not novel**, and the gap analysis says so. ScaleFormer (SIGIR-AP 2025) already combines
overlapping chunks with a cross-chunk mechanism over chunk-boundary representations on GovReport and
SummScreen with BART-base; SLED already uses overlap; PRIMERA and Ma et al. (IJCNN 2022) already supply
document-boundary signals for multi-document input. What we add is narrow: measuring these inside
gradient-cached, non-truncating training of *all* token states, with a clean add/remove ablation against the
CachED baseline on identical data and seeds. See
[`literature/gap_analysis.md`](literature/gap_analysis.md).

## How to run

```bash
python3.10 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
make test        # 37 CPU tests, seconds, no GPU and no downloads
make gradcheck   # just the gradient-equality property -> results/gradcheck.txt
make smoke       # every stage end to end on CPU with a tiny model (~45 s)
make memory      # peak memory and time vs input length, cached vs naive -> results/memory_time.{csv,png}
make full        # train and evaluate every system -> results/

# extra training seeds (data subsets and test set unchanged), then the seed-robustness analysis
python run.py --stage train --train-seed 14 --tag seed14   # -> runs/seed14/, results/seed14/
python run.py --stage train --train-seed 15 --tag seed15
python scripts/seed_analysis.py                           # -> results/seeds/
python run.py --stage memory --tag memory_idle_gpu        # memory curve on an idle GPU
python scripts/render_readme.py && python scripts/check_readme_claims.py
```

Every system is independent, so the seed runs parallelise one GPU per system; on PARAM Rudra (A100 80GB)
the 12 extra runs plus the memory curve took 36 minutes of wall-clock time on 13 GPUs.

Datasets download themselves from the Hub on first use and are tokenized into a disk cache, so re-runs and
resumed runs skip that work. Training checkpoints and predictions are written per system, and a re-run skips
any system that already finished.

**A note on Multi-News.** It is published with a legacy loading script that `datasets` 4.x refuses to run,
and the Hub's parquet conversion fails for the same reason. Rather than depend on an unvetted third-party
mirror, we read the dataset authors' own raw files (`data/*.src.cleaned`, `data/*.tgt`) from the official
repository and parse the `|||||` article separators ourselves.

**A note on the memory measurement.** This GPU was shared with another user's job for the whole session.
Peak-memory *ratios* at matched input length are unaffected, but the length at which the naive path runs out
of memory depends on how much memory was free at that moment, so `results/memory_time.csv` records
`gpu_free_mib_before` and `gpu_total_mib` for every measurement. On an idle 24 GB card the naive path would
reach further than the figure shows.

**A note on ROUGE.** We use the Python `rouge-score` package; the paper used the Perl ROUGE-1.5.5 package.
The two are close but not numerically identical, so our absolute ROUGE is **not** directly comparable with
the paper's. Within this repo every system is scored identically.

Two specifics worth stating, because they make naive side-by-side comparison with the paper misleading in
*both* directions. We report **ROUGE-Lsum** (longest common subsequence computed per sentence after
splitting, then aggregated), which scores substantially higher than the whole-string **ROUGE-L** that the
single "ROUGE-L" column of a summarization table usually denotes — so our L column will look better than the
paper's for the same model. Conversely our ROUGE-1/2 will look worse, because we train for a fixed small
step budget on a subset rather than 10 epochs of the full dataset. Neither difference says anything about
the method; only the within-repo comparisons do. Sentence splitting for `rougeLsum` uses a
regex rather than NLTK's punkt, because punkt will not load from a world-writable directory (the situation on
a shared machine) — the splitter is applied identically to predictions and references.

## Deviations from the paper, and why

| Paper | Here | Why |
|---|---|---|
| BART-large and BART-base, A100 80GB | BART-base; seed 13 on a shared RTX A5000 24GB, seeds 14–15 on A100 80GB | the hardware available |
| 10–20 epochs on full datasets | a fixed step budget on a documented subset | one shared 24GB GPU; the subset size is recorded in `results/*/data_stats.json` |
| 1,024 warmup steps | 100 | we train for far fewer total steps |
| GovReport, SummScreenFD, QMSum, ScriptBase, BookSum | GovReport, plus Multi-News for U3 | BookSum (mean 139K tokens) and ScriptBase (36K) are out of reach here |
| Perl ROUGE-1.5.5, BERTScore | Python `rouge-score` | see above |

Because of the reduced budget we do **not** claim to reproduce the paper's absolute ROUGE. The comparisons
we do make are internal and budget-matched: `cached` vs `trunc`, and each upgrade vs its own baseline.

## Results

**One-line answer.** The reproduction holds: training on the whole document with gradient caching beats
truncating at 1,024 tokens by **+5.05 ROUGE-1** averaged over three training seeds, positive in every seed.
Two of the three upgrades help: cross-chunk fusion (**U2**, +3.22 ROUGE-1), which targets the authors' own
stated limitation, and overlapping chunks (**U1**, +2.80 ROUGE-1). Article-aligned chunking with
document-ID embeddings (**U3**) has **no** significant effect.

**Three seeds overturned two single-seed conclusions.** With one training seed (seed 13, the first version
of this README) U1 looked "not supported" and U3 looked "significantly harmful". Re-training every system
with two more seeds (14, 15) showed both were seed noise: U1's gain has the same sign in all three seeds and
survives correction on every metric, while U3's single-seed drop reverses sign in seed 15. The single-seed
tables are kept below for comparison; the conclusions use the seed-averaged analysis.

**How the statistics work.** Every seed uses the same data subsets and the same 200 test documents; only
initialisation, dropout and data order change. For each planned comparison we report the difference within
each seed, and a paired bootstrap (10,000 resamples) over test documents of the **seed-averaged**
per-document ROUGE, Holm-Bonferroni corrected across all twelve planned tests
(`results/seeds/seed_comparisons.csv`, produced by `scripts/seed_analysis.py`).

### The correctness property holds exactly

Cached gradients equal a naive full forward/backward of the same chunked-encoder model on every parameter,
in fp32, **with dropout active** — which required saving and restoring the RNG state per chunk. A
negative-control test breaks that restore and asserts the gradients then diverge, so the dropout case
cannot pass vacuously. Tests also cover overlapping chunks, the fusion layer, document embeddings, and the
shared encoder/decoder embedding that the released code zeroes. See `results/gradcheck.txt`.

### Memory: what the cache buys

Measured on an otherwise idle 80 GB A100 (`results/memory_idle_gpu/memory_time.csv`):

| Input tokens | CachED peak | Naive peak | Naive / CachED |
|---|---|---|---|
| 8,192 | **1,593 MiB** | 3,956 MiB | 2.48x |
| 16,384 | **1,784 MiB** | 6,828 MiB | |
| 32,768 | **2,468 MiB** | 12,628 MiB | |
| 65,536 | **3,899 MiB** | 24,297 MiB | **6.23x** |

The naive path's memory grows linearly with input length, because every chunk's activations are held for the
backward pass; CachED's grows far more slowly, through the stored chunk output states and the decoder's
cross-attention over them, with only one chunk's encoder activations alive at a time. At
65,536 tokens gradient caching needs **6.23x less** memory for **1.24x** the time per step (2.48x and 1.26x
at 8,192). On a 24 GB card the naive path cannot train on 65,536 tokens at all, while CachED needs under
4 GB. A first measurement on the shared 24 GB card, where another user's job held 17.7 GB, ran out of
memory for the naive path at 16,384 tokens; it is kept in `results/memory_time.csv` as a record, and its
matched-length ratios agree with the idle-card run.

### The reproduction: CachED vs truncation at 1,024

| Metric | CachED − truncated, seed-averaged [95% CI] | Per seed (13 / 14 / 15) | Holm p |
|---|---|---|---|
| ROUGE-1 | **+5.05** [+3.75, +6.30] | +2.99 / +6.74 / +5.40 | <0.0001 |
| ROUGE-2 | **+5.69** [+5.05, +6.33] | +5.41 / +6.40 / +5.26 | <0.0001 |
| ROUGE-Lsum | **+4.68** [+3.48, +5.86] | +2.89 / +6.02 / +5.12 | <0.0001 |

All three survive correction and every seed agrees. The single-seed estimate (+2.99 ROUGE-1) was the
smallest of the three seeds, so the first README understated the effect. This is the paper's central claim
and it reproduces on GovReport, where
**99.9%** of training documents exceed 1,024 tokens (`runs/full/trunc/data_stats.json`), so the truncated
baseline never sees most of its input. The qualitative failure is visible in the outputs: for a report on
cell-cultured meat, the truncated model produced generic FDA/USDA inspection framing from the opening
paragraphs, while the non-truncated model stayed on topic.

### U1 — overlapping chunks: helps, but only visible across seeds

| Metric | overlap − CachED, seed-averaged [95% CI] | Per seed (13 / 14 / 15) | Holm p |
|---|---|---|---|
| ROUGE-1 | **+2.80** [+1.56, +4.02] | +2.23 / +3.06 / +3.10 | <0.0001 |
| ROUGE-2 | **+0.73** [+0.21, +1.24] | +0.45 / +0.82 / +0.91 | 0.0272 |
| ROUGE-Lsum | **+2.33** [+1.13, +3.49] | +1.49 / +3.01 / +2.49 | 0.001 |

With seed 13 alone nothing survived correction and two of three CIs included zero, so the first README did
not claim U1 helps. Seed 13 turns out to be the *smallest* of the three gains on every metric; averaging
over seeds removes enough initialisation noise that all three metrics survive correction, with the same
sign in every seed. The cost is real: the extra encoder calls take **19% more time per step** (1.149 s vs
0.967 s, both measured on the same RTX A5000 for seed 13). This agrees in direction with ScaleFormer
(SIGIR-AP 2025), which reports overlap helping when only chunk-boundary states and sampled interior tokens
reach the decoder; here it also helps when *all* token states are fused and the whole document is trained on
through gradient caching.

### U2 — cross-chunk fusion: works, and is nearly free

| Metric | fusion − CachED, seed-averaged [95% CI] | Per seed (13 / 14 / 15) | Holm p |
|---|---|---|---|
| ROUGE-1 | **+3.22** [+2.17, +4.26] | +4.43 / +0.98 / +4.26 | <0.0001 |
| ROUGE-2 | **+1.10** [+0.70, +1.49] | +1.53 / +0.24 / +1.54 | <0.0001 |
| ROUGE-Lsum | **+3.48** [+2.50, +4.46] | +4.53 / +1.60 / +4.31 | <0.0001 |

All three survive correction and every seed agrees on the sign, for **+1% time per step** (0.976 s vs
0.967 s) and **+4% peak memory** (3,825 vs 3,675 MiB). Seed variance is visible here too: seed 14's gain
(+0.98 ROUGE-1) is a quarter of the other two, so the single-seed +4.43 overstated the typical effect, and
the seed-averaged +3.22 is the number to quote. It is still the largest of the three upgrades, and it lands exactly on the
limitation the authors state: "our method encodes chunks independently, restricting self-attention to local
contexts within each chunk", for which they suggest "additional attention layers over the chunk
representations" as future work. A single transformer layer over mean-pooled chunk vectors, added back to
the token states after the encoder so gradient caching still applies unchanged, is enough.

Two things make this credible rather than an artifact. The layer's output projection is zero-initialised,
so at initialisation it leaves the loss bit-identical to the CachED baseline (there is a test for this) —
the gain comes from what it learns, not from perturbing the pretrained encoder. And the gradient-equality
test passes with the fusion layer in place, so the cached training of it is exact.

### U3 — article-aligned chunking with document-ID embeddings: no significant effect

| Metric | docid − CachED on Multi-News, seed-averaged [95% CI] | Per seed (13 / 14 / 15) | Holm p |
|---|---|---|---|
| ROUGE-1 | −0.38 [−0.94, +0.15] | −1.15 / −0.90 / +0.90 | 0.2188 |
| ROUGE-2 | −0.53 [−1.03, −0.05] | −0.95 / −0.60 / −0.04 | 0.0954 |
| ROUGE-Lsum | −0.43 [−0.96, +0.09] | −1.22 / −0.87 / +0.81 | 0.2188 |

With seed 13 alone, U3 looked **significantly worse** on two of three metrics after correction, and the first
README said it "hurts". Across three seeds nothing survives correction and the ROUGE-1 and ROUGE-Lsum
differences change sign in seed 15. The defensible statement is that telling the model where articles begin
does not help at this budget; it does not reliably hurt either.

**It does cost compute, measurably** (`results/u3_diagnostic/summary.csv`, `scripts/u3_chunk_diagnostic.py`).
Chunking each article on its own gives a short article a short chunk, so on the 200 Multi-News test
documents article alignment needs **1.49x the encoder calls** (3.72 against 2.5 chunks per document), each
chunk carries **507.3** real tokens on average against **758.5**, and **52.9%** of aligned chunks are under
half full. 83.5% of documents get extra chunks. That wasted capacity does **not** explain the quality
difference, though: across documents the number of extra chunks is unrelated to the seed-averaged ROUGE-1
difference (Spearman ρ = 0.054, p = 0.4492). So U3 is about 50% more encoder compute for no measurable gain.

This comparison is against `cached_mn`, CachED trained on Multi-News with fixed windows, **not** against
the GovReport run: comparing across datasets would compare different test sets and different reference
summaries, and the reporting code refuses to do it.

<!-- BEGIN GENERATED TABLES -->

### ROUGE F1 (%), mean [95% bootstrap CI], and training cost

| system    |   n_test | ROUGE-1              | ROUGE-2              | ROUGE-Lsum           | dataset   |   sec_per_step |   peak_gpu_mib |   final_train_loss |   steps |
|:----------|---------:|:---------------------|:---------------------|:---------------------|:----------|---------------:|---------------:|-------------------:|--------:|
| trunc     |      200 | 38.03 [36.85, 39.19] | 11.54 [10.98, 12.12] | 34.55 [33.46, 35.62] | main      |         0.1966 |         3530.3 |             2.9613 |    1500 |
| cached    |      200 | 41.02 [39.43, 42.62] | 16.95 [16.15, 17.75] | 37.44 [35.93, 38.94] | main      |         0.9666 |         3674.6 |             2.4207 |    1500 |
| overlap   |      200 | 43.25 [41.77, 44.69] | 17.40 [16.69, 18.11] | 38.93 [37.56, 40.28] | main      |         1.1492 |         3674.6 |             2.438  |    1500 |
| fusion    |      200 | 45.45 [43.73, 47.11] | 18.48 [17.64, 19.30] | 41.97 [40.32, 43.57] | main      |         0.9759 |         3824.6 |             2.4167 |    1500 |
| cached_mn |      200 | 45.81 [44.48, 47.15] | 18.03 [16.52, 19.62] | 41.34 [40.01, 42.68] | multinews |         0.3508 |         3148.1 |             2.4495 |    1500 |
| docid     |      200 | 44.66 [43.40, 45.93] | 17.08 [15.64, 18.59] | 40.12 [38.86, 41.42] | multinews |         0.3544 |         3149.6 |             2.4523 |    1500 |

### Paired comparisons (A - B, ROUGE points)

| A       | B         | metric    |   diff |     lo |     hi |      p |   n |   p_holm | significant_after_holm   |
|:--------|:----------|:----------|-------:|-------:|-------:|-------:|----:|---------:|:-------------------------|
| cached  | trunc     | rouge1    |  2.988 |  1.137 |  4.748 | 0.002  | 200 |   0.014  | True                     |
| cached  | trunc     | rouge2    |  5.406 |  4.545 |  6.248 | 0      | 200 |   0      | True                     |
| cached  | trunc     | rougeLsum |  2.889 |  1.147 |  4.535 | 0.0012 | 200 |   0.0096 | True                     |
| overlap | cached    | rouge1    |  2.232 |  0.242 |  4.134 | 0.0254 | 200 |   0.0792 | False                    |
| overlap | cached    | rouge2    |  0.45  | -0.326 |  1.223 | 0.2712 | 200 |   0.2712 | False                    |
| overlap | cached    | rougeLsum |  1.488 | -0.351 |  3.256 | 0.118  | 200 |   0.236  | False                    |
| fusion  | cached    | rouge1    |  4.425 |  2.663 |  6.187 | 0      | 200 |   0      | True                     |
| fusion  | cached    | rouge2    |  1.528 |  0.83  |  2.236 | 0      | 200 |   0      | True                     |
| fusion  | cached    | rougeLsum |  4.532 |  2.854 |  6.199 | 0      | 200 |   0      | True                     |
| docid   | cached_mn | rouge1    | -1.151 | -1.978 | -0.341 | 0.0052 | 200 |   0.026  | True                     |
| docid   | cached_mn | rouge2    | -0.952 | -1.779 | -0.148 | 0.0198 | 200 |   0.0792 | False                    |
| docid   | cached_mn | rougeLsum | -1.218 | -2.045 | -0.415 | 0.0032 | 200 |   0.0192 | True                     |

### Memory and time vs input length

| system   |   input_tokens |   n_chunks |   peak_mib |   sec_per_step | ok    | error                                                                                                                                                                                                    |
|:---------|---------------:|-----------:|-----------:|---------------:|:------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| cached   |           1024 |          2 |     1392.4 |         0.112  | True  | nan                                                                                                                                                                                                      |
| cached   |           2048 |          3 |     1557.6 |         0.1678 | True  | nan                                                                                                                                                                                                      |
| cached   |           4096 |          5 |     1570.1 |         0.284  | True  | nan                                                                                                                                                                                                      |
| cached   |           8192 |          9 |     1593.4 |         0.5212 | True  | nan                                                                                                                                                                                                      |
| cached   |          16384 |         17 |     1782.8 |         0.9955 | True  | nan                                                                                                                                                                                                      |
| cached   |          32768 |         33 |     2457.9 |         1.9562 | True  | nan                                                                                                                                                                                                      |
| cached   |          65536 |         65 |     3898.9 |         3.9036 | True  | nan                                                                                                                                                                                                      |
| naive    |           1024 |          2 |     1577.5 |         0.0831 | True  | nan                                                                                                                                                                                                      |
| naive    |           2048 |          3 |     1884.2 |         0.1282 | True  | nan                                                                                                                                                                                                      |
| naive    |           4096 |          5 |     2533.8 |         0.2221 | True  | nan                                                                                                                                                                                                      |
| naive    |           8192 |          9 |     3956.2 |         0.4148 | True  | nan                                                                                                                                                                                                      |
| naive    |          16384 |         17 |      nan   |       nan      | False | CUDA out of memory. Tried to allocate 12.00 MiB. GPU 0 has a total capacity of 23.55 GiB of which 14.31 MiB is free. Process 2024556 has 17.35 GiB memory in use. Including non-PyTorch memory, this pro |


### Training-seed robustness (BART-base)

Seeds: 13, 14, 15. Same data subsets and test documents for every seed; only initialisation, dropout and data order change.

### ROUGE F1 (%) per seed, mean and sd across seeds

| system    | dataset   | seeds    |   ROUGE-1 s13 |   ROUGE-1 s14 |   ROUGE-1 s15 |   ROUGE-1 mean |   ROUGE-1 sd |   ROUGE-2 s13 |   ROUGE-2 s14 |   ROUGE-2 s15 |   ROUGE-2 mean |   ROUGE-2 sd |   ROUGE-Lsum s13 |   ROUGE-Lsum s14 |   ROUGE-Lsum s15 |   ROUGE-Lsum mean |   ROUGE-Lsum sd |
|:----------|:----------|:---------|--------------:|--------------:|--------------:|---------------:|-------------:|--------------:|--------------:|--------------:|---------------:|-------------:|-----------------:|-----------------:|-----------------:|------------------:|----------------:|
| trunc     | main      | 13,14,15 |         38.03 |         35.58 |         35.34 |          36.32 |         1.49 |         11.54 |         10.83 |         10.94 |          11.11 |         0.38 |            34.55 |            32.43 |            32.11 |             33.03 |            1.32 |
| cached    | main      | 13,14,15 |         41.02 |         42.32 |         40.75 |          41.36 |         0.84 |         16.95 |         17.23 |         16.2  |          16.79 |         0.53 |            37.44 |            38.45 |            37.23 |             37.71 |            0.65 |
| overlap   | main      | 13,14,15 |         43.25 |         45.38 |         43.85 |          44.16 |         1.1  |         17.4  |         18.05 |         17.11 |          17.52 |         0.48 |            38.93 |            41.46 |            39.72 |             40.04 |            1.3  |
| fusion    | main      | 13,14,15 |         45.45 |         43.3  |         45.01 |          44.59 |         1.14 |         18.48 |         17.47 |         17.74 |          17.9  |         0.52 |            41.97 |            40.06 |            41.54 |             41.19 |            1    |
| cached_mn | multinews | 13,14,15 |         45.81 |         44.52 |         43.3  |          44.54 |         1.25 |         18.03 |         16.79 |         16.27 |          17.03 |         0.9  |            41.34 |            40    |            38.86 |             40.06 |            1.24 |
| docid     | multinews | 13,14,15 |         44.66 |         43.62 |         44.21 |          44.16 |         0.52 |         17.08 |         16.19 |         16.24 |          16.5  |         0.5  |            40.12 |            39.13 |            39.67 |             39.64 |            0.5  |

### Comparisons: per-seed differences and seed-averaged paired bootstrap (Holm-corrected)

| A       | B         | metric     |   n_seeds | diff_per_seed         |   min_seed_diff |   max_seed_diff | same_sign_all_seeds   |   diff_seed_avg |    lo |    hi |      p |   p_holm | significant_after_holm   |
|:--------|:----------|:-----------|----------:|:----------------------|----------------:|----------------:|:----------------------|----------------:|------:|------:|-------:|---------:|:-------------------------|
| cached  | trunc     | ROUGE-1    |         3 | +2.99 / +6.74 / +5.40 |            2.99 |            6.74 | True                  |            5.05 |  3.75 |  6.3  | 0      |   0      | True                     |
| cached  | trunc     | ROUGE-2    |         3 | +5.41 / +6.40 / +5.26 |            5.26 |            6.4  | True                  |            5.69 |  5.05 |  6.33 | 0      |   0      | True                     |
| cached  | trunc     | ROUGE-Lsum |         3 | +2.89 / +6.02 / +5.12 |            2.89 |            6.02 | True                  |            4.68 |  3.48 |  5.86 | 0      |   0      | True                     |
| overlap | cached    | ROUGE-1    |         3 | +2.23 / +3.06 / +3.10 |            2.23 |            3.1  | True                  |            2.8  |  1.56 |  4.02 | 0      |   0      | True                     |
| overlap | cached    | ROUGE-2    |         3 | +0.45 / +0.82 / +0.91 |            0.45 |            0.91 | True                  |            0.73 |  0.21 |  1.24 | 0.0068 |   0.0272 | True                     |
| overlap | cached    | ROUGE-Lsum |         3 | +1.49 / +3.01 / +2.49 |            1.49 |            3.01 | True                  |            2.33 |  1.13 |  3.49 | 0.0002 |   0.001  | True                     |
| fusion  | cached    | ROUGE-1    |         3 | +4.43 / +0.98 / +4.26 |            0.98 |            4.43 | True                  |            3.22 |  2.17 |  4.26 | 0      |   0      | True                     |
| fusion  | cached    | ROUGE-2    |         3 | +1.53 / +0.24 / +1.54 |            0.24 |            1.54 | True                  |            1.1  |  0.7  |  1.49 | 0      |   0      | True                     |
| fusion  | cached    | ROUGE-Lsum |         3 | +4.53 / +1.60 / +4.31 |            1.6  |            4.53 | True                  |            3.48 |  2.5  |  4.46 | 0      |   0      | True                     |
| docid   | cached_mn | ROUGE-1    |         3 | -1.15 / -0.90 / +0.90 |           -1.15 |            0.9  | False                 |           -0.38 | -0.94 |  0.15 | 0.1646 |   0.2188 | False                    |
| docid   | cached_mn | ROUGE-2    |         3 | -0.95 / -0.60 / -0.04 |           -0.95 |           -0.04 | True                  |           -0.53 | -1.03 | -0.05 | 0.0318 |   0.0954 | False                    |
| docid   | cached_mn | ROUGE-Lsum |         3 | -1.22 / -0.87 / +0.81 |           -1.22 |            0.81 | False                 |           -0.43 | -0.96 |  0.09 | 0.1094 |   0.2188 | False                    |


### Quantities the prose derives from the tables

From `results/derived_values.csv`, computed from the files above.

|   longest_length_both_fit |   cached_peak_mib_at_that_length |   naive_peak_mib_at_that_length |   memory_reduction_factor |   time_cost_factor |   memory_reduction_factor_at_8192 |   time_cost_factor_at_8192 |   cached_longest_measured_tokens |   cached_peak_mib_at_longest |
|--------------------------:|---------------------------------:|--------------------------------:|--------------------------:|-------------------:|----------------------------------:|---------------------------:|---------------------------------:|-----------------------------:|
|                     65536 |                           3898.9 |                         24296.6 |                      6.23 |               1.24 |                              2.48 |                       1.26 |                            65536 |                       3898.9 |

<!-- END GENERATED TABLES -->

## Limitations

- **The training budget is far smaller than the paper's**, so absolute ROUGE is not comparable: 1,500
  optimizer steps on a 2,000-document subset with BART-base on a shared 24 GB RTX A5000 (seed 13) and
  A100 80GB GPUs (seeds 14 and 15), against the
  paper's 10 epochs of full GovReport on an 80 GB A100 with BART-base and BART-large. Subset sizes and
  length statistics are recorded in `runs/full/*/data_stats.json`. Every comparison here is internal and
  budget-matched; none is against the paper's numbers.
- **ROUGE is not comparable with the paper's in either direction.** We use the Python `rouge-score`
  package, the paper used Perl ROUGE-1.5.5. We report **ROUGE-Lsum** (per-sentence LCS), which scores
  higher than the whole-string **ROUGE-L** usually meant by a bare "ROUGE-L" column, so our L looks better;
  and our ROUGE-1/2 look worse because of the step budget. Neither difference says anything about the method.
- **Three seeds is still few.** Seed-averaging removed enough noise to overturn two single-seed
  conclusions, which is exactly why three is a floor rather than a ceiling: the seed-level standard deviation
  of a system's ROUGE-1 is 0.5 to 1.5 points (`results/seeds/seed_summary.csv`), the same order as the
  smaller effects. The bootstrap is over test documents of seed-averaged scores; it does not resample seeds.
- **Seeds ran on two kinds of GPU.** Seed 13 trained on a shared RTX A5000, seeds 14 and 15 on A100 80GB
  (PARAM Rudra). Quality numbers are unaffected beyond normal floating-point nondeterminism, but
  `sec_per_step` is only comparable within a seed, which is why every time ratio quoted above uses seed 13.
- **No BookSum or ScriptBase.** The paper's extreme-length benchmarks (mean 139K and 36K tokens) are out of
  reach at this budget, so the claim that gradient caching scales to book length is reproduced only as a
  memory/time measurement up to 65,536 synthetic tokens, not as a quality result.
- **`naive` is not trained.** It is mathematically identical to `cached`, so training it would only burn
  GPU time; it appears solely in the memory/time comparison, which is its purpose.
- **U1 and U2 are not novel**, and the gap analysis says so: ScaleFormer (SIGIR-AP 2025) already combines
  overlapping chunks with a cross-chunk mechanism, SLED already uses overlap, and PRIMERA and Ma et al.
  (IJCNN 2022) already provide document-boundary signals. What is new here is measuring them inside
  gradient-cached, non-truncating training of all token states, with a clean add/remove ablation and
  corrected statistics.
- **The U3 diagnostic is correlational.** It measures the capacity cost of article alignment exactly, and
  finds no per-document link between that cost and ROUGE. It does not separate the two halves of U3
  (aligned boundaries and document-ID embeddings), which would need a system with only one of them.
- **Only one backbone.** Everything is BART-base. The paper also reports T5 and BART-large; whether U2's
  gain survives at larger scale is untested.

## References

See [`literature/references.bib`](literature/references.bib) (31 verified entries),
[`literature/literature_notes.md`](literature/literature_notes.md),
[`literature/gap_analysis.md`](literature/gap_analysis.md),
[`literature/official_code_notes.md`](literature/official_code_notes.md) and
[`literature/verification_log.md`](literature/verification_log.md).
