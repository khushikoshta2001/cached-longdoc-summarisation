# Gap analysis

Literature check done on 2026-11-28. Sources: the arXiv API, OpenReview, Crossref, the ACL Anthology, the
SC and NeurIPS proceedings, plus web search; the CachED paper was read in full (TACL PDF and arXiv v2 HTML)
and its released code was read line by line (see `official_code_notes.md`). DBLP served a bot challenge and
the Semantic Scholar API returned HTTP 429 without a key, so citation-graph sweeps relied on web search.

This project is primarily a **reproduction**, so the "gap" question applies to the three upgrades, not to the
core method. We state plainly what already exists.

## What is already done

1. **The method itself.** CachED (`saxena2025cached`, TACL 2025) is published, with released code at
   `github.com/saxenarohit/CachED`. We are reproducing it, not claiming it. Our reproduction target is the
   mechanism and its memory/time profile on consumer-class hardware (one 24 GB RTX A5000 rather than the
   paper's 80 GB A100), plus a correctness property the paper asserts but does not test publicly.
2. **Gradient caching.** `gao2021gradcache` (RepL4NLP 2021) introduced cache-then-recompute for contrastive
   batches; CachED applies it along the sequence axis. Gradient checkpointing (`chen2016sublinear`) is the
   standard activation-memory baseline.
3. **Fusion in decoder.** `izacard-grave-2021-leveraging` (EACL 2021) established encoding segments
   independently and concatenating for the decoder. SLED (`ivgi2023sled`, TACL 2023) applied it to long text
   with **overlapping** chunks.
4. **Overlapping chunks (our U1) already exist.** SLED uses overlap. ScaleFormer
   (`du2025scaleformer`, SIGIR-AP 2025) reports an overlap ablation on SummScreen dev: ROUGE-L rises from
   19.6 at overlap 50 to 20.1 at overlap 150, and does not improve beyond 150. **U1 is therefore not a new
   idea.** What we did not find is an overlap measurement inside *gradient-cached, non-truncating* training,
   where overlap changes the number of encoder calls and hence both passes' cost; CachED itself names
   overlapping chunks as untested future work.
5. **Cross-chunk interaction over chunk representations (our U2) already exists in related forms.**
   ScaleFormer blends chunk-boundary vectors with cumulative directional averages of other chunks'
   boundary vectors, parameter-free, with alpha tuned on dev. Hierarchical Transformers
   (`liu2019hierarchical`, ACL 2019) model cross-document relations with attention instead of a flat
   sequence, but as an architecture trained as such. **U2 is therefore not a new idea either.** The
   differences in ours: it is a small *learned* transformer layer over mean-pooled chunk vectors whose output
   is added back to all token states; it is placed after the encoder so that gradient caching still applies
   unchanged; and it is evaluated with a clean add/remove ablation against the CachED baseline on identical
   data and seeds, which ScaleFormer does not report (it has only an alpha sweep, and no zero-fusion row).
6. **Document-boundary signals for multi-document input (our U3) already exist.** PRIMERA
   (`xiao2022primera`, ACL 2022) inserts `<doc-sep>` tokens; `ma2022docaware` (IJCNN 2022) adds a
   document-level positional encoding on top of the token-level one for multi-document summarization.
   **U3's components are prior art.** What we did not find is a comparison of article-aligned chunk
   boundaries against fixed-width windows *inside chunked gradient-cached training* on a multi-document news
   corpus, where the chunk boundary and the document boundary are two separate decisions.

## What we did not find prior work on

- **A published test that CachED's cached gradient equals the exact gradient of the same chunked-encoder
  model.** The paper derives it (Eq. 3) but reports no numerical check, and the released code does not
  contain one. Two details make this non-trivial and, in the released code, apparently unhandled: dropout
  draws different masks in the two encoder passes unless the RNG is saved and restored per chunk, and the
  shared encoder/decoder embedding in BART means zeroing encoder gradients after the decoder backward
  discards part of the true gradient. Our mandatory test addresses both. See `official_code_notes.md`.
- **CachED's memory/time curve on a 24 GB consumer GPU**, where the interesting question is the maximum
  trainable input length rather than throughput at 80 GB.
- **The three upgrades measured against the CachED baseline under one identical training budget**, with
  multiple seeds or bootstrap CIs, and with the memory and time cost of each upgrade reported alongside its
  ROUGE change.

## Closest papers and why this is not a duplicate

| Paper | What overlaps | What differs from ours |
|---|---|---|
| CachED, TACL 2025 (`saxena2025cached`) | the method itself | we reproduce it; we add a gradient-equality test, a consumer-GPU memory curve, and the three upgrades the authors list as future work |
| ScaleFormer, SIGIR-AP 2025 (`du2025scaleformer`) | overlapping chunks **and** cross-chunk fusion, same datasets and backbone | parameter-free boundary averaging, not a learned layer; drops most interior token states before the decoder; no gradient caching and no statement about training memory or truncation; no zero-fusion ablation; does not cite CachED |
| SLED, TACL 2023 (`ivgi2023sled`) | overlapping chunks with fusion-in-decoder | truncates the input during training (16K); no gradient caching |
| PRIMERA, ACL 2022 (`xiao2022primera`) | telling the model where documents begin | a separator token in a pretrained LED, with its own pretraining objective; not chunk-boundary alignment under gradient caching |
| `ma2022docaware`, IJCNN 2022 | document-level positional encoding for MDS | added to a standard Transformer; not combined with article-aligned chunking or gradient caching |

We claim no new algorithm. The contributions are a reproduction, a correctness test the original work does
not publish, and three ablations whose components are prior art and are cited as such.

## Scope changes from the original plan, and why

- **Dataset.** The brief suggested GovReport or QMSum; both are on the HuggingFace Hub
  (`ccdv/govreport-summarization`, and QMSum via `tau/scrolls`). We use **GovReport** as the main quality
  benchmark: its mean length (9,616 tokens) exercises roughly 10 chunks per document, and unlike QMSum it
  needs no per-chunk query prepending, which keeps the chunking comparison clean. QMSum is kept as a
  secondary run if the time budget allows.
- **Model and training budget.** BART-base on one 24 GB RTX A5000 shared with other users, not BART-large on
  an 80 GB A100 for 10 epochs. We therefore train on a **subset** and report its exact size, and we do not
  claim to match the paper's absolute ROUGE. The comparison that matters here is CachED vs the
  truncated-1024 baseline **under our own identical budget**, plus each upgrade against our CachED baseline.
- **BookSum and ScriptBase are out of scope** (mean 139K and 36K tokens): not reproducible in reasonable
  time on this hardware.

## What could not be verified

- Whether any follow-up paper has already added a learned cross-chunk layer to CachED specifically. Web
  searches for CachED follow-ups returned only one preprint that cites it in passing (a QMSum
  retrieved-span paper) and no cross-chunk-fusion follow-up. Without a working citation-graph API
  (DBLP blocked, Semantic Scholar rate-limited) we cannot rule one out.
- ScaleFormer's full overlap ablation: the figure's other points exist only as an image, so we have only the
  two values its text states (overlap 50 -> 19.6, overlap 150 -> 20.1 ROUGE-L).
- The CachED paper's reported "Greedy" vs "Beam size 4" decoding inconsistency (both appear in Table 5) could
  not be resolved from the paper.
- CachED's QMSum text claims an improvement of "5.7/3.0/2.6 ROUGE scores" over SLED, which does not match its
  own Table 1 (the difference against SLED BART-large is 4.7/3.0/2.6). We note the discrepancy rather than
  repeating either figure as ours.
