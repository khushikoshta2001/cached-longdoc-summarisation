# Resume bullet drafts

Every number below appears in a file under `results/`; the source file is named after each bullet.

## Recommended (pick two or three)

- Reproduced gradient caching for long-document summarization (CachED, TACL 2025) and confirmed its central
  claim over **3 training seeds**: whole-document training beats truncation at 1,024 tokens by
  **+5.05 ROUGE-1 / +5.69 ROUGE-2** (seed-averaged paired bootstrap, Holm-corrected over 12 tests), positive
  in every seed; a learned cross-chunk fusion layer targeting the authors' stated limitation adds
  **+3.22 ROUGE-1** for +1% time per step.
  *(results/seeds/seed_comparisons.csv, results/rouge_table.csv)*

- Showed that single-seed ablations were unreliable: re-training all 6 systems with 2 extra seeds on
  13 A100 GPUs **overturned 2 of 3 single-seed conclusions** (an "unsupported" upgrade became significant on
  all three ROUGE metrics; a "significantly harmful" one became a null result whose sign flips across seeds),
  and reported both the corrected and the original analyses side by side; a follow-up diagnostic showed the
  null upgrade (article-aligned chunking) costs **1.49x the encoder calls** with no per-document link to
  quality (Spearman ρ = 0.054).
  *(results/seeds/, results/comparisons.csv, results/u3_diagnostic/summary.csv)*

- Verified the exact-gradient property the paper derives but never tests: cached gradients match a naive
  full forward/backward on every parameter in fp32 **with dropout active**, which required saving and
  restoring RNG state per chunk; a negative-control test breaks the RNG restore and asserts the gradients
  then diverge. Found three silent defects in the released code (different dropout masks across the two
  encoder passes, `zero_grad()` discarding the decoder's gradient on the shared embedding, and an
  inconsistent final-chunk slice).
  *(results/gradcheck.txt; tests/test_gradient_equivalence.py; literature/official_code_notes.md)*

- Measured the memory/compute trade-off on an idle A100: at **65,536 tokens** gradient caching needs
  **3,899 MiB** against **24,297 MiB** for the naive chunked encoder (**6.23x less**) at **1.24x** the time
  per step, so whole-document training at that length fits a 24 GB card only with caching.
  *(results/memory_idle_gpu/memory_time.csv, results/derived_values.csv)*

- Built the reproduction as an auditable repo: CPU-only test suite (no GPU, no downloads), a 45-second
  end-to-end smoke test, a script that fails if any number in the README's results is not in `results/`, and a
  literature review of **31 API-verified references** that states plainly which upgrades are prior art.
  *(tests/, scripts/check_readme_claims.py, literature/)*

## Numbers deliberately NOT used

- No claim to have reproduced the paper's absolute ROUGE (56.8/26.3/27.8 on GovReport for CachED BART-base):
  our training budget is far smaller and the ROUGE implementation differs (Python `rouge-score`, not Perl
  ROUGE-1.5.5).
- No claim that the upgrades are novel: overlapping chunks and cross-chunk fusion both already exist
  (ScaleFormer, SIGIR-AP 2025; SLED, TACL 2023), and document-boundary signals exist (PRIMERA, ACL 2022).
- No single-seed effect sizes: the seed-13 numbers (+4.43 for fusion, "U1 not supported", "U3 hurts") are
  superseded by the seed-averaged analysis.
- No BART-large result: a scale-up was attempted but did not produce a valid run, so nothing is claimed
  about whether the fusion gain survives at larger scale.
