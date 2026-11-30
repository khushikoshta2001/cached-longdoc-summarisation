# Notes on the official CachED implementation

Source: `github.com/saxenarohit/CachED` (files `src/train.py`, `src/custom_bart.py`, `src/utils.py`,
read on 2026-11-28), alongside the paper (`saxena2025cached`, TACL 2025, read from the TACL PDF and the
arXiv v2 HTML). These notes record what the released code does, where it differs from the paper's
pseudocode, and the three places where we deliberately depart from it. They exist so that our
reproduction's choices are auditable.

## What the released code does

**Chunking.** `chunk_size = 1024 - 2`, so each chunk is `[BOS] + 1022 body tokens + [EOS]` and fits BART's
1024-position limit. Each chunk is a separate encoder call on its own `input_ids`, so **position ids restart
at 0 in every chunk**. The paper states this is deliberate: "we do not modify the positional encoding of the
underlying model, making our method independent of the positional embedding used by the backbone."
For QMSum the query is prepended to every chunk, and the chunk size shrinks accordingly
(`chunk_size = 1024 - 2 - len(query_ids)`).

**Concatenation.** The first chunk contributes `out[0][:-1]` (its EOS dropped), later chunks contribute
`out[0][1:-1]` (BOS and EOS dropped), so the decoder sees one BOS at the front and the markers between
chunks are removed.

**Gradient caching.** Step 1 runs the per-chunk encoder under `torch.no_grad()`. The concatenated states get
`requires_grad_(True)` and are passed to the decoder as `encoder_outputs`. After `loss.backward()`, the code
reads `outputs.encoder_last_hidden_state.grad` and re-encodes each chunk with grad enabled, calling
`torch.autograd.backward(chunk_states_slice, cached_gradient_slice)`.

## Three places where we depart, and why

### 1. Dropout RNG between the two encoder passes
The released code calls the encoder twice per step (once under `no_grad`, once to backprop) while the model
is in training mode, and does not synchronise the RNG. The dropout masks therefore **differ between the two
passes**, so the gradient is computed with respect to activations that were never the ones the decoder saw.
The result is a biased gradient rather than the exact one.

We save the CPU and CUDA RNG state before each chunk's first encode and restore it before that chunk's
re-encode, so both passes draw identical dropout masks. This is what makes exact gradient equality with a
naive full forward/backward possible, and our correctness test (`tests/test_gradient_equivalence.py`) asserts
it in training mode with dropout active, not only in eval mode.

### 2. Zeroing encoder gradients after the decoder backward
The released code calls `model.get_encoder().zero_grad()` after `loss.backward()`. In HuggingFace BART the
token embedding matrix is **shared** between encoder and decoder (`model.shared`), and `encoder.embed_tokens`
is that same parameter. Zeroing the encoder's parameter gradients therefore also discards the gradient the
**decoder** just contributed to the shared embedding.

We do not zero. The gradient from the decoder's embedding use and the gradient from the encoder's
re-encode must both accumulate, and our gradient-equality test fails if either is dropped. We verify this
claim directly in a test that checks the shared-embedding gradient specifically.

### 3. The final-chunk slice
After the forward loop the released code appends `out[0][-2:-1]` — the token before the last chunk's EOS —
even though the loop already added that chunk's `[1:-1]` slice, so one state appears twice. The backward loop
slices the last chunk differently again (`temp[:, 1:, :]` against `gradients[..., :temp.shape[1]]`), and
`last_iteration_index = L - (L % chunk_size)` is never reached by the loop when `L` is an exact multiple of
the chunk size. We could not reconcile these slices with each other or with the paper.

We use one consistent rule in both passes: chunk 0 keeps `[:-1]`, every later chunk keeps `[1:-1]`, and the
final chunk keeps `[1:]` so the sequence ends with exactly one EOS. The forward and backward slices are
produced by the same function, so they cannot drift apart, and the gradient test would fail if they did.

## Hyperparameters reported in the paper (Appendix A, Table 5)

Learning rate 1e-5; AdamW with beta1 0.9 and beta2 0.99; batch size 1 with effective batch size 2;
linear warmup over 1024 steps; chunk size 1024 for BART and 512 for T5; a single A100 80GB.
Epochs: 10 for GovReport, 20 for QMSum, 15 for ScriptBase, BookSum and SummScreenFD.
Evaluation with the Perl ROUGE-1.5.5 package and BERTScore with `microsoft/deberta-xlarge-mnli`.
The table lists both "Greedy" decoding and "Beam size 4" and does not reconcile them.
Maximum output length, training precision and dropout for the main runs are not stated.

The paper's own reported numbers that we compare against are quoted in `literature_notes.md`. We do not
reuse any of them as our own results.
