# Literature notes: CachED reproduction and upgrades

Every entry was checked on 2026-11-28 against at least one of: OpenReview, Crossref (DOI), the arXiv API,
the ACL Anthology, or the SC/NeurIPS proceedings. BibTeX keys refer to `references.bib`; the per-entry
record of what each API returned is in `verification_log.md`. "Preprint" means no peer-reviewed venue was
found. Statements marked *(read)* come from the paper's own text or tables, read during this check
(the CachED paper was read in full from the TACL PDF and the arXiv v2 HTML; its released code is analysed
separately in `official_code_notes.md`). Everything else comes from the abstract.

## A. The paper we reproduce

**saxena2025cached**: End-to-End Long Document Summarization using Gradient Caching (TACL 2025, vol. 13, pp. 1271-1297)
- What: CachED turns any encoder-decoder into a long-document summarizer with no input truncation. The input
  is split into non-overlapping chunks of 1,024 tokens, each is encoded separately, the hidden states are
  concatenated and fed to the decoder (fusion-in-decoder), and training uses gradient caching: encode each
  chunk without building a graph, backprop the decoder to get the gradient at the concatenated states, then
  re-encode each chunk and inject its slice of that cached gradient *(read)*.
- Memory argument: calling the encoder K times in sequence and releasing memory after each call reduces the
  requirement from O(L^2/K) to O(L^2/K^2) *(read)*. The cost is that the encoder runs twice per step.
- Datasets and mean document lengths *(read)*: GovReport 9,616 tokens; SummScreenFD 8,417; QMSum 13,325;
  ScriptBase 35,956; BookSum-Book 139,219 (longest 642,376).
- Key results *(read)*, ROUGE-1/2/L/BERTScore: on GovReport, CachED BART-base 56.8/26.3/27.8/67.0 against
  SFT BART-base 50.2/19.0/23.7/63.4; on QMSum, CachED BART-large 38.9/14.0/24.6/62.5 against SLED BART-large
  34.2/11.0/22.0/58.3; on BookSum, CachED BART-large 42.8/10.5/18.8/54.4. Memory stays below 20 GB even at
  10^5 input tokens, while SLED and Unlimiformer run out at around 20,000 tokens *(read)*.
- Hyperparameters *(read)*: lr 1e-5, AdamW (0.9, 0.99), batch size 1 with effective batch 2, 1,024 linear
  warmup steps, a single A100 80GB; 10 epochs for GovReport and 20 for QMSum.
- Stated limitations *(read, Sec. 10)*: only encoder-decoder models; only BART (and T5) tried; and the one
  our U2 upgrade targets directly: "our method encodes chunks independently, restricting self-attention to
  local contexts within each chunk. This can potentially reduce the model's ability to capture long-range
  dependencies across chunks." The authors propose "overlapping chunks or additional attention layers over
  the chunk representations" as future work, which is exactly U1 and U2.
- Relation: we reproduce the mechanism and the gradient-caching correctness property, measure memory and
  time against a naive chunked baseline, and test the three upgrades the authors left open.

**gao2021gradcache**: Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup (RepL4NLP 2021)
- What: GradCache, the technique CachED adapts. The contrastive loss is decoupled from the encoder backward
  pass by caching the gradients of the representations, so a large batch can be processed in sub-batches at
  almost constant memory.
- Cost: one extra forward pass per sub-batch.
- Relation: the origin of the two-pass cache-then-reencode trick. CachED applies it along the sequence axis
  (chunks of one document) instead of the batch axis.

**chen2016sublinear**: Training Deep Nets with Sublinear Memory Cost (preprint, arXiv 1604.06174)
- What: gradient checkpointing, which trades recomputation for activation memory.
- Relation: CachED describes itself as "reminiscent of gradient checkpointing" but says it needs no low-level
  custom implementation *(read)*. This is our conceptual baseline for the memory/time trade-off, and we also
  report plain HF `gradient_checkpointing` as a comparison point.

## B. Long-document summarization: the baselines CachED is compared against

**ivgi2023sled**: Efficient Long-Text Understanding with Short-Text Models / SLED (TACL 2023)
- What: partitions the input into **overlapping** chunks, encodes each with a short-text encoder, and fuses
  in the decoder. Competitive with models up to 50x larger on SCROLLS.
- Limitation: the input is still truncated during training (16K in CachED's comparison *(read)*).
- Relation: the closest architectural neighbour. SLED already uses overlap, which is why our U1 upgrade
  (overlapping chunks inside CachED) is an interaction worth measuring rather than a new idea.

**bertsch2023unlimiformer**: Unlimiformer (NeurIPS 2023)
- What: offloads decoder cross-attention to a kNN index so every head retrieves its top-k keys; wraps a
  pretrained encoder-decoder with no new learned weights, and processes 500k-token BookSum inputs at test time.
- Limitation: training is still capped (16K in CachED's setup *(read)*), and CachED reports its kNN search
  causes a sharp rise in GPU time *(read)*.
- Relation: a different route to unbounded input: sparse retrieval of keys rather than exact fusion.

**beltagy2020longformer**: Longformer / LED (preprint, arXiv 2004.05150)
- What: local windowed plus task-motivated global attention, scaling linearly with length; LED is the
  encoder-decoder variant for generation, with a 16,384-token limit.
- Relation: the custom-architecture alternative. It needs its own pretraining; CachED needs none.

**zaheer2020bigbird**: Big Bird (NeurIPS 2020)
- What: sparse attention (local + global + random) that is a universal approximator and Turing complete,
  handling sequences 8x longer on similar hardware.
- Relation: context for efficient-attention approaches.

**guo2022longt5**: LongT5 (Findings of NAACL 2022)
- What: Transient Global attention plus PEGASUS-style pretraining in the T5 architecture.
- Relation: another long-input backbone; CachED applies to T5 but reports BART works better *(read)*.

**huang2021govreport**: Efficient Attentions for Long Document Summarization (NAACL 2021)
- What: Hepos, a head-wise-strided encoder-decoder attention, processing 10x more tokens; **introduces the
  GovReport dataset**, which is our main quality benchmark.
- Relation: the source of GovReport and a strong efficient-attention reference.

**gidiotis2020divide**: A Divide-and-Conquer Approach to the Summarization of Long Documents (IEEE/ACM TASLP 2020)
- What: splits a document and its summary into source-target pairs, summarizes each part, then combines.
- Relation: the alternative to end-to-end training: decompose the target too. CachED's claim is that proper
  end-to-end gradient descent beats such decompositions.

**zhang2022summn**: Summ^N (ACL 2022)
- What: a multi-stage split-then-summarize framework that handles arbitrary input length at fixed LM input size.
- Relation: another decomposition baseline, reported on GovReport, QMSum and SummScreen.

**liu2018generating**: Generating Wikipedia by Summarizing Long Sequences (ICLR 2018)
- What: treats Wikipedia generation as multi-document summarization, with a decoder-only model attending
  to very long sequences.
- Relation: early long-input summarization and the origin of the WikiSum setting.

**du2025scaleformer**: ScaleFormer: Span Representation Cumulation for Long-Context Transformer (SIGIR-AP 2025)
- What: splits the input into **overlapping** 1,024-token chunks (overlap O = 150), encodes each independently,
  and passes only each chunk's boundary states plus m = 300 randomly sampled interior states to the decoder.
  Its contribution is a **parameter-free cross-chunk fusion**: each chunk's boundary vectors are blended
  (alpha = 0.5) with cumulative directional averages of the boundary vectors of all preceding/following
  chunks *(read)*.
- Results *(read)*, GovReport test with BART-base, ROUGE-1/2/L: ScaleFormer 56.0/25.1/26.8, ScaleFormer+Middle
  57.0/25.7/27.7, against SLED 54.7/24.4/25.4 and Unlimiformer 56.6/26.3/27.6.
- Overlap ablation *(read, SummScreen dev, ROUGE-L only)*: overlap 50 gives 19.6 and overlap 150 gives 20.1;
  beyond 150 "provides no additional benefit". No value is reported for zero overlap, and the ablation figure's
  other points are only in an image.
- Limitation: it does **not** use gradient caching and says nothing about training memory or truncation, and
  it drops most interior token states before the decoder, so it is lossy by construction. It has no ablation
  that removes the fusion while holding everything else fixed (only an alpha sweep). It does not cite CachED.
- Relation: **the closest prior work to our U1 and U2 upgrades**, and the reason we do not claim either as new.
  Overlapping chunks in fusion-in-decoder already exist (SLED, ScaleFormer), and a cross-chunk mechanism over
  chunk-boundary representations already exists (ScaleFormer, parameter-free). Our contribution is narrower:
  measuring both inside gradient-cached, non-truncating training of all token states, with a clean
  add/remove ablation against the CachED baseline on identical data and seeds.

## C. Fusion in decoder

**izacard-grave-2021-leveraging**: Leveraging Passage Retrieval with Generative Models for Open Domain QA (EACL 2021)
- What: Fusion-in-Decoder. Passages are encoded independently and their states concatenated for the decoder,
  which then attends across all of them.
- Relation: the mechanism CachED inherits. CachED cites it directly and assumes "the encoder can
  sufficiently contextualize input tokens within a chunk, while the decoder is responsible for managing
  long-range dependencies" *(read)*. Our U2 upgrade tests whether relaxing that assumption helps.

## D. Multi-document news summarization (for upgrade U3)

**fabbri2019multinews**: Multi-News (ACL 2019)
- What: the first large-scale multi-document news summarization dataset, with an end-to-end model combining
  extraction and a single-document summarizer.
- Relation: our U3 dataset. Its examples are clusters of news articles separated by a delimiter, which gives
  a natural article-aligned chunk boundary to compare against fixed 1,022-token windows.

**xiao2022primera**: PRIMERA (ACL 2022)
- What: a pretrained multi-document model using an Entity Pyramid masked-sentence objective over LED, with
  `<doc-sep>` tokens marking document boundaries.
- Relation: the standard way to tell a model where documents start: a separator token. Our U3 instead aligns
  chunk boundaries to articles and adds a document-ID embedding, so the separator-token approach is the
  reference point we have to acknowledge rather than claim novelty over.

**liu2019hierarchical**: Hierarchical Transformers for Multi-Document Summarization (ACL 2019)
- What: encodes documents hierarchically and represents cross-document relations with attention rather than
  concatenating spans into a flat sequence.
- Relation: the hierarchical precedent for our U2 (a layer over chunk-level vectors). Their hierarchy is
  built into the architecture and pretraining; ours is a small layer added after a frozen-architecture
  encoder so that gradient caching still applies.

**ma2022docaware**: Document-aware Positional Encoding and Linguistic-guided Encoding for Abstractive MDS (IJCNN 2022)
- What: adds a document-level positional encoding to the usual token-level one, with a protocol for choosing
  the document encoding function, plus a dependency-relation mask.
- Relation: the closest prior work to U3's document-ID embeddings. We cite it as prior art; our contribution
  is only to test the idea inside gradient-cached chunked training.

## E. Datasets and backbones

**lewis2020bart**: BART (ACL 2020). The backbone: a denoising seq2seq model, 139M (base) / 406M (large),
with a 1,024-token input limit. We use BART-base.

**raffel2020t5**: T5 (JMLR 2020). The other backbone CachED tries, with a 512-token context.

**zhong2021qmsum**: QMSum (NAACL 2021). 1,808 query-summary pairs over 232 meetings; query-based, so each
chunk must carry the query. A secondary quality benchmark here.

**kryscinski2022booksum**: BookSum (Findings of EMNLP 2022). Paragraph, chapter and book-level narrative
summarization. CachED's extreme-length benchmark; beyond our hardware budget, so we do not run it.

**chen2022summscreen**: SummScreen (ACL 2022). TV transcripts paired with recaps.

**shaham2022scrolls**: SCROLLS (EMNLP 2022). The long-sequence benchmark suite SLED is evaluated on; it
packages GovReport and QMSum in a unified text-to-text format.

## F. Memory-efficient training and evaluation

**rajbhandari2020zero**: ZeRO (SC 2020). Removes optimizer/gradient/parameter redundancy in data-parallel
training. Orthogonal to CachED: it shards state across devices, while CachED cuts activation memory on one device.

**micikevicius2018mixed**: Mixed Precision Training (ICLR 2018). Half-precision storage with an fp32 master
copy and loss scaling. Relevant because our gradient-equality test must run in fp32 to be meaningful.

**loshchilov2019adamw**: AdamW (ICLR 2019). The optimizer CachED uses.

**hu2022lora**: LoRA (ICLR 2022). Used for CachED's Llama 3.1 8B baselines *(read)*, not for its own runs.

**lin-2004-rouge**: ROUGE (ACL workshop 2004). Our quality metric. CachED used the Perl ROUGE-1.5.5
package *(read)*; we use the Python `rouge-score` implementation and say so, since the two are not
numerically identical.

**zhang2020bertscore**: BERTScore (ICLR 2020). Token similarity from contextual embeddings; reported by
CachED with `microsoft/deberta-xlarge-mnli` *(read)*.

**vaswani2017attention**: Attention Is All You Need (NeurIPS 2017). The architecture, and the source of the
quadratic length cost that motivates all of the above.
