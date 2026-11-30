# Verification log

Every entry in `references.bib` was looked up on 2026-11-28 through public APIs, so the venue and
author fields can be audited. Sources: OpenReview (`api2.openreview.net`), Crossref
(`api.crossref.org`), the arXiv API (`export.arxiv.org`), and the ACL Anthology for the two entries
the APIs do not index.

DBLP could not be used (`dblp.org` and its mirrors served a bot challenge); the Semantic Scholar API
returned HTTP 429 without a key.

| Title (query) | OpenReview venue | Crossref container / year / DOI | arXiv id, date, comment |
|---|---|---|---|
| End-to-End Long Document Summarization using Gradient Caching | CoRR 2025; Trans. Assoc. Comput. Linguistics 2025 | Transactions of the Association for Computational Linguistics (2025) 10.1162/tacl.a.40 | - |
| Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup | - | Proceedings of the 6th Workshop on Representation Learning for NLP (RepL4NLP-2021) (2021) 10.18653/v1/2021.repl4nlp-1.31 | - |
| Efficient Long-Text Understanding with Short-Text Models | Trans. Assoc. Comput. Linguistics 2023 | Transactions of the Association for Computational Linguistics (2023) 10.1162/tacl_a_00547 | 2208.00748v3 2022-08-01 — Accepted for publication in Transactions of the Association for Computational Linguistics (TACL), 2023. Authors' final version (pre-MIT) |
| Unlimiformer: Long-Range Transformers with Unlimited Length Input | NeurIPS 2023; NeurIPS 2023 poster | Advances in Neural Information Processing Systems 36 (2023) 10.52202/075280-1543 | 2305.01625v3 2023-05-02 — NeurIPS 2023 |
| Longformer: The Long-Document Transformer | - | - | 2004.05150v2 2020-04-10 — Version 2 introduces the Longformer-Encoder-Decoder (LED) model |
| PRIMERA: Pyramid-based Masked Sentence Pre-training for Multi-document Summarization | - | Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers) (2022) 10.18653/v1/2022.acl-long.360 | 2110.08499v2 2021-10-16 — 19 pages, accepted at the main conference of ACL 2022 |
| Multi-News: a Large-Scale Multi-Document Summarization Dataset and Abstractive Hierarchical Model | - | Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (2019) 10.18653/v1/p19-1102 | 1906.01749v3 2019-06-04 — ACL 2019, 57th Annual Meeting of the Association for Computational Linguistics, Florence, Italy, 2019 |
| Efficient Attentions for Long Document Summarization | - | Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (2021) 10.18653/v1/2021.naacl-main.112 | 2104.02112v2 2021-04-05 — Accepted at NAACL 2021 as a long paper |
| QMSum: A New Benchmark for Query-based Multi-domain Meeting Summarization | - | Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (2021) 10.18653/v1/2021.naacl-main.472 | 2104.05938v1 2021-04-13 — Accepted by NAACL 2021 |
| BookSum: A Collection of Datasets for Long-form Narrative Summarization | EMNLP (Findings) 2022 | Findings of the Association for Computational Linguistics: EMNLP 2022 (2022) 10.18653/v1/2022.findings-emnlp.488 | 2105.08209v2 2021-05-18 — 19 pages, 12 tables, 3 figures |
| SummScreen: A Dataset for Abstractive Screenplay Summarization | - | Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers) (2022) 10.18653/v1/2022.acl-long.589 | 2104.07091v3 2021-04-14 — ACL 2022 |
| BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension | - | Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (2020) 10.18653/v1/2020.acl-main.703 | 1910.13461v1 2019-10-29 |
| Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer | JMLR | - | 1910.10683v4 2019-10-23 |
| Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering | - | Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics: Main Volume (2021) 10.18653/v1/2021.eacl-main.74 | - |
| Training Deep Nets with Sublinear Memory Cost | - | - | - |
| ZeRO: memory optimizations toward training trillion parameter models | SC 2020 | SC20: International Conference for High Performance Computing, Networking, Storage and Analysis (2020) 10.1109/sc41405.2020.00024 | 1910.02054v3 2019-10-04 |
| LoRA: Low-Rank Adaptation of Large Language Models | - | - | 2106.09685v2 2021-06-17 — Draft V2 includes better baselines, experiments on GLUE, and more on adapter latency |
| ROUGE: A Package for Automatic Evaluation of Summaries | - | - | - |
| BERTScore: Evaluating Text Generation with BERT | - | - | 1904.09675v3 2019-04-21 — Code available at https://github.com/Tiiiger/bert_score; To appear in ICLR2020 |
| LongT5: Efficient Text-To-Text Transformer for Long Sequences | - | Findings of the Association for Computational Linguistics: NAACL 2022 (2022) 10.18653/v1/2022.findings-naacl.55 | 2112.07916v2 2021-12-15 — Accepted in NAACL 2022 |
| Big Bird: Transformers for Longer Sequences | - | - | 2007.14062v2 2020-07-28 — Neural Information Processing Systems (NeurIPS) 2020 |
| Hierarchical Transformers for Multi-Document Summarization | - | Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (2019) 10.18653/v1/p19-1500 | 1905.13164v1 2019-05-30 — to appear at ACL 2019 |
| Generating Wikipedia by Summarizing Long Sequences | - | - | 1801.10198v1 2018-01-30 — Published as a conference paper at ICLR 2018 |
| SCROLLS: Standardized CompaRison Over Long Language Sequences | - | Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing (2022) 10.18653/v1/2022.emnlp-main.823 | 2201.03533v2 2022-01-10 — EMNLP 2022 |
| Document-aware Positional Encoding and Linguistic-guided Encoding for Abstractive Multi-document Summarization | CoRR 2022 | 2022 International Joint Conference on Neural Networks (IJCNN) (2022) 10.1109/ijcnn55064.2022.9892026 | 2209.05929v1 2022-09-13 |
| Attention Is All You Need | - | - | 1706.03762v7 2017-06-12 — 15 pages, 5 figures |
| Mixed Precision Training | - | - | 1710.03740v3 2017-10-10 — Published as a conference paper at ICLR 2018 |
| Decoupled Weight Decay Regularization | - | - | 1711.05101v3 2017-11-14 — Published as a conference paper at ICLR 2019 |
| A Divide-and-Conquer Approach to the Summarization of Long Documents | - | IEEE/ACM Transactions on Audio, Speech, and Language Processing (2020) 10.1109/taslp.2020.3037401 | 2004.06190v3 2020-04-13 |
| Summ^N: A Multi-Stage Summarization Framework for Long Input Dialogues and Documents | - | Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers) (2022) 10.18653/v1/2022.acl-long.112 | 2110.10150v2 2021-10-16 — ACL 2022 |

## Entries verified outside these three APIs

- **Lin (2004)**, ROUGE: BibTeX from `https://aclanthology.org/W04-1013.bib` (Text Summarization
  Branches Out, ACL workshop, pages 74-81). Neither Crossref nor arXiv indexes it.
- **Izacard & Grave (2021)**, Fusion-in-Decoder: BibTeX from
  `https://aclanthology.org/2021.eacl-main.74.bib` (EACL 2021); Crossref confirms the same DOI.
- **Chen et al. (2016)**, gradient checkpointing: arXiv 1604.06174 only; the arXiv title query returned
  no exact match in the automated pass, so the entry was built from the arXiv listing by hand and is
  marked as a preprint.
- **Vaswani et al. (2017)**: arXiv 1706.03762 confirmed; cited to NeurIPS 2017, which neither Crossref
  nor the arXiv comment field states, and which is the standard citation for this paper.
- **ScaleFormer (`du2025scaleformer`)**: added after the automated pass. arXiv 2511.10029, comments field
  reads "Accepted by SIGIR-AP'25"; the HTML front matter gives the SIGIR-AP 2025 proceedings and DOI
  `10.1145/3767695.3769513`.
- **CachED (`saxena2025cached`)**: the arXiv title query returned no match (the paper is indexed as
  2501.01805 but the title search did not hit it); Crossref gives TACL volume 13 and DOI
  `10.1162/tacl.a.40`, and OpenReview lists `Trans. Assoc. Comput. Linguistics 2025`. The ACL Anthology
  page `2025.tacl-1.58` confirms pages 1271-1297.
