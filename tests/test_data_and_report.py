"""Data handling, article-aligned chunking, metrics and the cross-dataset comparison guard. CPU only."""
from __future__ import annotations

import numpy as np
import pytest

from cached.chunking import plan_chunks, validate
from cached.data import (MULTINEWS_SEP, Example, _clean_multinews, _load_cache, _save_cache,
                         _tokenize_articles, article_boundaries, length_stats)
from cached.evaluate import bootstrap_ci, paired_bootstrap, rouge_per_example
from cached.train import SYSTEM_DATASET, SYSTEMS, TrainConfig, aligned_plan


class WordTok:
    """Whitespace tokenizer with the HF call signature."""
    name_or_path = "word-tok"

    def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None):
        ids = [abs(hash(w)) % 1000 for w in text.split()]
        if truncation and max_length:
            ids = ids[:max_length]
        return {"input_ids": ids}


def test_clean_multinews_removes_newline_markers():
    assert _clean_multinews("a NEWLINE_CHAR NEWLINE_CHAR b") == "a b"
    assert _clean_multinews("  spaced   out  ") == "spaced out"


def test_tokenize_articles_labels_every_token():
    doc = f"one two three {MULTINEWS_SEP} four five {MULTINEWS_SEP} six"
    ids, doc_ids = _tokenize_articles(doc, WordTok())
    assert len(ids) == len(doc_ids) == 6
    assert doc_ids.tolist() == [0, 0, 0, 1, 1, 2]
    assert article_boundaries(doc_ids) == [0, 3, 5]


def test_article_boundaries_edge_cases():
    assert article_boundaries(None) == [0]
    assert article_boundaries(np.array([], dtype=np.int32)) == [0]
    assert article_boundaries(np.zeros(5, dtype=np.int32)) == [0]


def test_cache_roundtrip_with_equal_and_unequal_lengths(tmp_path):
    """Equal-length rows used to collapse into a 2-D object array and come back unusable."""
    for lengths in ([4, 4, 4], [3, 7, 5]):
        ex = [Example(np.arange(n, dtype=np.int32), np.arange(n + 1, dtype=np.int32),
                      np.zeros(n, dtype=np.int32)) for n in lengths]
        p = tmp_path / f"c{len(lengths)}_{lengths[0]}.npz"
        _save_cache(p, ex)
        back = _load_cache(p)
        assert [len(e.input_ids) for e in back] == lengths
        for a, b in zip(ex, back):
            assert np.array_equal(a.input_ids, b.input_ids)
            assert np.array_equal(a.labels, b.labels)
            assert b.input_ids.dtype == np.int32  # must be numeric, not object


def test_cache_roundtrip_without_doc_ids(tmp_path):
    ex = [Example(np.arange(5, dtype=np.int32), np.arange(3, dtype=np.int32), None)]
    p = tmp_path / "nodoc.npz"
    _save_cache(p, ex)
    assert _load_cache(p)[0].doc_ids is None


def test_length_stats():
    ex = [Example(np.zeros(n, dtype=np.int32), np.zeros(5, dtype=np.int32), None) for n in (100, 2000, 3000)]
    s = length_stats(ex)
    assert s["n_examples"] == 3 and s["input_tokens_max"] == 3000
    assert s["frac_longer_than_1024"] == pytest.approx(2 / 3, abs=1e-4)


def test_aligned_plan_never_straddles_two_articles():
    """U3's whole point: a chunk must contain text from one source article only."""
    cfg = TrainConfig(system="docid", window=16, max_doc_ids=8)
    body = cfg.window - 2
    doc_ids = np.array([0] * 20 + [1] * 5 + [2] * 30, dtype=np.int32)
    ex = Example(np.arange(55, dtype=np.int32), np.zeros(4, dtype=np.int32), doc_ids)
    chunks = aligned_plan(cfg, ex)
    for c in chunks:
        spanned = set(doc_ids[c.start:c.end].tolist())
        assert len(spanned) == 1, f"chunk {c.index} spans articles {spanned}"
        assert c.doc_id == spanned.pop()
    # the fused output tiles contiguously and covers every article
    cursor = 0
    for c in chunks:
        assert c.out_start == cursor
        cursor = c.out_end
    assert {c.doc_id for c in chunks} == {0, 1, 2}
    assert all(c.n_body <= body for c in chunks)


def test_fixed_window_plan_does_straddle_articles():
    """Contrast for the test above: with fixed windows a chunk can mix two articles.

    This is the thing U3 changes, so if fixed windows never straddled, U3 would be testing nothing.
    """
    doc_ids = np.array([0] * 20 + [1] * 35, dtype=np.int32)
    chunks = plan_chunks(55, window=16)
    straddling = [c for c in chunks if len(set(doc_ids[c.start:c.end].tolist())) > 1]
    assert straddling, "fixed windows happened not to straddle; pick different lengths for this test"


def test_rouge_is_one_for_identical_text_and_zero_for_disjoint():
    s = rouge_per_example(["the cat sat on the mat"], ["the cat sat on the mat"])
    assert s["rouge1"][0] == pytest.approx(1.0) and s["rouge2"][0] == pytest.approx(1.0)
    s = rouge_per_example(["alpha beta gamma"], ["delta epsilon zeta"])
    assert s["rouge1"][0] == 0.0


def test_paired_bootstrap_detects_and_rejects():
    rng = np.random.default_rng(0)
    a = rng.random(400)
    r = paired_bootstrap(a, a - 0.1, 2000, 0)
    assert r["diff"] == pytest.approx(0.1, abs=1e-9) and r["lo"] > 0 and r["p"] < 0.01
    r0 = paired_bootstrap(a, a, 2000, 0)
    assert r0["diff"] == 0 and r0["p"] == 1.0
    with pytest.raises(ValueError):
        paired_bootstrap(np.zeros(3), np.zeros(4))


def test_bootstrap_ci_brackets_the_mean():
    rng = np.random.default_rng(0)
    x = rng.random(300)
    m, lo, hi = bootstrap_ci(x, 2000, 0)
    assert lo < m < hi


def test_every_system_declares_a_dataset():
    assert set(SYSTEM_DATASET) == set(SYSTEMS)


def test_configured_comparisons_stay_within_one_dataset():
    """Comparing a Multi-News system against a GovReport one would compare different test sets."""
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs/default.yaml"))
    for a, b in cfg["eval"]["comparisons"]:
        assert a in SYSTEMS and b in SYSTEMS, (a, b)
        assert SYSTEM_DATASET[a] == SYSTEM_DATASET[b], f"{a} vs {b} crosses datasets"
