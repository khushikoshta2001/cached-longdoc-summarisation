"""Datasets: GovReport (single long document) and Multi-News (multi-document news, for upgrade U3).

Both are loaded from the HuggingFace Hub and tokenized once into token-id lists, cached on disk as .npz so
repeated runs and resumed runs do not re-tokenize. Nothing is truncated for the CachED path; the
truncated-1024 baseline applies its limit at training time, not here, so both see identical data.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Multi-News separates the articles of a cluster with this marker.
MULTINEWS_SEP = "|||||"


@dataclass
class Example:
    input_ids: np.ndarray       # document tokens, no BOS/EOS: the chunker adds those per chunk
    labels: np.ndarray          # summary tokens, with BOS/EOS as the tokenizer produces them
    doc_ids: np.ndarray | None  # per-input-token source-article index (Multi-News only)


DATASETS = {
    # name: (hub id, config, document column, summary column)
    "govreport": ("ccdv/govreport-summarization", "document", "report", "summary"),
}

# Multi-News is published with a legacy loading script, which `datasets` 4.x refuses to run, and the Hub's
# parquet conversion is unavailable for the same reason. We therefore read the author's own raw files from
# the official repository: one document cluster per line, articles separated by `|||||`, with literal
# "NEWLINE_CHAR" markers standing in for line breaks.
MULTINEWS_REPO = "alexfabbri/multi_news"
MULTINEWS_FILES = {"train": ("data/train.src.cleaned", "data/train.tgt"),
                   "validation": ("data/val.src.cleaned", "data/val.tgt"),
                   "test": ("data/test.src.cleaned", "data/test.tgt")}


def _clean_multinews(text: str) -> str:
    return " ".join(text.replace("NEWLINE_CHAR", "\n").split())


def _iter_multinews(split: str, n: int | None):
    """Yield (cluster_text, summary) pairs from the official raw files."""
    from huggingface_hub import hf_hub_download
    src_name, tgt_name = MULTINEWS_FILES[split]
    src = hf_hub_download(MULTINEWS_REPO, src_name, repo_type="dataset")
    tgt = hf_hub_download(MULTINEWS_REPO, tgt_name, repo_type="dataset")
    with open(src) as fs, open(tgt) as ft:
        for i, (a, b) in enumerate(zip(fs, ft)):
            if n is not None and i >= n:
                break
            yield a.rstrip("\n"), _clean_multinews(b)


def _split_name(split: str) -> str:
    return {"train": "train", "validation": "validation", "dev": "validation", "test": "test"}[split]


def load_split(name: str, split: str, n: int | None, tokenizer, cache_dir: str | Path,
               max_summary_tokens: int = 1024, max_input_tokens: int | None = None,
               article_aligned: bool = False) -> list[Example]:
    """Load and tokenize `n` examples (None = all) of a split.

    max_input_tokens: a cap applied to *every* system alike, to bound the cost of one training step on
        shared hardware. It is not the truncated baseline's 1024 limit; that is applied in the trainer.
        Recorded in the run config so the subset is reproducible.
    article_aligned: Multi-News only. Returns per-token article ids so chunk boundaries can be aligned to
        article boundaries (upgrade U3).
    """
    if name not in DATASETS and name != "multinews":
        raise ValueError(f"unknown dataset {name!r}; expected one of {sorted(DATASETS) + ['multinews']}")
    hub_id, config, doc_col, sum_col = DATASETS.get(name, (MULTINEWS_REPO, None, "document", "summary"))
    key = hashlib.sha1(
        f"{hub_id}|{config}|{split}|{n}|{tokenizer.name_or_path}|{max_summary_tokens}|"
        f"{max_input_tokens}|{article_aligned}".encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"{name}_{_split_name(split)}_{key}.npz"
    if path.exists():
        return _load_cache(path)

    if name == "multinews":
        rows = ({doc_col: d, sum_col: t} for d, t in _iter_multinews(_split_name(split), n))
    else:
        from datasets import load_dataset
        ds = load_dataset(hub_id, config) if config else load_dataset(hub_id)
        split_rows = ds[_split_name(split)]
        if n is not None:
            split_rows = split_rows.select(range(min(n, len(split_rows))))
        rows = split_rows

    examples: list[Example] = []
    for row in rows:
        doc, summary = row[doc_col], row[sum_col]
        if not doc.strip() or not summary.strip():
            continue
        if name == "multinews" and not article_aligned:
            doc = _clean_multinews(doc.replace(MULTINEWS_SEP, " "))
        if article_aligned and name == "multinews":
            ids, doc_ids = _tokenize_articles(doc, tokenizer)
        else:
            ids = np.asarray(tokenizer(doc, add_special_tokens=False)["input_ids"], dtype=np.int32)
            doc_ids = None
        if max_input_tokens is not None:
            ids = ids[:max_input_tokens]
            if doc_ids is not None:
                doc_ids = doc_ids[:max_input_tokens]
        labels = np.asarray(tokenizer(summary, truncation=True, max_length=max_summary_tokens)["input_ids"],
                            dtype=np.int32)
        if len(ids) == 0 or len(labels) == 0:
            continue
        examples.append(Example(ids, labels, doc_ids))

    path.parent.mkdir(parents=True, exist_ok=True)
    _save_cache(path, examples)
    return examples


def _ragged(arrays: list[np.ndarray], dtype) -> tuple[np.ndarray, np.ndarray]:
    """Flatten a list of 1-D arrays into one array plus offsets (avoids object arrays, which do not
    round-trip through .npz when every row happens to be the same length)."""
    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    for i, a in enumerate(arrays):
        offsets[i + 1] = offsets[i] + len(a)
    flat = np.concatenate(arrays).astype(dtype) if arrays else np.zeros(0, dtype=dtype)
    return flat, offsets


def _unragged(flat: np.ndarray, offsets: np.ndarray) -> list[np.ndarray]:
    return [flat[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)]


def _save_cache(path: Path, examples: list[Example]) -> None:
    inp, inp_off = _ragged([e.input_ids for e in examples], np.int32)
    lab, lab_off = _ragged([e.labels for e in examples], np.int32)
    has_doc = examples and examples[0].doc_ids is not None
    doc, doc_off = _ragged([e.doc_ids for e in examples], np.int32) if has_doc else (np.zeros(0, np.int32),
                                                                                    np.zeros(1, np.int64))
    np.savez(path, inputs=inp, input_offsets=inp_off, labels=lab, label_offsets=lab_off,
             doc_ids=doc, doc_offsets=doc_off, has_doc=np.array([bool(has_doc)]))


def _load_cache(path: Path) -> list[Example]:
    z = np.load(path)
    inputs = _unragged(z["inputs"], z["input_offsets"])
    labels = _unragged(z["labels"], z["label_offsets"])
    docs = _unragged(z["doc_ids"], z["doc_offsets"]) if bool(z["has_doc"][0]) else [None] * len(inputs)
    return [Example(i, l, d) for i, l, d in zip(inputs, labels, docs)]


def _tokenize_articles(doc: str, tokenizer) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize a Multi-News cluster article by article, recording which article each token came from."""
    parts = [_clean_multinews(p) for p in doc.split(MULTINEWS_SEP)]
    parts = [p for p in parts if p]
    ids, doc_ids = [], []
    for i, part in enumerate(parts):
        t = tokenizer(part, add_special_tokens=False)["input_ids"]
        ids.extend(t)
        doc_ids.extend([i] * len(t))
    return np.asarray(ids, dtype=np.int32), np.asarray(doc_ids, dtype=np.int32)


def article_boundaries(doc_ids: np.ndarray) -> list[int]:
    """Token offsets where a new source article starts (always begins with 0)."""
    if doc_ids is None or len(doc_ids) == 0:
        return [0]
    change = np.flatnonzero(np.diff(doc_ids)) + 1
    return [0] + change.tolist()


def length_stats(examples: list[Example]) -> dict:
    inp = np.array([len(e.input_ids) for e in examples])
    lab = np.array([len(e.labels) for e in examples])
    return {
        "n_examples": int(len(examples)),
        "input_tokens_mean": round(float(inp.mean()), 1),
        "input_tokens_median": int(np.median(inp)),
        "input_tokens_p95": int(np.percentile(inp, 95)),
        "input_tokens_max": int(inp.max()),
        "frac_longer_than_1024": round(float((inp > 1024).mean()), 4),
        "summary_tokens_mean": round(float(lab.mean()), 1),
    }
