"""ROUGE scoring, bootstrap confidence intervals, and the memory/time measurement.

ROUGE is computed with the Python `rouge-score` package. The CachED paper used the Perl ROUGE-1.5.5
package; the two are close but not numerically identical, so our absolute numbers are not directly
comparable with the paper's and the README says so.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np
import torch


def rouge_scorer():
    from rouge_score import rouge_scorer as rs
    return rs.RougeScorer(["rouge1", "rouge2", "rougeLsum"], use_stemmer=True)


# rougeLsum treats each line as a sentence. We split with a regex rather than NLTK's punkt: punkt needs a
# downloaded model, and NLTK refuses to load one from a world-writable directory, which is exactly the
# situation on a shared machine. The splitter is deliberately simple and is applied identically to
# predictions and references, so it cannot favour any system.
_SENT_SPLIT = re.compile(r"(?<=[.!?])[\s\u00a0]+(?=[\"\'(\[]?[A-Z0-9])|\n+")


def _normalise_for_rougeLsum(text: str) -> str:
    """One sentence per line, as rougeLsum expects."""
    parts = [p.strip() for p in _SENT_SPLIT.split(text) if p and p.strip()]
    return "\n".join(parts) if parts else text.strip()


def rouge_per_example(predictions: list[str], references: list[str]) -> dict[str, np.ndarray]:
    """Per-example ROUGE F1, so the bootstrap can resample examples."""
    scorer = rouge_scorer()
    out: dict[str, list[float]] = {"rouge1": [], "rouge2": [], "rougeLsum": []}
    for pred, ref in zip(predictions, references):
        s = scorer.score(_normalise_for_rougeLsum(ref), _normalise_for_rougeLsum(pred))
        for k in out:
            out[k].append(s[k].fmeasure)
    return {k: np.asarray(v) for k, v in out.items()}


def bootstrap_ci(x: np.ndarray, n: int = 10000, seed: int = 13, alpha: float = 0.05) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 13,
                     alpha: float = 0.05) -> dict:
    """Paired bootstrap for mean(a) - mean(b) over the same examples."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError("paired bootstrap needs the same examples in both systems")
    d = a - b
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return {"diff": float(d.mean()), "lo": float(np.quantile(bs, alpha / 2)),
            "hi": float(np.quantile(bs, 1 - alpha / 2)), "p": float(min(1.0, p)), "n": int(len(d))}


@dataclass
class MemTime:
    input_tokens: int
    n_chunks: int
    peak_mib: float
    sec_per_step: float
    ok: bool
    error: str = ""


def measure_step(model, input_ids: torch.Tensor, labels: torch.Tensor, device, use_cache: bool,
                 repeats: int = 3, doc_ids: list[int] | None = None) -> MemTime:
    """Peak GPU memory and wall time for one training step at this input length.

    Returns ok=False with the message when the step runs out of memory, which is itself the result for the
    naive path at long inputs.
    """
    model.train()
    n_chunks = len(model.plan(input_ids.shape[1], doc_ids)) if hasattr(model, "plan") else 1
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        for _ in range(repeats):
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.time()
            if use_cache:
                model.cached_backward(input_ids, labels, doc_ids=doc_ids)
            else:
                model.forward(input_ids, labels, doc_ids=doc_ids).loss.backward()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append(time.time() - t0)
        peak = torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else float("nan")
        model.zero_grad(set_to_none=True)
        return MemTime(int(input_ids.shape[1]), n_chunks, round(peak, 1),
                       round(float(np.median(times)), 4), True)
    except torch.cuda.OutOfMemoryError as e:  # the expected failure for the naive path
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return MemTime(int(input_ids.shape[1]), n_chunks, float("nan"), float("nan"), False,
                       str(e).split("\n")[0][:200])
