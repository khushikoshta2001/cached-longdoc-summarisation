"""U3 diagnostic: does article-aligned chunking waste encoder capacity, and does that track its ROUGE change?

For every Multi-News test document, compare the chunk plan of `cached_mn` (fixed 1,022-token windows over the
concatenated articles) with that of `docid` (each article chunked on its own): number of encoder calls, mean
real tokens per chunk, and the share of chunks under half full. Then relate the extra chunks to the per-document
ROUGE difference docid - cached_mn, averaged over every training seed available.
Writes results/u3_diagnostic/{per_document.csv, summary.csv}.

    python scripts/u3_chunk_diagnostic.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cached.chunking import plan_chunks  # noqa: E402
from cached.data import load_split  # noqa: E402
from cached.evaluate import rouge_per_example  # noqa: E402
from cached.train import TrainConfig, aligned_plan  # noqa: E402


def main() -> None:
    from transformers import AutoTokenizer
    cfg = yaml.safe_load(open(ROOT / "configs/default.yaml"))
    tc = TrainConfig(**cfg["train"])
    tok = AutoTokenizer.from_pretrained(tc.model_name)
    ds = cfg["data"]["multinews"]
    cache = str(ROOT / cfg["cache_dir"])
    fixed = load_split(ds["name"], "test", ds["n_test"], tok, cache, max_input_tokens=tc.max_input_tokens)
    aligned = load_split(ds["name"], "test", ds["n_test"], tok, cache, max_input_tokens=tc.max_input_tokens,
                         article_aligned=True)
    dtc = replace(tc, system="docid")
    rows = []
    for i, (f, a) in enumerate(zip(fixed, aligned)):
        cf = plan_chunks(len(f.input_ids), tc.window, None, n_special=2)
        ca = aligned_plan(dtc, a)
        tokens_f = [c.n_keep for c in cf]
        tokens_a = [c.n_keep for c in ca]
        rows.append({"doc": i, "n_tokens": len(f.input_ids), "n_articles": int(len(set(a.doc_ids.tolist()))),
                     "chunks_fixed": len(cf), "chunks_aligned": len(ca), "extra_chunks": len(ca) - len(cf),
                     "tokens_per_chunk_fixed": float(np.mean(tokens_f)),
                     "tokens_per_chunk_aligned": float(np.mean(tokens_a)),
                     "half_empty_share_aligned": float(np.mean([t < tc.window // 2 for t in tokens_a]))})
    df = pd.DataFrame(rows)

    # per-document ROUGE difference, averaged over every seed that has both systems
    seed_dirs = [ROOT / "runs/full"] + sorted((ROOT / "runs").glob("seed[0-9]*"))
    deltas = []
    for d in seed_dirs:
        pa, pb = d / "docid/predictions.json", d / "cached_mn/predictions.json"
        if pa.exists() and pb.exists():
            A, B = json.loads(pa.read_text()), json.loads(pb.read_text())
            sa = rouge_per_example(A["predictions"], A["references"])
            sb = rouge_per_example(B["predictions"], B["references"])
            deltas.append({k: 100 * (sa[k] - sb[k]) for k in ("rouge1", "rouge2", "rougeLsum")})
    for k in ("rouge1", "rouge2", "rougeLsum"):
        df[f"delta_{k}"] = np.mean([d[k] for d in deltas], axis=0)
    out = ROOT / "results/u3_diagnostic"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_document.csv", index=False)

    rho, p = spearmanr(df.extra_chunks, df.delta_rouge1)
    more = df[df.extra_chunks > 0]
    same = df[df.extra_chunks <= 0]
    summary = {
        "n_documents": len(df), "n_seeds": len(deltas),
        "mean_chunks_fixed": round(df.chunks_fixed.mean(), 2), "mean_chunks_aligned": round(df.chunks_aligned.mean(), 2),
        "encoder_calls_ratio": round(df.chunks_aligned.sum() / df.chunks_fixed.sum(), 2),
        "mean_tokens_per_chunk_fixed": round(df.tokens_per_chunk_fixed.mean(), 1),
        "mean_tokens_per_chunk_aligned": round(df.tokens_per_chunk_aligned.mean(), 1),
        "mean_half_empty_share_aligned": round(df.half_empty_share_aligned.mean(), 3),
        "share_docs_with_extra_chunks": round((df.extra_chunks > 0).mean(), 3),
        "spearman_extra_chunks_vs_delta_rouge1": round(float(rho), 3), "spearman_p": round(float(p), 4),
        "delta_rouge1_docs_with_extra_chunks": round(more.delta_rouge1.mean(), 2) if len(more) else None,
        "delta_rouge1_docs_without_extra_chunks": round(same.delta_rouge1.mean(), 2) if len(same) else None,
        "n_docs_with_extra_chunks": len(more), "n_docs_without_extra_chunks": len(same),
    }
    pd.DataFrame([summary]).to_csv(out / "summary.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
