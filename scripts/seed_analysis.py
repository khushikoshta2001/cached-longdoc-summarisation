"""Training-seed robustness of every result: seed 13 (runs/full) plus the extra seeds (runs/seed<N>).

For each system: ROUGE per seed, mean and sample standard deviation across seeds.
For each planned comparison (configs/default.yaml eval.comparisons):
  - the A - B difference within each seed (same test documents, same seed for A and B),
  - whether every seed agrees on the sign,
  - a paired bootstrap over test documents of the *seed-averaged* per-document scores, which removes
    most of the initialisation noise from each system before comparing them, Holm-corrected across all
    tests exactly as in run.py.
Writes results/seeds/{seed_summary.csv, seed_comparisons.csv, seed_results.md}.

    python scripts/seed_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cached.evaluate import paired_bootstrap, rouge_per_example  # noqa: E402
from cached.train import SYSTEM_DATASET, SYSTEMS  # noqa: E402

METRICS = (("rouge1", "ROUGE-1"), ("rouge2", "ROUGE-2"), ("rougeLsum", "ROUGE-Lsum"))


def seed_dirs(prefix: str) -> dict[int, Path]:
    """prefix "" = the BART-base runs (runs/full is the config seed, runs/seed<N> the extra seeds);
    prefix "large_" = the BART-large runs in runs/large_seed<N>."""
    dirs = {}
    if prefix == "":
        dirs[yaml.safe_load(open(ROOT / "configs/default.yaml"))["train"]["seed"]] = ROOT / "runs/full"
    for d in sorted((ROOT / "runs").glob(f"{prefix}seed*")):
        tail = d.name[len(prefix) + 4:]
        if tail.isdigit():
            dirs[int(tail)] = d
    return dirs


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="", help='"" for BART-base, "large_" for the BART-large runs')
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/default.yaml"))
    out = ROOT / ("results/seeds" if not args.prefix else f"results/seeds_{args.prefix.rstrip('_')}")
    out.mkdir(parents=True, exist_ok=True)
    dirs = seed_dirs(args.prefix)
    scores: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    refs_check: dict[str, list[str]] = {}
    for system in SYSTEMS:
        for seed, d in dirs.items():
            p = d / system / "predictions.json"
            if not p.exists():
                continue
            pr = json.loads(p.read_text())
            # every seed must be scored on the identical test documents, in the same order
            if system in refs_check and refs_check[system] != pr["references"]:
                raise ValueError(f"{system} seed {seed}: test references differ from another seed")
            refs_check[system] = pr["references"]
            scores.setdefault(system, {})[seed] = rouge_per_example(pr["predictions"], pr["references"])

    rows = []
    for system, by_seed in scores.items():
        row = {"system": system, "dataset": SYSTEM_DATASET[system], "seeds": ",".join(map(str, sorted(by_seed)))}
        for k, name in METRICS:
            vals = np.array([100 * by_seed[s][k].mean() for s in sorted(by_seed)])
            for s, v in zip(sorted(by_seed), vals):
                row[f"{name} s{s}"] = round(float(v), 2)
            row[f"{name} mean"] = round(float(vals.mean()), 2)
            row[f"{name} sd"] = round(float(vals.std(ddof=1)), 2) if len(vals) > 1 else float("nan")
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "seed_summary.csv", index=False)

    comps = []
    for a, b in cfg["eval"]["comparisons"]:
        if a not in scores or b not in scores:
            continue
        common = sorted(set(scores[a]) & set(scores[b]))
        for k, name in METRICS:
            per_seed = [100 * float((scores[a][s][k] - scores[b][s][k]).mean()) for s in common]
            avg_a = np.mean([scores[a][s][k] for s in common], axis=0)
            avg_b = np.mean([scores[b][s][k] for s in common], axis=0)
            r = paired_bootstrap(avg_a, avg_b, cfg["eval"]["bootstrap"], cfg["seed"])
            comps.append({"A": a, "B": b, "metric": name, "n_seeds": len(common),
                          "diff_per_seed": " / ".join(f"{d:+.2f}" for d in per_seed),
                          "min_seed_diff": round(min(per_seed), 2), "max_seed_diff": round(max(per_seed), 2),
                          "same_sign_all_seeds": bool(all(d > 0 for d in per_seed) or all(d < 0 for d in per_seed)),
                          "diff_seed_avg": round(100 * r["diff"], 2), "lo": round(100 * r["lo"], 2),
                          "hi": round(100 * r["hi"], 2), "p": r["p"]})
    cdf = pd.DataFrame(comps)
    if not cdf.empty:
        order, m, running = cdf.p.values.argsort(), len(cdf), 0.0
        adj = [0.0] * m
        for i, idx in enumerate(order):
            running = max(running, (m - i) * cdf.p.values[idx])
            adj[idx] = min(1.0, running)
        cdf["p_holm"] = [round(x, 4) for x in adj]
        cdf["significant_after_holm"] = cdf.p_holm < 0.05
    cdf.to_csv(out / "seed_comparisons.csv", index=False)

    md = [f"# Training-seed robustness ({'BART-large' if args.prefix else 'BART-base'})\n",
          f"Seeds: {', '.join(str(s) for s in sorted(dirs))}. Same data subsets and test documents for every "
          "seed; only initialisation, dropout and data order change.\n",
          "## ROUGE F1 (%) per seed, mean and sd across seeds\n", summary.to_markdown(index=False)]
    if not cdf.empty:
        md += ["\n## Comparisons: per-seed differences and seed-averaged paired bootstrap (Holm-corrected)\n",
               cdf.to_markdown(index=False)]
    (out / "seed_results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
