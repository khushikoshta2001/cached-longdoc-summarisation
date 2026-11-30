"""Single entry point for the CachED reproduction.

Smoke test (tiny model, CPU-friendly, a handful of examples, writes runs/smoke/):
    python run.py --stage all --n 4 --smoke
Correctness test only (the gradient-equality claim; CPU, seconds):
    python run.py --stage gradcheck
Memory and time vs input length, cached against naive:
    python run.py --stage memory
Train and evaluate one system, or all of them:
    python run.py --stage train --system cached
    python run.py --stage all
Report from whatever is already in results/:
    python run.py --stage report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cached.data import length_stats, load_split  # noqa: E402
from cached.evaluate import bootstrap_ci, measure_step, paired_bootstrap, rouge_per_example  # noqa: E402
from cached.train import SYSTEM_DATASET, SYSTEMS, TrainConfig, build_system, generate_summaries, train  # noqa: E402


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def device_of(cfg) -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() and cfg.device == "cuda" else "cpu")


def load_cfg(path: str, overrides: dict) -> dict:
    cfg = yaml.safe_load(open(path))
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


# ----------------------------------------------------------------------------- stages
def stage_gradcheck(out_dir: Path) -> None:
    """Run the gradient-equality test suite and record the verdict.

    The verdict line is written by us rather than scraped from pytest's output: pytest's own summary line
    is suppressed when -q is given twice (once here, once from pytest.ini), which silently left the record
    with no statement of whether anything passed.
    """
    import subprocess
    # `-o addopts=` clears pytest.ini's -q, which would otherwise cancel the -v and leave us counting
    # nothing while still reporting a pass.
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_gradient_equivalence.py",
                        "-o", "addopts=", "-p", "no:cacheprovider", "--tb=short", "-v"],
                       cwd=ROOT, capture_output=True, text=True)
    n_passed = r.stdout.count(" PASSED")
    n_failed = r.stdout.count(" FAILED") + r.stdout.count(" ERROR")
    if r.returncode == 0 and n_passed == 0:
        raise SystemExit("gradcheck recorded a pass but counted no tests; refusing to write that record")
    verdict = ("GRADIENT EQUIVALENCE: PASSED" if r.returncode == 0 else
               "GRADIENT EQUIVALENCE: FAILED")
    header = (f"{verdict}\n"
              f"{n_passed} tests passed, {n_failed} failed. Exit code {r.returncode}.\n"
              f"Recorded {time.strftime('%Y-%m-%d %H:%M:%S')} by scripts via run.py --stage gradcheck.\n"
              f"The claim under test: cached gradients equal a naive full forward/backward of the same\n"
              f"chunked-encoder model, in fp32, with dropout active, under overlapping chunks, the\n"
              f"cross-chunk fusion layer and document-id embeddings.\n"
              + "=" * 78 + "\n")
    (out_dir / "gradcheck.txt").write_text(header + r.stdout + "\n" + r.stderr)
    log(f"{verdict} ({n_passed} tests)")
    if r.returncode != 0:
        raise SystemExit("gradient equivalence tests FAILED; see results/gradcheck.txt")


def gpu_free_mib(device) -> float | None:
    """Memory actually available to us right now. On a shared GPU this bounds where the naive path OOMs,
    so it has to be recorded alongside the measurement or the OOM point cannot be interpreted."""
    if device.type != "cuda":
        return None
    free, _total = torch.cuda.mem_get_info(device)
    return round(free / 2 ** 20, 1)


def stage_memory(cfg: dict, out_dir: Path) -> None:
    """Peak memory and time per step vs input length, for the cached and the naive chunked model."""
    tc = TrainConfig(**cfg["train"])
    device = device_of(tc)
    lengths = cfg["memory"]["lengths"]
    rows = []
    free_at_start = gpu_free_mib(device)
    total_mib = (round(torch.cuda.get_device_properties(device).total_memory / 2 ** 20, 1)
                 if device.type == "cuda" else None)
    log(f"GPU free at measurement start: {free_at_start} MiB of {total_mib} MiB total")
    for system, use_cache in (("cached", True), ("naive", False)):
        model, _ = build_system(replace(tc, system="cached"))
        model.to(device)
        for L in lengths:
            ids = torch.randint(5, 1000, (1, L), device=device)
            labels = torch.randint(5, 1000, (1, cfg["memory"]["summary_tokens"]), device=device)
            m = measure_step(model, ids, labels, device, use_cache=use_cache,
                             repeats=cfg["memory"]["repeats"])
            rows.append({"system": system, "input_tokens": m.input_tokens, "n_chunks": m.n_chunks,
                         "peak_mib": m.peak_mib, "sec_per_step": m.sec_per_step, "ok": m.ok,
                         "gpu_free_mib_before": gpu_free_mib(device), "gpu_total_mib": total_mib,
                         "error": m.error})
            log(f"{system:7s} L={L:7d} chunks={m.n_chunks:4d} peak={m.peak_mib} MiB "
                f"{m.sec_per_step}s ok={m.ok}")
            if not m.ok:
                break  # longer inputs will also fail
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "memory_time.csv", index=False)
    _plot_memory(df, out_dir)


def _plot_memory(df: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, grey, ink = "#257de0", "#9c9c9c", "#191919"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.spines.top": False,
                         "axes.spines.right": False})
    ok = df[df.ok]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, col, label in ((axes[0], "peak_mib", "peak GPU memory (MiB)"),
                           (axes[1], "sec_per_step", "seconds per training step")):
        for system, colour in (("cached", blue), ("naive", grey)):
            d = ok[ok.system == system].sort_values("input_tokens")
            if d.empty:
                continue
            ax.plot(d.input_tokens, d[col], marker="o", markersize=5, lw=2, color=colour,
                    label="CachED (gradient caching)" if system == "cached" else "naive chunked encoder")
            failed = df[(df.system == system) & (~df.ok)]
            if not failed.empty and col == "peak_mib":
                ax.axvline(failed.input_tokens.min(), color=colour, ls=":", lw=1.5)
                ax.annotate("naive OOM", (failed.input_tokens.min(), ax.get_ylim()[1]),
                            rotation=90, va="top", ha="right", fontsize=8, color=grey)
        ax.set_xscale("log")
        ax.set_xlabel("input tokens")
        ax.set_ylabel(label)
        ax.grid(color="#eeeeee")
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Gradient caching vs a naive chunked encoder, BART-base", color=ink, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "memory_time.png", dpi=150)
    plt.close(fig)


def stage_train(cfg: dict, systems: list[str], out_dir: Path, run_dir: Path, smoke: bool) -> None:
    from transformers import AutoTokenizer
    tc = TrainConfig(**cfg["train"])
    tok = AutoTokenizer.from_pretrained(tc.model_name)
    device = device_of(tc)
    for system in systems:
        ds = cfg["data"][SYSTEM_DATASET[system]]
        stc = replace(tc, system=system, stride=cfg["train"]["stride"] if system == "overlap" else None)
        sdir = run_dir / system
        if (sdir / "train_metrics.json").exists():
            log(f"{system}: already trained, skipping (delete {sdir} to redo)")
        else:
            tr = load_split(ds["name"], "train", ds["n_train"], tok, cfg["cache_dir"],
                            max_input_tokens=stc.max_input_tokens,
                            article_aligned=(system == "docid"))
            log(f"{system}: {length_stats(tr)}")
            (sdir).mkdir(parents=True, exist_ok=True)
            (sdir / "data_stats.json").write_text(json.dumps(length_stats(tr), indent=2))
            m = train(stc, tr, sdir)
            log(f"{system}: loss {m['final_loss_last_50_steps']:.4f}, "
                f"{m['mean_sec_per_step']}s/step, peak {m['peak_gpu_mib']} MiB")
        _evaluate_system(cfg, stc, tok, device, sdir, ds, smoke)


def _evaluate_system(cfg, stc, tok, device, sdir: Path, ds: dict, smoke: bool) -> None:
    if (sdir / "predictions.json").exists():
        log(f"{stc.system}: predictions exist, skipping generation")
        return
    test = load_split(ds["name"], "test", ds["n_test"], tok, cfg["cache_dir"],
                      max_input_tokens=stc.max_input_tokens, article_aligned=(stc.system == "docid"))
    model, _ = build_system(stc)
    ckpt = torch.load(sdir / "model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    preds = generate_summaries(model, test, tok, device, stc,
                               num_beams=1 if smoke else cfg["eval"]["num_beams"],
                               max_new_tokens=cfg["eval"]["max_new_tokens"], desc=f"gen {stc.system}")
    refs = [tok.decode(e.labels, skip_special_tokens=True) for e in test]
    (sdir / "predictions.json").write_text(json.dumps({"predictions": preds, "references": refs}, indent=1))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def stage_report(cfg: dict, out_dir: Path, run_dir: Path) -> None:
    """Collect every finished system into the ROUGE table, the cost table and the ablation comparisons."""
    rows, per_example = [], {}
    for system in SYSTEMS:
        sdir = run_dir / system
        pred_path, met_path = sdir / "predictions.json", sdir / "train_metrics.json"
        if not pred_path.exists() or not met_path.exists():
            continue
        d = json.loads(pred_path.read_text())
        met = json.loads(met_path.read_text())
        scores = rouge_per_example(d["predictions"], d["references"])
        per_example[system] = scores
        row = {"system": system, "n_test": len(d["predictions"])}
        for k, name in (("rouge1", "ROUGE-1"), ("rouge2", "ROUGE-2"), ("rougeLsum", "ROUGE-Lsum")):
            m, lo, hi = bootstrap_ci(scores[k], cfg["eval"]["bootstrap"], cfg["seed"])
            row[name] = f"{100 * m:.2f} [{100 * lo:.2f}, {100 * hi:.2f}]"
            row[f"{name}_mean"] = round(100 * m, 2)
        row.update({"dataset": SYSTEM_DATASET[system],
                    "sec_per_step": met["mean_sec_per_step"], "peak_gpu_mib": met["peak_gpu_mib"],
                    "final_train_loss": round(met["final_loss_last_50_steps"], 4),
                    "steps": met["n_steps"]})
        rows.append(row)
    if not rows:
        log("no finished systems in runs/: nothing to report")
        return
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "rouge_table.csv", index=False)

    comps = []
    for a, b in cfg["eval"]["comparisons"]:
        if SYSTEM_DATASET[a] != SYSTEM_DATASET[b]:
            raise ValueError(f"refusing to compare {a} and {b}: different datasets "
                             f"({SYSTEM_DATASET[a]} vs {SYSTEM_DATASET[b]}), so the test sets differ")
        if a in per_example and b in per_example and len(per_example[a]["rouge1"]) == len(per_example[b]["rouge1"]):
            for k in ("rouge1", "rouge2", "rougeLsum"):
                r = paired_bootstrap(per_example[a][k], per_example[b][k], cfg["eval"]["bootstrap"], cfg["seed"])
                comps.append({"A": a, "B": b, "metric": k, **{kk: round(100 * vv, 3) if kk in ("diff", "lo", "hi")
                                                              else vv for kk, vv in r.items()}})
    if comps:
        # Holm-Bonferroni across every planned comparison. Four upgrades x three ROUGE variants is
        # twelve tests, so an uncorrected p near 0.05 is not evidence of anything.
        cdf = pd.DataFrame(comps)
        order = cdf.p.values.argsort()
        m = len(cdf)
        adj, running = [0.0] * m, 0.0
        for i, idx in enumerate(order):
            running = max(running, (m - i) * cdf.p.values[idx])
            adj[idx] = min(1.0, running)
        cdf["p_holm"] = [round(a, 4) for a in adj]
        cdf["significant_after_holm"] = cdf.p_holm < 0.05
        cdf.to_csv(out_dir / "comparisons.csv", index=False)
        comps = cdf.to_dict("records")

    show = [c for c in df.columns if not c.endswith("_mean")]
    md = ["# Results\n", "## ROUGE F1 (%), mean [95% bootstrap CI], and training cost\n",
          df[show].to_markdown(index=False)]
    if comps:
        md += ["\n## Paired comparisons (A - B, ROUGE points)\n",
               pd.DataFrame(comps).to_markdown(index=False)]
    mem = out_dir / "memory_time.csv"
    if mem.exists():
        md += ["\n## Memory and time vs input length\n", pd.read_csv(mem).to_markdown(index=False)]
    (out_dir / "results.md").write_text("\n".join(md) + "\n")
    log(f"wrote {out_dir/'results.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    ap.add_argument("--stage", choices=["all", "gradcheck", "memory", "train", "report"], default="all")
    ap.add_argument("--system", action="append", choices=SYSTEMS, help="restrict to these systems")
    ap.add_argument("--n", type=int, default=None, help="examples per split (smoke test)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny model, CPU-friendly, greedy decoding")
    ap.add_argument("--train-seed", type=int, default=None,
                    help="training seed (init, dropout, data order); the data subsets and bootstrap seed stay fixed")
    ap.add_argument("--tag", default=None,
                    help="write to runs/<tag>/ and results/<tag>/ instead of runs/full/ and results/ "
                         "(used for the extra training seeds)")
    ap.add_argument("--model", default=None,
                    help="backbone override, e.g. facebook/bart-large (everything else stays as configured)")
    args = ap.parse_args()

    cfg = load_cfg(args.config, {})
    cfg["cache_dir"] = str(ROOT / cfg["cache_dir"])
    smoke = args.smoke
    if args.train_seed is not None:
        cfg["train"]["seed"] = args.train_seed
    if args.model is not None:
        cfg["train"]["model_name"] = args.model
    out_dir = ROOT / ("runs/smoke/results" if smoke else f"results/{args.tag}" if args.tag else "results")
    run_dir = ROOT / ("runs/smoke" if smoke else f"runs/{args.tag}" if args.tag else "runs/full")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    if smoke:
        cfg["train"].update(cfg["smoke"]["train"])
        cfg["memory"] = cfg["smoke"]["memory"]
        cfg["eval"]["num_beams"] = 1
        cfg["eval"]["max_new_tokens"] = 32
        cfg["eval"]["bootstrap"] = 200
        for key in ("main", "multinews"):
            cfg["data"][key].update({"n_train": args.n or 4, "n_test": args.n or 4})
    if args.n is not None and not smoke:
        for key in ("main", "multinews"):
            cfg["data"][key].update({"n_train": args.n, "n_test": args.n})
    if args.max_steps is not None:
        cfg["train"]["max_steps"] = args.max_steps

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    systems = args.system or cfg["systems"]

    t0 = time.time()
    if args.stage in ("all", "gradcheck"):
        stage_gradcheck(out_dir)
    if args.stage in ("all", "memory"):
        stage_memory(cfg, out_dir)
    if args.stage in ("all", "train"):
        stage_train(cfg, systems, out_dir, run_dir, smoke)
    if args.stage in ("all", "train", "report"):
        stage_report(cfg, out_dir, run_dir)
    (out_dir / "run_info.json").write_text(json.dumps(
        {"systems": systems, "smoke": smoke, "stage": args.stage,
         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
         "wall_seconds": round(time.time() - t0, 1)}, indent=2))
    log(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
