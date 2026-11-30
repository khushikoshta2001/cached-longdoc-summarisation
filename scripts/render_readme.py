"""Insert the generated result tables into README.md verbatim, so no number is transcribed by hand.

Usage: python scripts/render_readme.py

Replaces everything between the README's
    <!-- BEGIN GENERATED TABLES --> ... <!-- END GENERATED TABLES -->
markers with the contents of results/results.md plus the memory/time table and a derived-values table.
Human-written prose lives outside the markers.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BEGIN = "<!-- BEGIN GENERATED TABLES -->"
END = "<!-- END GENERATED TABLES -->"


def _demote(text: str) -> str:
    """Push every Markdown heading one level deeper, so generated tables nest under "## Results"."""
    return re.sub(r"^(#{1,5}) ", r"#\1 ", text, flags=re.M)


def main() -> int:
    readme_path = ROOT / "README.md"
    readme = readme_path.read_text()
    if BEGIN not in readme or END not in readme:
        print(f"README is missing the {BEGIN} / {END} markers")
        return 1

    parts: list[str] = []
    res = ROOT / "results/results.md"
    if res.exists():
        body = res.read_text()
        parts.append(body.split("\n", 1)[1].lstrip("\n") if body.startswith("#") else body)

    seeds = ROOT / "results/seeds/seed_results.md"
    if seeds.exists():
        body = seeds.read_text()
        parts.append("\n" + body.replace("# Training-seed robustness", "## Training-seed robustness", 1))

    # The primary memory measurement is the one on an otherwise idle 80 GB A100
    # (results/memory_idle_gpu/); the first measurement, on a 24 GB card another user's job held 17.7 GB of,
    # stays in results/memory_time.csv as a record and is not used for the derived quantities.
    idle = ROOT / "results/memory_idle_gpu/memory_time.csv"
    mem = idle if idle.exists() else ROOT / "results/memory_time.csv"
    derived = {}
    if mem.exists():
        df = pd.read_csv(mem)
        if "## Memory and time vs input length" not in "".join(parts):
            parts.append("\n## Memory and time vs input length\n")
            parts.append(f"From `{mem.relative_to(ROOT).as_posix()}`"
                         + (", measured on an otherwise idle 80 GB A100." if mem == idle else
                            ". `gpu_free_mib_before` is recorded because this GPU was shared.") + "\n")
            cols = [c for c in df.columns if c != "error"]
            parts.append(df[cols].to_markdown(index=False))
        ok = df[df.ok]
        both = set(ok[ok.system == "cached"].input_tokens) & set(ok[ok.system == "naive"].input_tokens)

        def at(L: int) -> tuple[float, float, float, float]:
            row = lambda s, col: float(ok[(ok.system == s) & (ok.input_tokens == L)][col].iloc[0])  # noqa: E731
            return row("cached", "peak_mib"), row("naive", "peak_mib"), row("cached", "sec_per_step"), \
                row("naive", "sec_per_step")
        if both:
            L = max(both)
            c, n, ct, nt = at(L)
            derived.update({
                "longest_length_both_fit": L,
                "cached_peak_mib_at_that_length": round(c, 1),
                "naive_peak_mib_at_that_length": round(n, 1),
                "memory_reduction_factor": round(n / c, 2),
                "time_cost_factor": round(ct / nt, 2),
            })
            if 8192 in both and L != 8192:
                c, n, ct, nt = at(8192)
                derived.update({"memory_reduction_factor_at_8192": round(n / c, 2),
                                "time_cost_factor_at_8192": round(ct / nt, 2)})
        failed = df[(df.system == "naive") & (~df.ok)]
        if not failed.empty:
            derived["naive_oom_at_tokens"] = int(failed.input_tokens.min())
        cached_max = ok[ok.system == "cached"].input_tokens.max() if not ok.empty else None
        if cached_max is not None:
            derived["cached_longest_measured_tokens"] = int(cached_max)
            derived["cached_peak_mib_at_longest"] = round(
                float(ok[(ok.system == "cached") & (ok.input_tokens == cached_max)].peak_mib.iloc[0]), 1)

    if derived:
        pd.DataFrame([derived]).to_csv(ROOT / "results/derived_values.csv", index=False)
        parts.append("\n## Quantities the prose derives from the tables\n")
        parts.append("From `results/derived_values.csv`, computed from the files above.\n")
        parts.append(pd.DataFrame([derived]).to_markdown(index=False))

    if not parts:
        print("results/ holds nothing to render yet: run `make memory` and `make full` first")
        return 1

    # The generated tables sit inside the README's "## Results" section, so their own headings must be one
    # level deeper or the document outline reads as if they were top-level sections.
    body = _demote("\n".join(parts))

    new = (readme[:readme.index(BEGIN) + len(BEGIN)] + "\n\n" + body + "\n\n"
           + readme[readme.index(END):])
    readme_path.write_text(new)
    print(f"README updated: {len(''.join(parts))} characters of generated tables inserted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
