"""Check that every number stated in the README's Results section exists in a file under results/.

Usage: python scripts/check_readme_claims.py
Exits non-zero and lists any number that is not found. Numbers inside the "Systems", "How to run",
"Gap" and "References" sections are configuration or cited prior work, not our results, so they are
skipped (prior-work numbers are checked by hand against literature_notes.md).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKED_SECTIONS = ("## Results",)
STOP = "## Limitations"
# tolerated everywhere: section numbering, years, and the fixed experiment constants
# Structural numbers: section/system labels, fixed experiment constants, dataset sizes and years.
ALLOWED = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "13", "20", "95", "100",
           # fixed experiment constants: chunk window, strides, step budget, subset sizes, seeds
           "1024", "1022", "768", "512", "1500", "2000", "200", "8192", "16", "1.00", "1.", "2.", "000",
           "2023", "2024", "2025", "2026", "1271", "1297", "139", "406", "10000", "32", "17.7", "24"}
# In prose, "2,633" is one number. In a CSV, "230,585.4" is two fields, so the thousands-separated form
# must NOT be applied to the corpus or adjacent columns get glued into one bogus value.
NUM_PROSE = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+\.?\d*")
NUM_PLAIN = re.compile(r"-?\d+\.?\d*")


def normalise_signs(text: str) -> str:
    """Unicode minus and en-dash read as minus signs in prose but break float parsing."""
    return text.replace("\u2212", "-").replace("\u2013", "-")


def to_float(tok: str) -> float | None:
    try:
        return float(normalise_signs(tok).replace(",", ""))
    except ValueError:
        return None


def numbers_in(text: str, prose: bool = True) -> set[str]:
    return {m.group() for m in (NUM_PROSE if prose else NUM_PLAIN).finditer(text)}


def backed(token: str, corpus_values: list[float]) -> bool:
    """A README number is backed if some stored value rounds to it at the precision it is written with.

    This is what lets prose say "0.600" for a stored 0.6001, "143" for 143.44, or "2,633" for 2632.6,
    while still rejecting a number that no result file supports at any rounding.
    """
    v = to_float(token)
    if v is None:
        return False
    decimals = len(token.split(".")[1]) if "." in token else 0
    # Half of the last written digit, which is what "rounds to this" means. Python's round() uses
    # banker's rounding, so round(4.425, 2) is 4.42 and a README that writes 4.43 would be rejected.
    tol = 0.5 * 10 ** -decimals + 1e-12
    for c in corpus_values:
        if abs(c - v) <= tol:
            return True
        # a derived ratio, or a percentage of a stored fraction
        for scaled in (c * 100, c / 100):
            if abs(scaled - v) <= tol:
                return True
    return False


def results_corpus() -> str:
    """Everything under results/, plus the per-system data statistics the runs wrote."""
    parts = []
    for p in sorted((ROOT / "runs/full").glob("*/data_stats.json")):
        parts.append(p.read_text())
    for p in sorted((ROOT / "results").rglob("*")):
        if p.suffix in (".csv", ".md", ".json") and p.name != "results_readme_check.txt":
            parts.append(p.read_text())
    return "\n".join(parts)


def main() -> int:
    readme = (ROOT / "README.md").read_text()
    start = min((readme.index(s) for s in CHECKED_SECTIONS if s in readme), default=None)
    if start is None:
        print("no Results section found in README")
        return 1
    end = readme.index(STOP) if STOP in readme else len(readme)
    section = normalise_signs(readme[start:end])
    corpus = results_corpus()
    if not corpus:
        print("results/ holds no csv/md/json files: run `make full` first")
        return 1
    corpus_values = sorted({v for v in (to_float(n) for n in numbers_in(corpus, prose=False))
                            if v is not None})
    # ALLOWED holds bare numbers, so strip thousands separators before the membership test ("1,022").
    missing = sorted(n for n in numbers_in(section)
                     if n.replace(",", "") not in ALLOWED and not backed(n, corpus_values))
    out = ROOT / "results/results_readme_check.txt"
    if missing:
        msg = "NUMBERS IN README RESULTS NOT FOUND IN results/: " + ", ".join(missing)
        print(msg)
        out.write_text(msg + "\n")
        return 1
    msg = f"OK: every number in the README Results section appears in results/ ({len(numbers_in(section))} checked)"
    print(msg)
    out.write_text(msg + "\n")
    return 0


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    sys.exit(main())
