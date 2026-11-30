#!/usr/bin/env bash
# Full reproduction: tests -> smoke test -> gradient check -> memory curve -> train/evaluate every system.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
$PY -m pytest tests -q
$PY run.py --stage all --smoke --n 4
mkdir -p runs
$PY run.py --stage all 2>&1 | tee runs/full.log
