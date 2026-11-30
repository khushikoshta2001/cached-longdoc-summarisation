#!/usr/bin/env bash
# Deliverable checklist. Run from the project root: bash scripts/checklist.sh
cd "$(dirname "$0")/.."
PY="${PY:-python}"
pass() { printf '  [PASS] %s\n' "$1"; }
fail() { printf '  [FAIL] %s\n' "$1"; FAILED=1; }
check() { if eval "$2" >/dev/null 2>&1; then pass "$1"; else fail "$1"; fi; }

echo "== tests"
if $PY -m pytest tests -q >/tmp/cached_pytest.log 2>&1; then
  pass "pytest: $(grep -oE '[0-9]+ passed' /tmp/cached_pytest.log | tail -1)"
else
  fail "pytest (see /tmp/cached_pytest.log)"
fi
echo "== the mandatory correctness test"
check "results/gradcheck.txt exists and records a pass" "[ -s results/gradcheck.txt ] && grep -q 'passed' results/gradcheck.txt"
echo "== smoke test"
check "runs/smoke/results/results.md exists (run: make smoke)" "[ -s runs/smoke/results/results.md ]"
echo "== full run outputs"
for f in results/memory_time.csv results/memory_time.png results/rouge_table.csv results/results.md \
         results/comparisons.csv results/run_info.json; do
  check "$f" "[ -s $f ]"
done
echo "  systems with predictions: $(ls runs/full/*/predictions.json 2>/dev/null | wc -l)"
echo "  systems with train metrics: $(ls runs/full/*/train_metrics.json 2>/dev/null | wc -l)"
echo "== README claims backed by results/"
if $PY scripts/check_readme_claims.py >/tmp/cached_claims.log 2>&1; then pass "$(cat /tmp/cached_claims.log)"; else fail "$(cat /tmp/cached_claims.log)"; fi
check "README has no PLACEHOLDER left" "! grep -q 'PLACEHOLDER' README.md"
echo "== literature"
for f in literature/references.bib literature/literature_notes.md literature/gap_analysis.md \
         literature/verification_log.md literature/official_code_notes.md; do
  check "$f" "[ -s $f ]"
done
echo "  references.bib entries: $(grep -c '^@' literature/references.bib)"
echo "== repo hygiene"
check "no data committed" "! git ls-files --error-unmatch data >/dev/null 2>&1"
check "no checkpoints committed" "[ -z \"\$(git ls-files | grep -E '\\.(pt|bin|safetensors|ckpt)\$')\" ]"
check ".gitignore present" "[ -s .gitignore ]"
check "LICENSE present" "[ -s LICENSE ]"
UNPINNED=$(grep -vE '^\s*(#|$)' requirements.txt | grep -vcE '==[0-9]|@ https?://')
check "requirements.txt fully pinned ($UNPINNED unpinned)" "[ \"$UNPINNED\" -eq 0 ]"
check "RESUME_BULLETS.md present" "[ -s RESUME_BULLETS.md ]"
echo "  folder size excluding data/cache/runs/.git: $(du -sh --exclude=data --exclude=cache --exclude=runs --exclude=.git . | cut -f1)"
echo "== secrets"
if grep -rInE '(sk-[A-Za-z0-9]{20,}|api[_-]?key[" '"'"']*[:=][" '"'"']*[A-Za-z0-9]{16,})' \
     --exclude-dir={.git,data,cache,runs,.venv} . >/tmp/cached_secrets.log 2>&1; then
  fail "possible secret (see /tmp/cached_secrets.log)"
else
  pass "no API keys or tokens in tracked files"
fi
[ -n "$FAILED" ] && { echo; echo "SOME CHECKS FAILED"; exit 1; }
echo; echo "ALL CHECKS PASSED"
