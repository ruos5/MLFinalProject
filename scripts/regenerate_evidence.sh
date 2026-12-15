#!/usr/bin/env bash
# Regenerate the committed run evidence from the current commit (offline; needs the model weights and data/raw/).
#
#   bash scripts/regenerate_evidence.sh          # run from the repo root with the venv active
#
# 1. Cold full baseline: deletes the met300 embedding cache so all 300 images are re-embedded, then
#    runs config/cpu.yaml end to end (calibration on val, evaluation on test). -> experiments/cpu_full_run_log.txt
# 2. The four reproduction-gate commands plus the two trace replays. -> experiments/run_log.txt
# Commit code changes first: the receipts record the commit and whether the tree was dirty.
set -u
cd "$(dirname "$0")/.."
filter() { grep -v -E 'Loading weights|^\s*$' ; }
stamp="$(date -u +%Y-%m-%dT%H:%M:%SZ)  commit $(git rev-parse --short HEAD)  $(python --version 2>&1)"

run() {  # run a command, echo it, append exit code and wall time
  echo "\$ $*"
  local t0 t1 code
  t0=$(date +%s%N)
  "$@" 2>&1 | filter
  code=${PIPESTATUS[0]}
  t1=$(date +%s%N)
  echo "[exit code: $code] [wall time incl. interpreter start-up: $(( (t1 - t0) / 1000000 )) ms]"
  echo
  return "$code"
}

status=0
{
  echo "# Full config/cpu.yaml baseline, COLD: embedding cache deleted first, so all 300 image embeddings are recomputed"
  echo "# $stamp"
  echo "\$ rm -rf artifacts/embeddings/clip-vit-b32/met300"
  rm -rf artifacts/embeddings/clip-vit-b32/met300
  run python -m src.evaluate --config config/cpu.yaml --device cpu --rerun || status=1
} > experiments/cpu_full_run_log.txt

{
  echo "# Reproduction gate: the four graded commands, run from the repo root"
  echo "# $stamp  venv: .venv (the environment requirements.lock was frozen from)"
  echo "# Output is verbatim except that Hugging Face 'Loading weights' progress-bar lines and blank lines are filtered out."
  echo
  run pytest -q || status=1
  run python -m src.run --config config/smoke.yaml --device cpu || status=1
  run python -m src.evaluate --config config/cpu.yaml --device cpu || status=1
  run python -m utilities.verification.validate --strict experiments/receipt.json || status=1
  echo "# Extra: trace replay (decisions recomputed from the traces without loading the model)"
  run python -m src.run --config config/smoke.yaml --device cpu --replay || status=1
  run python -m src.run --config config/cpu.yaml --device cpu --replay || status=1
  echo "# Extra: strict validation of the smoke receipt"
  run python -m utilities.verification.validate --strict experiments/smoke/receipt.json || status=1
} > experiments/run_log.txt

echo "evidence regenerated (status $status): experiments/cpu_full_run_log.txt, experiments/run_log.txt"
exit "$status"
