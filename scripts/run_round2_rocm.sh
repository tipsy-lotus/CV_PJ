#!/usr/bin/env bash
# One explicitly selected round-2 experiment; uses the existing trainer.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode="${1:-start}"
record="logs/round2_active_run.txt"
config="configs/class_scale/C1b_mild_weighted_ce_formal.yaml"

case "$mode" in
  status|pause|resume)
    [[ -f "$record" ]] || { echo "No round-2 run registered yet."; exit 1; }
    run="$(cat "$record")"
    [[ "$run" == outputs/C1b_mild_ce_rocm_seed42_* ]] || { echo "Unexpected run path."; exit 1; }
    ;;
  start) ;;
  *) echo "Usage: bash scripts/run_round2_rocm.sh start|status|pause|resume"; exit 1 ;;
esac

if [[ "$mode" == status ]]; then
  echo "Run: $run"
  if [[ -f "$run/final_results.json" ]]; then echo "Completed"; fi
  if [[ -f "$run/metrics.csv" ]]; then tail -n 2 "$run/metrics.csv"; fi
  exit 0
fi
if [[ "$mode" == pause ]]; then
  [[ -d "$run" && ! -f "$run/final_results.json" ]] || { echo "Run is absent or already completed."; exit 1; }
  touch "$run/STOP_AFTER_EPOCH"
  echo "Pause requested; wait for the current epoch checkpoint and process exit before shutdown."
  exit 0
fi

if pgrep -u "$(id -u)" -f '[p]ython.*-m experiments\.train' >/dev/null; then
  echo "A training process is already running; no second process was started."
  exit 1
fi
[[ -z "$(git status --porcelain)" ]] || { echo "Commit or preserve worktree changes before formal training."; exit 1; }
extra=()
if [[ "$mode" == start ]]; then
  [[ ! -e "$record" ]] || { echo "A round-2 run is already registered. Use status or resume."; exit 1; }
  run="outputs/C1b_mild_ce_rocm_seed42_$(date +%Y%m%d_%H%M%S)"
  mkdir -p logs
  printf '%s\n' "$run" > "$record"
else
  [[ -f "$run/last_checkpoint.pth" && ! -f "$run/final_results.json" ]] || { echo "No resumable unfinished checkpoint."; exit 1; }
  rm -f -- "$run/STOP_AFTER_EPOCH"
  extra=(--resume)
fi
echo "Run: $run"
echo "Git: $(git rev-parse HEAD)"
exec env OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}" \
  python -u -m experiments.train --config "$config" --data-root ../data/syntheworld \
  --device cuda --output "$run" "${extra[@]}"
