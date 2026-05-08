#!/usr/bin/env bash
# Full re-run sweep — temperature-corrected (all roles at temp=0.6 / TEMPERATURE)
#
# Clears stale result.json files for all temperature-affected methods, then
# launches the canonical method variants in parallel with per-method log files.
#
# Run from project root on gho-vm-2:
#   bash scripts/raycluster/run_full_sweep.sh
#   bash scripts/raycluster/run_full_sweep.sh --clear-only   # delete stale only
#   bash scripts/raycluster/run_full_sweep.sh --launch-only  # skip clearing

set -euo pipefail

RUNS_DIR="runs/qwen3.5-27b"
LOGS_DIR="logs/sweep_$(date +%Y%m%d_%H%M%S)"

# All methods whose prior results were produced with wrong temperatures.
# stamp_v2/stamp_v2_par are superseded by stamp_v3; clear them all, launch v3.
STALE_METHODS="rdrpe rdrpe_par stamp_v2 stamp_v2_par stamp_v3 card_stamp scalpel"

BENCHMARKS=(hotpotqa hover pupa ifbench livebench)
SEEDS=(42 123 456 789 1024)

CLEAR_ONLY=0
LAUNCH_ONLY=0
for arg in "$@"; do
  case $arg in
    --clear-only) CLEAR_ONLY=1 ;;
    --launch-only) LAUNCH_ONLY=1 ;;
  esac
done

# ── 1. Clear stale results ───────────────────────────────────────────────────
if [[ $LAUNCH_ONLY -eq 0 ]]; then
  echo "=== Clearing stale results for temperature-affected methods ==="
  cleared=0
  for benchmark in "${BENCHMARKS[@]}"; do
    for method in $STALE_METHODS; do
      for seed in "${SEEDS[@]}"; do
        result="${RUNS_DIR}/${benchmark}/${method}/${seed}/result.json"
        if [[ -f "$result" ]]; then
          echo "  rm ${result}"
          rm "$result"
          cleared=$((cleared + 1))
        fi
      done
    done
  done
  echo "  Cleared ${cleared} stale result.json files."
  echo ""
fi

if [[ $CLEAR_ONLY -eq 1 ]]; then
  echo "Done (--clear-only)."
  exit 0
fi

# ── 2. Verify model is up ────────────────────────────────────────────────────
echo "=== Verifying served model ==="
uv run python -c "
import sys; sys.path.insert(0, 'scripts/raycluster')
from config import verify_served_model
info = verify_served_model(strict=False)
print(f'  Model: {info.get(\"id\")}  max_len={info.get(\"max_model_len\")}')
"
echo ""

# ── 3. Launch runners ────────────────────────────────────────────────────────
mkdir -p "$LOGS_DIR"
echo "=== Launching sweep (logs → ${LOGS_DIR}/) ==="

launch() {
  local name="$1"; shift
  local log="${LOGS_DIR}/${name}.log"
  echo "  [LAUNCH] ${name} → ${log}"
  nohup uv run python "$@" > "$log" 2>&1 &
  echo $! > "${LOGS_DIR}/${name}.pid"
}

# RDRPE — parallel variant, GEPA-matched token budget
launch rdrpe_par \
  scripts/raycluster/run_rdrpe_benchmark.py \
  --benchmark "${BENCHMARKS[@]}" \
  --seeds "${SEEDS[@]}" \
  --parallel 16

# CARD-STAMP — parallel batch evaluation
launch card_stamp \
  scripts/raycluster/run_card_stamp.py \
  --benchmark "${BENCHMARKS[@]}" \
  --seeds "${SEEDS[@]}" \
  --parallel 16

# STAMP-V3 — convergence-aware, supersedes V2 and V2-par
launch stamp_v3 \
  scripts/raycluster/run_stamp_v2_benchmark.py \
  --benchmark "${BENCHMARKS[@]}" \
  --seeds "${SEEDS[@]}" \
  --variant v3

# SCALPEL — internal parallelism via RayPool
launch scalpel \
  scripts/raycluster/run_scalpel.py \
  --benchmark "${BENCHMARKS[@]}" \
  --seeds "${SEEDS[@]}"

echo ""
echo "PIDs: $(cat "${LOGS_DIR}"/*.pid | tr '\n' ' ')"
echo ""
echo "Monitor:"
echo "  tail -f ${LOGS_DIR}/*.log"
echo "  ps aux | grep 'run_' | grep -v grep"
echo ""
echo "Results: ${RUNS_DIR}/"
