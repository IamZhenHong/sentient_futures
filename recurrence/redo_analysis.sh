#!/usr/bin/env bash
# Re-run analysis-only steps (cached arrays) after a code change: redo_analysis.sh <pod> <step>...
# steps: expA_mini1 expA_mini4 expA_mini1_input expA_mini4_input expA0
set -uo pipefail
cd /workspace/recurrence
case "$1" in 4b) export RECUR_MODEL=Qwen/Qwen3-4B ;; 8b) export RECUR_MODEL=Qwen/Qwen3-8B ;; 14b) export RECUR_MODEL=Qwen/Qwen3-14B ;; esac
shift
SLUG=$(echo "${RECUR_MODEL#*/}" | tr '[:upper:]' '[:lower:]')
L=/workspace/results/round2/$SLUG/logs
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
for s in "$@"; do
  case $s in
    expA_mini1) args="expA_housekeeping.py mini1" ;;
    expA_mini4) args="expA_housekeeping.py mini4" ;;
    expA_mini1_input) args="expA_housekeeping.py mini1 --lens input" ;;
    expA_mini4_input) args="expA_housekeeping.py mini4 --lens input" ;;
    expA0) args="expA0_selectivity.py" ;;
    lens_depth) args="lens_depth_check.py" ;;
    mini4_diag) args="mini4_one_step_jacobian.py --diag-check" ;;
    erase) args="erase_check.py" ;;
    diag_projection) args="diag_projection_check.py" ;;
    *) echo "unknown step $s"; continue ;;
  esac
  echo "$(date -u +%FT%TZ) start $s"
  if python -u $args > "$L/redo_$s.log" 2>&1; then echo "$(date -u +%FT%TZ) done $s"; else echo "$(date -u +%FT%TZ) FAILED $s"; fi
done
echo REDO_DONE
