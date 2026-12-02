#!/usr/bin/env bash
# Round 3 follow-up: uniform-damping split of Mini 4 (shrink_check.py) on the
# round-3 models whose Jacobian sums are cached on this pod.
cd /workspace/recurrence
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for M in "$@"; do
  SLUG=$(echo "${M#*/}" | tr '[:upper:]' '[:lower:]')
  export RECUR_MODEL=$M RECUR_RESULTS=/workspace/results/round3/$SLUG
  if python -u shrink_check.py > "$RECUR_RESULTS/logs/shrink.log" 2>&1; then echo "$(date -u +%FT%TZ) done $SLUG shrink"
  else echo "$(date -u +%FT%TZ) shrink FAILED $SLUG"; tail -3 "$RECUR_RESULTS/logs/shrink.log"; touch "$RECUR_RESULTS/logs/shrink.failed"; fi
done
