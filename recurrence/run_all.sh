#!/usr/bin/env bash
# Runs every step in order on the pod, one log per step, so the pipeline
# keeps going if the controlling ssh session drops. Steps already marked done
# are skipped on a rerun.
set -uo pipefail
cd /workspace/recurrence
mkdir -p /workspace/results/logs
STEPS=(
  "mini1_layer_similarity.py"
  "raw_weight_baseline.py"
  "mini2_repeat_skip_swap.py"
  "mini3_tied_control.py"
  "mini4_one_step_jacobian.py"
  "make_report.py"
)
for step in "${STEPS[@]}"; do
  name=${step%.py}
  done_marker=/workspace/results/logs/$name.done
  [ -f "$done_marker" ] && { echo "skip $name (done)"; continue; }
  echo "$(date -u +%FT%TZ) start $name"
  if python -u "$step" > "/workspace/results/logs/$name.log" 2>&1; then
    touch "$done_marker"
    echo "$(date -u +%FT%TZ) done $name"
  else
    echo "$(date -u +%FT%TZ) FAILED $name (see logs/$name.log)"
  fi
done
echo "$(date -u +%FT%TZ) all steps finished"
touch /workspace/results/logs/ALL_FINISHED
