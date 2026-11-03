#!/usr/bin/env bash
# Parallel version of run_all.sh. A single mini keeps the 4090 only ~25% busy,
# so Minis 2 and 3 run alongside Mini 1. Mini 4 (the largest GPU footprint)
# starts once Minis 1 and 3 have freed their memory, and is retried alone if it
# runs out of memory next to Mini 2. The report runs last. Steps already
# marked done are skipped.
set -uo pipefail
cd /workspace/recurrence
L=/workspace/results/logs
mkdir -p $L
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

step() {
  local name=$1
  [ -f "$L/$name.done" ] && { echo "skip $name (done)"; return 0; }
  echo "$(date -u +%FT%TZ) start $name"
  if python -u "$name.py" > "$L/$name.log" 2>&1; then
    touch "$L/$name.done"
    echo "$(date -u +%FT%TZ) done $name"
  else
    echo "$(date -u +%FT%TZ) FAILED $name (see logs/$name.log)"
    return 1
  fi
}

# Mini 1 may already be running from run_all.sh; wait for it rather than restart it.
if pgrep -f "python -u mini1_layer_similarity.py" >/dev/null; then
  echo "$(date -u +%FT%TZ) mini1 already running"
  MINI1_EXTERNAL=1
else
  MINI1_EXTERNAL=0
fi

step mini2_repeat_skip_swap & P2=$!
step mini3_tied_control & P3=$!
if (( MINI1_EXTERNAL )); then
  while pgrep -f "python -u mini1_layer_similarity.py" >/dev/null; do sleep 20; done
  if [ -f /workspace/results/mini1/mini1_heatmap.png ]; then
    touch "$L/mini1_layer_similarity.done"
    echo "$(date -u +%FT%TZ) done mini1_layer_similarity"
  else
    echo "$(date -u +%FT%TZ) FAILED mini1_layer_similarity (see logs/mini1_layer_similarity.log)"
  fi
else
  step mini1_layer_similarity
fi
wait $P3
step mini4_one_step_jacobian || { wait $P2; step mini4_one_step_jacobian; }
wait $P2
step make_report
echo "$(date -u +%FT%TZ) all steps finished"
touch "$L/ALL_FINISHED"
