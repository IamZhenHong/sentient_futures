#!/usr/bin/env bash
# Round 3: every model for one pod, in turn (run_round3.sh per model).
#   run_pod3.sh a     H100: Gemma-3 270M/1B/4B/12B-it, Qwen3-1.7B, Llama-3.1-8B-Instruct (1000/500/64 prompts)
#                     + raw-weight baseline on Qwen3-8B, Qwen3-14B, Llama-3.1-8B (round-2 models)
#   run_pod3.sh q32   H100: Qwen3-32B (600/250/32)
#   run_pod3.sh g27   H100: Gemma-3-27B-it (600/250/32)
#   run_pod3.sh l70   B200: Llama-3.3-70B-Instruct (400/250/32), then on the same pod the
#                     damping split (shrink_check.py, needs the cached Mini 4 Jacobians)
#                     and both MLP weight checks
# Models whose gated repo was refused at download time (/workspace/denied.txt) are skipped.
set -uo pipefail
cd /workspace/recurrence
case "${1:-}" in
  a) MODELS="google/gemma-3-270m-it google/gemma-3-1b-it Qwen/Qwen3-1.7B google/gemma-3-4b-it meta-llama/Llama-3.1-8B-Instruct google/gemma-3-12b-it"
     COUNTS="1000 500 64"; RAW="Qwen/Qwen3-8B Qwen/Qwen3-14B meta-llama/Llama-3.1-8B" ;;
  q32) MODELS="Qwen/Qwen3-32B"; COUNTS="600 250 32"; RAW="" ;;
  g27) MODELS="google/gemma-3-27b-it"; COUNTS="600 250 32"; RAW="" ;;
  l70) MODELS="meta-llama/Llama-3.3-70B-Instruct"; COUNTS="400 250 32"; RAW=""; POST="$MODELS" ;;
  mlp) MODELS=""; COUNTS=""; RAW=""; EXTRA="Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B Qwen/Qwen3-32B google/gemma-3-270m-it google/gemma-3-1b-it google/gemma-3-4b-it google/gemma-3-12b-it google/gemma-3-27b-it meta-llama/Llama-3.1-8B" ;;  # MLP weight-similarity check only
  *) echo "usage: $0 a|q32|g27|mlp|l70" >&2; exit 1 ;;
esac
denied() { [ -f /workspace/denied.txt ] && grep -qx "$1" /workspace/denied.txt; }
rm -f "/workspace/results/round3/POD_$1.DONE"  # a relaunch after a fix: the local chain waits for the new marker
for m in $MODELS; do
  denied "$m" && { echo "skip $m (no access)"; continue; }
  bash run_round3.sh "$m" $COUNTS
done
for m in $RAW; do
  denied "$m" && { echo "skip $m (no access)"; continue; }
  bash run_round3.sh "$m" raw
done
if [ -n "${EXTRA:-}" ]; then
  L=/workspace/results/round3/mlp_check/logs; mkdir -p $L; rm -f $L/*.failed
  ok=""; for m in $EXTRA; do denied "$m" || ok="$ok $m"; done
  python -u mlp_weight_check.py $ok > $L/mlp_weight_check.log 2>&1 || touch $L/mlp_weight_check.failed
fi
for m in ${POST:-}; do  # follow-ups that need this pod's Mini 4 cache or are cheap next to the model
  denied "$m" && continue
  L=/workspace/results/round3/$(echo "${m#*/}" | tr '[:upper:]' '[:lower:]')/logs
  [ -f "$L/mini4.done" ] && bash shrink_round3.sh "$m"
  for c in mlp_weight_check mlp_weight_check2; do
    echo "$(date -u +%FT%TZ) start $c $m"
    python -u $c.py "$m" > "$L/$c.log" 2>&1 || touch "$L/$c.failed"
  done
done
echo "$(date -u +%FT%TZ) pod $1 done"
touch "/workspace/results/round3/POD_$1.DONE"
