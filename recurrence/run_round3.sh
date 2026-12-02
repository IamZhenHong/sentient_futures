#!/usr/bin/env bash
# Round 3 (scale ladder): Minis 1, 2, 4 + the raw-weight baseline on one model.
#
#   run_round3.sh <hf-model> <n_mini1> <n_mini2> <n_mini4>
#   run_round3.sh <hf-model> raw        raw-weight baseline only (models run in round 2)
#
# Order: refilter -> replay check (block replay exact, update = out - in, norm
# gain) -> smoke (tiny counts, own results/cache dirs) -> the full steps in as
# many parallel lanes as copies of the model fit on the GPU. Outputs go to
# /workspace/results/round3/<slug>/, large arrays to /workspace/big/<slug>/.
# Each step leaves logs/<step>.log and a .done marker and is skipped when done,
# so the script can simply be rerun.
set -uo pipefail
cd /workspace/recurrence
export RECUR_MODEL=${1:?usage: $0 <hf-model> <n1> <n2> <n4> | raw}
shift
SLUG=$(echo "${RECUR_MODEL#*/}" | tr '[:upper:]' '[:lower:]')
R=/workspace/results/round3/$SLUG
L=$R/logs
mkdir -p "$L"
rm -f "$L"/*.failed "$L/ALL_FINISHED"
export RECUR_RESULTS=$R PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false

# CPU quota (cgroup v2 or v1) is far below nproc; split it across lanes.
if [ -f /sys/fs/cgroup/cpu.max ]; then
  CPUS=$(awk '{ if ($1 == "max") print 0; else print int($1 / $2) }' /sys/fs/cgroup/cpu.max)
elif [ -f /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
  CPUS=$(( $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us) / $(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us) ))
else CPUS=0; fi
(( CPUS > 0 )) || CPUS=$(nproc)

step() {  # step <name> <script> [args...]
  local name=$1; shift
  [ -f "$L/$name.done" ] && { echo "skip $name (done)"; return 0; }
  echo "$(date -u +%FT%TZ) start $SLUG $name"
  if python -u "$@" > "$L/$name.log" 2>&1; then
    touch "$L/$name.done"; echo "$(date -u +%FT%TZ) done $SLUG $name"
  else
    touch "$L/$name.failed"; echo "$(date -u +%FT%TZ) FAILED $SLUG $name (see $L/$name.log)"; tail -5 "$L/$name.log"; return 1
  fi
}
finish() { ls "$L"/*.failed 2>/dev/null && echo "$SLUG: some steps FAILED"; touch "$L/ALL_FINISHED"; exit 0; }

{ python -c "import torch, transformers, jlens; print('torch', torch.__version__, 'transformers', transformers.__version__)"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } > "$L/versions.txt" 2>&1

if [ "${1:-}" = raw ]; then
  export OMP_NUM_THREADS=$CPUS MKL_NUM_THREADS=$CPUS
  step raw raw_weight_baseline.py
  finish
fi
N1=${1:?n_mini1}; N2=${2:?n_mini2}; N4=${3:?n_mini4}

# Lanes: copies of the model that fit next to ~12 GB of working memory each.
GPU_GB=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) / 1024 ))
HUB=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
MDIR="$HUB/models--${RECUR_MODEL//\//--}"
W_B=$(find -L "$MDIR/snapshots" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print int(s)}')
W_GB=$(( (W_B + 999999999) / 1000000000 ))  # rounded up, so a sub-GB model counts as 1 GB
if (( W_B > 0 )); then LANES=$(( (GPU_GB - 12) / (W_GB + 8) )); else echo "cannot size the weights in $MDIR: 1 lane"; LANES=1; W_GB=999; fi
(( LANES > 3 )) && LANES=3
(( LANES < 1 )) && LANES=1
(( W_GB > 40 )) && export MINI4_DIM_BATCH=64  # Jacobian batch: leave room next to 55-65 GB of weights
THREADS=$(( CPUS / LANES )); (( THREADS >= 1 )) || THREADS=1
echo "$SLUG: weights ${W_GB} GB, GPU ${GPU_GB} GB -> $LANES lane(s), cpu quota $CPUS, $THREADS threads each; prompts $N1/$N2/$N4"

# Gate: refilter and the replay check run alone with the whole CPU quota.
export OMP_NUM_THREADS=$CPUS MKL_NUM_THREADS=$CPUS
step refilter build_prompts.py refilter || finish
step replay replay_check.py 4 || finish
SM=/workspace/smoke3/$SLUG
if [ ! -f "$L/smoke.done" ]; then
  rm -rf "$SM"; mkdir -p "$SM/results"
  python -c "import json; json.dump(json.load(open('$R/prompts.json'))[:24], open('$SM/results/prompts.json', 'w'))"
  ( export RECUR_RESULTS=$SM/results BIG_DIR=$SM/big
    step smoke_mini4 mini4_one_step_jacobian.py 2 && step smoke_mini1 mini1_layer_similarity.py 8 \
      && step smoke_mini2 mini2_repeat_skip_swap.py 2 ) && touch "$L/smoke.done" || finish
fi

export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
case $LANES in
  3) ( step mini4 mini4_one_step_jacobian.py "$N4"; step raw raw_weight_baseline.py ) &
     ( step mini1 mini1_layer_similarity.py "$N1" ) &
     ( step mini2 mini2_repeat_skip_swap.py "$N2" ) & ;;
  2) ( step mini4 mini4_one_step_jacobian.py "$N4"; step raw raw_weight_baseline.py ) &
     ( step mini1 mini1_layer_similarity.py "$N1"; step mini2 mini2_repeat_skip_swap.py "$N2" ) & ;;
  *) step mini1 mini1_layer_similarity.py "$N1"; step mini2 mini2_repeat_skip_swap.py "$N2"
     step mini4 mini4_one_step_jacobian.py "$N4"; step raw raw_weight_baseline.py ;;
esac
wait
echo "$(date -u +%FT%TZ) $SLUG all steps finished"
finish
