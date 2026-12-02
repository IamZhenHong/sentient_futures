#!/usr/bin/env bash
# Round-2 pipeline for one pod: run_round2.sh 4b|8b|14b|llama
#
#   4b     regression (Minis 1 + 4), Experiments A0, A, B (incl. Step 4 workspace),
#          Mini 4 strict-diagonal check, ALBERT acceptance checks
#   8b     Experiment C on Qwen3-8B: refilter, Minis 1, 2, 4, Experiments A0, A, B
#   14b    the same on Qwen3-14B, plus the shrinkage test and trajectory study
#   llama  the same on Llama-3.1-8B (second model family; needs HF_TOKEN with
#          the Llama license accepted), plus shrinkage test and trajectory study
#
# Steps run in parallel lanes (one GPU, several processes). Each step writes
# logs/<step>.log and a .done marker and is skipped if already done, so the
# script can simply be rerun after a fix. Cross-lane dependencies wait on
# markers. Large arrays go to /workspace/big (network volume).
set -uo pipefail
cd /workspace/recurrence
case "${1:-}" in
  4b) export RECUR_MODEL=Qwen/Qwen3-4B ;;
  8b) export RECUR_MODEL=Qwen/Qwen3-8B ;;
  14b) export RECUR_MODEL=Qwen/Qwen3-14B ;;
  llama) export RECUR_MODEL=meta-llama/Llama-3.1-8B ;;
  *) echo "usage: $0 4b|8b|14b|llama" >&2; exit 1 ;;
esac
POD=$1
SLUG=$(echo "${RECUR_MODEL#*/}" | tr '[:upper:]' '[:lower:]')
L=/workspace/results/round2/$SLUG/logs
mkdir -p "$L"
rm -f "$L"/*.failed "$L/ALL_FINISHED"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
# The container's CPU quota (cgroup cpu.max, or cfs_quota_us on cgroup v1) is far below nproc (the host's
# cores), and every process would otherwise start ~nproc threads and get
# throttled. Split the quota across the parallel lanes.
if [ -f /sys/fs/cgroup/cpu.max ]; then  # cgroup v2
  CPUS=$(awk '{ if ($1 == "max") print 0; else print int($1 / $2) }' /sys/fs/cgroup/cpu.max)
elif [ -f /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then  # cgroup v1 (quota -1 = unlimited)
  CPUS=$(( $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us) / $(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us) ))
else CPUS=0; fi
(( CPUS > 0 )) || CPUS=$(nproc)
case "$1" in 4b) LANES=5 ;; *) LANES=3 ;; esac
THREADS=$(( CPUS / LANES )); (( THREADS >= 1 )) || THREADS=1
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
echo "cpu quota $CPUS, $LANES lanes, $THREADS threads per process"
python -c "import torch, transformers, jlens; print('torch', torch.__version__, 'transformers', transformers.__version__)" > "$L/versions.txt" 2>&1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> "$L/versions.txt"
GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)

step() {  # step <name> <script> [args...]
  local name=$1; shift
  [ -f "$L/$name.done" ] && { echo "skip $name (done)"; return 0; }
  echo "$(date -u +%FT%TZ) start $name"
  if python -u "$@" > "$L/$name.log" 2>&1; then
    touch "$L/$name.done"; echo "$(date -u +%FT%TZ) done $name"
  else
    touch "$L/$name.failed"; echo "$(date -u +%FT%TZ) FAILED $name (see $L/$name.log)"; return 1
  fi
}
wait_for() {  # wait for another lane's step; fail if it failed
  while [ ! -f "$L/$1.done" ]; do
    [ -f "$L/$1.failed" ] && { echo "$(date -u +%FT%TZ) $1 failed; skipping dependents"; return 1; }
    sleep 30
  done
}

if [ "$POD" = 4b ]; then
  ( step mini4 mini4_one_step_jacobian.py --diag-check && wait_for expA_stats && step expA_mini4 expA_housekeeping.py mini4 ) &
  ( step refilter build_prompts.py refilter && step expA_stats expA_housekeeping.py stats \
      && step mini1 mini1_layer_similarity.py && step expA0 expA0_selectivity.py && step expA_mini1 expA_housekeeping.py mini1 ) &
  ( step expB_causal expB_answer_direction.py causal && step expB_restricted expB_answer_direction.py restricted ) &
  ( step expB_workspace expB_answer_direction.py workspace ) &
  ( step albert_checks albert_checks.py ) &
elif [ "$POD" = 14b ] && (( GPU_MIB < 120000 )); then
  # 14B on an 80 GB card: two model copies at a time, and Experiment B in
  # smaller row chunks so two overlapping 14B jobs fit (speed only, same results).
  export EXPB_MAX_ROWS=128
  ( step mini4 mini4_one_step_jacobian.py && wait_for expA_stats && step expA_mini4 expA_housekeeping.py mini4 \
      && step shrink shrink_check.py \
      && wait_for refilter && step mini2 mini2_repeat_skip_swap.py && step expB_workspace expB_answer_direction.py workspace ) &
  ( step refilter build_prompts.py refilter && step expA_stats expA_housekeeping.py stats \
      && step mini1 mini1_layer_similarity.py && step expA0 expA0_selectivity.py && step expA_mini1 expA_housekeeping.py mini1 \
      && step trajectory trajectory.py \
      && step expB_causal expB_answer_direction.py causal && step expB_restricted expB_answer_direction.py restricted ) &
else
  ( step mini4 mini4_one_step_jacobian.py && wait_for expA_stats && step expA_mini4 expA_housekeeping.py mini4 \
      && step shrink shrink_check.py && step expB_workspace expB_answer_direction.py workspace ) &
  ( step refilter build_prompts.py refilter && step expA_stats expA_housekeeping.py stats \
      && step mini1 mini1_layer_similarity.py && step expA0 expA0_selectivity.py && step expA_mini1 expA_housekeeping.py mini1 \
      && step trajectory trajectory.py ) &
  ( wait_for refilter && step mini2 mini2_repeat_skip_swap.py \
      && step expB_causal expB_answer_direction.py causal && step expB_restricted expB_answer_direction.py restricted ) &
fi
wait
echo "$(date -u +%FT%TZ) all lanes finished"
ls "$L"/*.failed 2>/dev/null && echo "some steps FAILED"
touch "$L/ALL_FINISHED"
