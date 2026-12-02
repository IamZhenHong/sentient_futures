#!/usr/bin/env bash
# Round-2 follow-ups on Qwen3-4B and Qwen3-8B (the "qwen" pod): the shrinkage
# test needs the Mini 4 Jacobians again (lost with the first pods; 32 prompts
# suffice, split-half r = 1.00), a larger strict-diagonal sample (16 x 8), and
# the trajectory study (with the ALBERT reference on 4B). Mini 4 / strict
# diagonal / shrinkage outputs go to results/round2/<model>/followup/ so the
# round-2 numbers are not overwritten; the trajectory study writes
# results/round2/<model>/trajectory/.
set -uo pipefail
cd /workspace/recurrence
L=/workspace/results/round2/followup_logs
mkdir -p "$L"
rm -f "$L"/*.failed "$L/ALL_FINISHED"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
if [ -f /sys/fs/cgroup/cpu.max ]; then  # cgroup v2
  CPUS=$(awk '{ if ($1 == "max") print 0; else print int($1 / $2) }' /sys/fs/cgroup/cpu.max)
elif [ -f /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then  # cgroup v1 (quota -1 = unlimited)
  CPUS=$(( $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us) / $(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us) ))
else CPUS=0; fi
(( CPUS > 0 )) || CPUS=$(nproc)
THREADS=$(( CPUS / 3 )); (( THREADS >= 1 )) || THREADS=1
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
echo "cpu quota $CPUS, 3 lanes, $THREADS threads per process"
step() {  # step <name> <model> <results dir or -> <script> [args...]
  local name=$1 model=$2 res=$3; shift 3
  [ -f "$L/$name.done" ] && { echo "skip $name (done)"; return 0; }
  echo "$(date -u +%FT%TZ) start $name"
  if ( export RECUR_MODEL=$model; [ "$res" != - ] && export RECUR_RESULTS=$res; python -u "$@" ) > "$L/$name.log" 2>&1; then
    touch "$L/$name.done"; echo "$(date -u +%FT%TZ) done $name"
  else
    touch "$L/$name.failed"; echo "$(date -u +%FT%TZ) FAILED $name (see $L/$name.log)"; return 1
  fi
}
R=/workspace/results/round2
( step mini4_4b Qwen/Qwen3-4B $R/qwen3-4b/followup mini4_one_step_jacobian.py 32 \
    && step diag_4b Qwen/Qwen3-4B $R/qwen3-4b/followup diag_full.py 16 8 \
    && step shrink_4b Qwen/Qwen3-4B $R/qwen3-4b/followup shrink_check.py ) &
( step mini4_8b Qwen/Qwen3-8B $R/qwen3-8b/followup mini4_one_step_jacobian.py 32 \
    && step shrink_8b Qwen/Qwen3-8B $R/qwen3-8b/followup shrink_check.py ) &
( step trajectory_4b Qwen/Qwen3-4B - trajectory.py --albert \
    && step trajectory_8b Qwen/Qwen3-8B - trajectory.py ) &
wait
echo "$(date -u +%FT%TZ) all lanes finished"
ls "$L"/*.failed 2>/dev/null && echo "some steps FAILED"
touch "$L/ALL_FINISHED"
