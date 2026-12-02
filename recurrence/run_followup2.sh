#!/usr/bin/env bash
# Follow-up 2 (5 Nov, the "fu2" pod):
#   lane 1: readout-direction check (readout_check.py, 32 prompts) on Qwen3-4B,
#           Qwen3-8B, Llama-3.1-8B, Qwen3-14B in turn (each recomputes its
#           Mini 4 Jacobians: the earlier caches went with the old pods);
#   lane 2: trajectory study on the recurrent-depth decoder Huginn-0125.
# Outputs: results/round2/<model>/readout_check/, results/round2/huginn-0125/.
set -uo pipefail
cd /workspace/recurrence
L=/workspace/results/round2/followup2_logs
mkdir -p "$L"
rm -f "$L"/*.failed "$L/ALL_FINISHED"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
if [ -f /sys/fs/cgroup/cpu.max ]; then  # cgroup v2
  CPUS=$(awk '{ if ($1 == "max") print 0; else print int($1 / $2) }' /sys/fs/cgroup/cpu.max)
elif [ -f /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then  # cgroup v1 (quota -1 = unlimited)
  CPUS=$(( $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us) / $(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us) ))
else CPUS=0; fi
(( CPUS > 0 )) || CPUS=$(nproc)
THREADS=$(( CPUS / 2 )); (( THREADS >= 1 )) || THREADS=1
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
echo "cpu quota $CPUS, 2 lanes, $THREADS threads per process"
step() {  # step <name> <model> <script> [args...]
  local name=$1 model=$2; shift 2
  [ -f "$L/$name.done" ] && { echo "skip $name (done)"; return 0; }
  echo "$(date -u +%FT%TZ) start $name"
  if ( export RECUR_MODEL=$model; python -u "$@" ) > "$L/$name.log" 2>&1; then
    touch "$L/$name.done"; echo "$(date -u +%FT%TZ) done $name"
  else
    touch "$L/$name.failed"; echo "$(date -u +%FT%TZ) FAILED $name (see $L/$name.log)"; return 1
  fi
}
# Huginn's modeling code (trust_remote_code, written for transformers 4.4x) fails
# under the venv's transformers 5; give that step its own 4.x install.
if [ ! -d /workspace/hf4/transformers ]; then
  pip install -q --target /workspace/hf4 --no-deps transformers==4.56.2 huggingface_hub==0.35.3 tokenizers==0.22.1 \
    > "$L/hf4_install.log" 2>&1 || echo "hf4 install FAILED (see $L/hf4_install.log)"
fi
# Lane 1 keeps going after a failure so one model cannot block the others.
( step readout_4b Qwen/Qwen3-4B readout_check.py 32
  step readout_8b Qwen/Qwen3-8B readout_check.py 32
  step readout_llama meta-llama/Llama-3.1-8B readout_check.py 32
  step readout_14b Qwen/Qwen3-14B readout_check.py 32 ) &
( export PYTHONPATH=/workspace/hf4; step huginn Qwen/Qwen3-4B looped_trajectory.py 64 200 ) &
wait
echo "$(date -u +%FT%TZ) all lanes finished"
ls "$L"/*.failed 2>/dev/null && echo "some steps FAILED"
touch "$L/ALL_FINISHED"
