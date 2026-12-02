#!/usr/bin/env bash
# One-shot pod initialisation: environment, model/lens downloads for this pod's
# job, watchdog, then the smoke test. Usage: pod_init.sh 4b|8b|14b|llama|qwen|fu2|a|q32|g27|mlp|l70|r4|r4q32|r4l70
set -uo pipefail
cd /workspace
set -a; . /etc/rp_environment; set +a
pgrep -f watchdog.sh >/dev/null || setsid -f bash /workspace/watchdog.sh > /dev/null 2>&1 < /dev/null
echo "$(date -u +%FT%TZ) setup"
bash setup_pod.sh > setup.log 2>&1 || { echo "setup FAILED"; tail -20 setup.log; exit 1; }
case "$1" in
  4b) M=Qwen/Qwen3-4B; X="" ;;
  8b) M=Qwen/Qwen3-8B; X="" ;;
  14b) M=Qwen/Qwen3-14B; X="" ;;
  llama) M=meta-llama/Llama-3.1-8B; X="" ;;
  qwen) M=Qwen/Qwen3-4B; X="Qwen/Qwen3-8B" ;;
  fu2) M=Qwen/Qwen3-4B; X="Qwen/Qwen3-8B Qwen/Qwen3-14B meta-llama/Llama-3.1-8B"; PLAIN=tomg-group-umd/huginn-0125 ;;
  # round 3 (run_pod3.sh); raw-weight-only models need no lens (PLAIN)
  a) M=google/gemma-3-270m-it; X="google/gemma-3-1b-it Qwen/Qwen3-1.7B google/gemma-3-4b-it meta-llama/Llama-3.1-8B-Instruct google/gemma-3-12b-it"
     PLAIN="Qwen/Qwen3-8B Qwen/Qwen3-14B meta-llama/Llama-3.1-8B"; R3=1 ;;
  q32) M=Qwen/Qwen3-32B; X=""; R3=1 ;;
  g27) M=google/gemma-3-27b-it; X=""; R3=1 ;;
  l70) M=meta-llama/Llama-3.3-70B-Instruct; X=""; R3=1 ;;
  # round 4 (run_round4.sh): main test, two-step probe, side check; Huginn needs no lens
  r4) M=meta-llama/Llama-3.1-8B-Instruct; X="Qwen/Qwen3-8B"; PLAIN=tomg-group-umd/huginn-0125; R3=1 ;;
  r4q32) M=Qwen/Qwen3-32B; X=""; R3=1 ;;
  r4l70) M=meta-llama/Llama-3.3-70B-Instruct; X=""; R3=1 ;;
  mlp) M=Qwen/Qwen3-1.7B; X=""; PLAIN="Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B Qwen/Qwen3-32B google/gemma-3-270m-it google/gemma-3-1b-it google/gemma-3-4b-it google/gemma-3-12b-it google/gemma-3-27b-it meta-llama/Llama-3.1-8B"; R3=1 ;;  # mlp_weight_check.py, no lenses needed
esac
if [[ "$1" = llama || "$1" = fu2 || "$1" = a || "$1" = g27 || "$1" = mlp || "$1" = l70 || "$1" = r4 || "$1" = r4l70 ]] && [ -z "${HF_TOKEN:-}" ]; then echo "HF_TOKEN not set on this pod: cannot download gated models"; exit 1; fi
echo "$(date -u +%FT%TZ) download $M $X"
RECUR_MODEL=$M EXTRA_MODELS="$X" PLAIN_MODELS="${PLAIN:-}" /workspace/venv/bin/python download_assets.py > download.log 2>&1 || { echo "download FAILED"; tail -5 download.log; exit 1; }
grep -E "access ok|NO ACCESS" download.log
if [ -n "${R3:-}" ]; then echo "INIT_DONE"; exit 0; fi  # round 3: run_round3.sh smoke-tests each model itself
echo "$(date -u +%FT%TZ) smoke test"
export PATH=/workspace/venv/bin:$PATH
# one process at a time in the smoke test: use the whole cgroup CPU quota (v2 or v1)
if [ -f /sys/fs/cgroup/cpu.max ]; then Q=$(awk '{ if ($1 == "max") print 0; else print int($1 / $2) }' /sys/fs/cgroup/cpu.max)
elif [ -f /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then Q=$(( $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us) / $(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us) ))
else Q=0; fi
(( Q > 0 )) && export OMP_NUM_THREADS=$Q MKL_NUM_THREADS=$Q
cd /workspace/recurrence && bash smoke_test.sh "$1"
echo "INIT_DONE"
