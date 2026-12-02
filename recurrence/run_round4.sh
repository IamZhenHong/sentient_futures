#!/usr/bin/env bash
# Round 4: main test (same step in different directions), two-step probe
# (same step at two depths) and the optional side check (forcing a loop).
#
#   run_round4.sh r4 [stage]     A100: Llama-3.1-8B-Instruct and Qwen3-8B, then Huginn-0125's
#                                references, the cross-model comparison and the verdict
#   run_round4.sh r4q32 [stage]  scale check: Qwen3-32B (main test with 32 Jacobian prompts, probe)
#   run_round4.sh r4l70 [stage]  scale check: Llama-3.3-70B-Instruct (16 Jacobian prompts, probe)
# stage: main (main test, Huginn's main reference, cross-model), probe (two-step
# probe, side check, Huginn's probe reference), or all (default). The verdict
# runs at the end of every stage with whatever results exist.
#
# Every script first runs at tiny sizes in /workspace/smoke4 (own results and
# cache dirs); the full run starts only if all smoke steps pass. Outputs go to
# /workspace/results/round4/<slug>/, large arrays to /workspace/big/<slug>/.
# Each step leaves logs/<step>.log and a .done marker and is skipped when done,
# so the script can simply be rerun.
set -uo pipefail
cd /workspace/recurrence
KEY=${1:?usage: $0 r4|r4q32|r4l70 [main|probe|all]}
STAGE=${2:-all}
want() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }
R=/workspace/results/round4
L=$R/logs
mkdir -p "$L"
rm -f "$L"/*.failed "$R/POD_$KEY.DONE" "$R/POD_${KEY}_$STAGE.DONE"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
if [ -f /sys/fs/cgroup/cpu.max ]; then  # cgroup v2
  CPUS=$(awk '{ if ($1 == "max") print 0; else print int($1 / $2) }' /sys/fs/cgroup/cpu.max)
elif [ -f /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then  # cgroup v1
  CPUS=$(( $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us) / $(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us) ))
else CPUS=0; fi
(( CPUS > 0 )) || CPUS=$(nproc)
export OMP_NUM_THREADS=$CPUS MKL_NUM_THREADS=$CPUS

slug() { echo "${1#*/}" | tr '[:upper:]' '[:lower:]'; }
step() {  # step <logdir> <name> <model> <results-dir> <script> [args...]
  local ld=$1 name=$2 model=$3 res=$4; shift 4
  mkdir -p "$ld"
  [ -f "$ld/$name.done" ] && { echo "skip $name (done)"; return 0; }
  echo "$(date -u +%FT%TZ) start $name"
  if ( export RECUR_MODEL=$model RECUR_RESULTS=$res; python -u "$@" ) > "$ld/$name.log" 2>&1; then
    touch "$ld/$name.done"; echo "$(date -u +%FT%TZ) done $name"
  else
    touch "$ld/$name.failed"; echo "$(date -u +%FT%TZ) FAILED $name (see $ld/$name.log)"; tail -5 "$ld/$name.log"; return 1
  fi
}

# Huginn's modeling code (trust_remote_code, written for transformers 4.4x) needs its own 4.x install.
hf4() {
  if [ ! -d /workspace/hf4/transformers ]; then
    pip install -q --target /workspace/hf4 --no-deps transformers==4.56.2 huggingface_hub==0.35.3 tokenizers==0.22.1 \
      > "$L/hf4_install.log" 2>&1 || { echo "hf4 install FAILED (see $L/hf4_install.log)"; return 1; }
  fi
}

case "$KEY" in
  r4) MODELS="meta-llama/Llama-3.1-8B-Instruct Qwen/Qwen3-8B"; NJAC=64; HUGINN=1 ;;
  r4q32) MODELS="Qwen/Qwen3-32B"; NJAC=32; HUGINN="" ;;
  r4l70) MODELS="meta-llama/Llama-3.3-70B-Instruct"; NJAC=16; HUGINN=""; export MINI4_DIM_BATCH=64 ;;
  *) echo "usage: $0 r4|r4q32|r4l70" >&2; exit 1 ;;
esac
{ python -c "import torch, transformers, jlens; print('torch', torch.__version__, 'transformers', transformers.__version__)"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } > "$L/versions.txt" 2>&1

# ---- smoke: every step of this stage at tiny sizes, own dirs
SM=/workspace/smoke4_$STAGE
rm -rf "$SM"
mkdir -p "$SM/big"
export BIG_DIR=$SM/big
ok=1
for m in $MODELS; do
  s=$(slug "$m")
  if want main; then step "$SM/logs" "${s}_main" "$m" "$SM/$s" r4_main_test.py 24 1 || ok=""; fi
  if want probe; then
    step "$SM/logs" "${s}_probe" "$m" "$SM/$s" r4_two_step.py run 150 || ok=""
    step "$SM/logs" "${s}_side" "$m" "$SM/$s" r4_side_loop.py 3 6 || ok=""
  fi
done
if [ -n "$HUGINN" ]; then
  hf4 || ok=""
  # Huginn's transformers 4.x install cannot import `datasets`: save the WikiText prompts first
  python -c "import json; from jlens.examples import load_wikitext_prompts; json.dump(load_wikitext_prompts(16), open('/workspace/wikitext16.json', 'w'))" \
    > "$L/wikitext.log" 2>&1 || { echo "wikitext prompts FAILED"; ok=""; }
  export R4_WIKITEXT=/workspace/wikitext16.json
  ( export PYTHONPATH=/workspace/hf4 R4_DIR=$SM
    if want main; then step "$SM/logs" huginn_main - "$SM/huginn" r4_huginn.py main 24 1 || exit 1; fi
    if want probe; then step "$SM/logs" huginn_probe - "$SM/huginn" r4_huginn.py probe 20 || exit 1; fi ) || ok=""
fi
if [ -z "$ok" ]; then
  echo "SMOKE FAILED ($STAGE): full run not started"; touch "$L/smoke_$STAGE.failed"; touch "$R/POD_${KEY}_$STAGE.DONE" "$R/POD_$KEY.DONE"; exit 1
fi
echo "$(date -u +%FT%TZ) smoke ok ($STAGE)"
rm -rf "$L/smoke_$STAGE"; cp -r "$SM/logs" "$L/smoke_$STAGE"

# ---- full run
export BIG_DIR=/workspace/big
for m in $MODELS; do
  s=$(slug "$m")
  if want main; then step "$L" "${s}_main" "$m" "$R/$s" r4_main_test.py 1000 "$NJAC"; fi
  if want probe; then
    step "$L" "${s}_probe" "$m" "$R/$s" r4_two_step.py run && \
      step "$L" "${s}_side" "$m" "$R/$s" r4_side_loop.py 150 400
  fi
done
if [ -n "$HUGINN" ]; then
  ( export PYTHONPATH=/workspace/hf4
    if want main; then step "$L" huginn_main - "$R/huginn-0125" r4_huginn.py main 826 16; fi
    if want probe; then step "$L" huginn_probe - "$R/huginn-0125" r4_huginn.py probe 3000; fi )
  if want main; then step "$L" cross - "$R" r4_report.py cross; fi
fi
rm -f "$L/verdict.done"  # always refresh the verdict with whatever exists now
step "$L" verdict - "$R" r4_report.py verdict
ls "$L"/*.failed 2>/dev/null && echo "some steps FAILED"
echo "$(date -u +%FT%TZ) pod $KEY $STAGE done"
touch "$R/POD_${KEY}_$STAGE.DONE" "$R/POD_$KEY.DONE"
