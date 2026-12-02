#!/usr/bin/env bash
# Every round-2 step at tiny sizes on the real model, in /workspace/smoke
# (its own results and cache dirs, so nothing leaks into the real run).
# Usage: smoke_test.sh 4b|8b|14b   (SMOKE_ONLY="step ..." reruns just those steps, keeping the rest)
set -uo pipefail
cd /workspace/recurrence
case "$1" in
  4b|qwen|fu2) export RECUR_MODEL=Qwen/Qwen3-4B ;;
  8b) export RECUR_MODEL=Qwen/Qwen3-8B ;;
  14b) export RECUR_MODEL=Qwen/Qwen3-14B ;;
  llama) export RECUR_MODEL=meta-llama/Llama-3.1-8B ;;
esac
S=/workspace/smoke
[ -z "${SMOKE_ONLY:-}" ] && rm -rf $S
export RECUR_RESULTS=$S/results BIG_DIR=$S/big PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $RECUR_RESULTS
# 24 prompts as this model's prompt set (prompts_file() picks it up): the pool
# for Qwen; for other tokenizers, the refiltered set (answers re-tokenized).
if [[ "$RECUR_MODEL" == Qwen/* ]]; then
  python -c "import json; json.dump(json.load(open('/workspace/results/prompts.json'))[:24], open('$RECUR_RESULTS/prompts.json', 'w'))"
else
  python -u build_prompts.py refilter > $S/refilter.log 2>&1 && tail -1 $S/refilter.log
  python -c "import json; p='$RECUR_RESULTS/prompts.json'; json.dump(json.load(open(p))[:24], open(p, 'w'))"
fi
fails=0
run() {
  local name=$1; shift
  [ -n "${SMOKE_ONLY:-}" ] && [[ " $SMOKE_ONLY " != *" $name "* ]] && return 0
  local t0=$(date +%s)
  if python -u "$@" > "$S/$name.log" 2>&1; then echo "ok   $name ($(( $(date +%s) - t0 ))s)"
  else echo "FAIL $name ($(( $(date +%s) - t0 ))s)"; tail -25 "$S/$name.log"; fails=$((fails + 1)); fi
}
if [ "$1" = fu2 ]; then  # follow-up 2: readout-direction check on four models, Huginn trajectory
  run readout_4b readout_check.py 2
  RECUR_MODEL=meta-llama/Llama-3.1-8B run readout_llama readout_check.py 2
  RECUR_MODEL=Qwen/Qwen3-14B run readout_14b readout_check.py 2
  [ -d /workspace/hf4/transformers ] || pip install -q --target /workspace/hf4 --no-deps transformers==4.56.2 huggingface_hub==0.35.3 tokenizers==0.22.1
  PYTHONPATH=/workspace/hf4 run huginn looped_trajectory.py 8 3 6 3
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
  echo "smoke done: $fails failed"
  exit 0
fi
if [ "$1" = qwen ]; then  # the follow-up pod: Mini 4, strict diagonal, shrinkage and trajectory on 4B and 8B
  run mini4 mini4_one_step_jacobian.py 2
  run diag_full diag_full.py 1 2
  run shrink shrink_check.py
  run trajectory trajectory.py --albert 12 6
  export RECUR_MODEL=Qwen/Qwen3-8B
  run mini4_8b mini4_one_step_jacobian.py 2
  run shrink_8b shrink_check.py
  run trajectory_8b trajectory.py 12 6
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
  echo "smoke done: $fails failed"
  exit 0
fi
run mini4 mini4_one_step_jacobian.py 2
run mini1 mini1_layer_similarity.py 24
run expA_stats expA_housekeeping.py stats
run expA_mini1 expA_housekeeping.py mini1 --draws 1
run expA_mini4 expA_housekeeping.py mini4 --draws 1
run expA0 expA0_selectivity.py
run mini2 mini2_repeat_skip_swap.py 3
run expB_causal expB_answer_direction.py causal 3
run expB_restricted expB_answer_direction.py restricted 3
run expB_workspace expB_answer_direction.py workspace 2
run shrink shrink_check.py
run trajectory trajectory.py 12 6
[ "$1" = 4b ] && run albert_checks albert_checks.py 10
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo "smoke done: $fails failed"
