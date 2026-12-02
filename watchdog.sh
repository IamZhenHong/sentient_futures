#!/usr/bin/env bash
# Dead-man's switch: stops this pod if Claude's session goes quiet.
# Pods with a network volume may refuse "stop"; then the pod is terminated
# instead (everything that matters is on the volume at /workspace).
# Stops when no job is running and /workspace/.heartbeat is older than the idle
# limit, or unconditionally after HARD_LIMIT seconds. While results are newer
# than the last pull (/workspace/.pulled) the idle limit is longer, to give a
# reconnecting session time to copy them off.
set -a; . /etc/rp_environment; set +a
IDLE_LIMIT=${IDLE_LIMIT:-5400}                 # 90 min
IDLE_LIMIT_UNPULLED=${IDLE_LIMIT_UNPULLED:-21600}  # 6 h
HARD_LIMIT=${HARD_LIMIT:-50400}                # 14 h
START=$(date +%s)
touch /workspace/.heartbeat

while true; do
  sleep 300
  now=$(date +%s)
  idle=$(( now - $(stat -c %Y /workspace/.heartbeat) ))
  if pgrep -f "python .*\.py|run_all.sh|run_round2.sh|run_round3.sh|run_pod3.sh" >/dev/null; then job=1; else job=0; fi
  newest=$(find /workspace/results -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
  pulled=$(stat -c %Y /workspace/.pulled 2>/dev/null || echo 0)
  limit=$IDLE_LIMIT; (( ${newest:-0} > pulled )) && limit=$IDLE_LIMIT_UNPULLED
  echo "$(date -u +%FT%TZ) idle=${idle}s job=${job} limit=${limit}s up=$(( now - START ))s" >> /workspace/watchdog.log
  if (( now - START > HARD_LIMIT )) || (( job == 0 && idle > limit )); then
    echo "$(date -u +%FT%TZ) stopping pod" >> /workspace/watchdog.log
    runpodctl stop pod "$RUNPOD_POD_ID" >> /workspace/watchdog.log 2>&1 \
      || runpodctl remove pod "$RUNPOD_POD_ID" >> /workspace/watchdog.log 2>&1
    exit 0
  fi
done
