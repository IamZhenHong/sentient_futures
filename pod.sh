#!/usr/bin/env bash
# Helpers for the Runpod pods listed in pods.conf, one "<name> <user@host> <port>" per line.
#   ./pod.sh <pod> push            copy code + the prompt pool to the pod
#   ./pod.sh <pod> pull            copy results/round2 and round3 back (never *.pt; large arrays stay on the pod)
#   ./pod.sh <pod> run <cmd...>    run a command in /workspace/recurrence with the pod env
#   ./pod.sh <pod> bg <log> <cmd...>  start a detached job (setsid), output to <log>
#   ./pod.sh <pod> stop            kill the pipeline's jobs (run_round2.sh lanes and their python steps)
#   ./pod.sh <pod> ssh             interactive shell
set -euo pipefail
cd "$(dirname "$0")"

name=${1:?usage: $0 <pod> push|pull|run <cmd...>|ssh}
shift
read -r HOST PORT < <(awk -v n="$name" '$1 == n {print $2, $3}' pods.conf) || true
[ -n "${HOST:-}" ] || { echo "no pod '$name' in pods.conf" >&2; exit 1; }
KEY=~/.ssh/id_ed25519
SSH_OPTS="-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -i $KEY -p $PORT"

case "${1:-}" in
  push)
    rsync -az --exclude __pycache__ -e "ssh $SSH_OPTS" recurrence setup_pod.sh download_assets.py watchdog.sh "$HOST:/workspace/"
    ssh $SSH_OPTS "$HOST" "mkdir -p /workspace/results/mini3"
    rsync -az -e "ssh $SSH_OPTS" results/prompts.json results/prompts_wrong.json "$HOST:/workspace/results/"
    rsync -az -e "ssh $SSH_OPTS" results/mini3/albert_prompts.json "$HOST:/workspace/results/mini3/"
    # refiltered prompt sets from earlier runs (the trajectory study on Qwen3-8B needs them)
    rsync -az -e "ssh $SSH_OPTS" --include='*/' --include='prompts.json' --include='prompts_wrong.json' --exclude='*' \
      --prune-empty-dirs results/round2/ "$HOST:/workspace/results/round2/"
    rsync -az -e "ssh $SSH_OPTS" --include='*/' --include='prompts.json' --include='prompts_wrong.json' --exclude='*' \
      --prune-empty-dirs results/round3/ "$HOST:/workspace/results/round3/"
    if [ -f results/round4/twohop_items.json ]; then  # round 4: the two-step question sample
      ssh $SSH_OPTS "$HOST" "mkdir -p /workspace/results/round4"
      rsync -az -e "ssh $SSH_OPTS" results/round4/twohop_items.json "$HOST:/workspace/results/round4/"
    fi ;;
  pull)
    mkdir -p results/round2
    for r in round2 round3 round4; do  # whichever rounds exist on the pod
      ssh $SSH_OPTS "$HOST" "test -d /workspace/results/$r" || continue
      mkdir -p results/$r
      rsync -az --exclude "*.pt" -e "ssh $SSH_OPTS" "$HOST:/workspace/results/$r/" results/$r/
    done
    ssh $SSH_OPTS "$HOST" "touch /workspace/.pulled /workspace/.heartbeat" ;;
  run)
    shift
    ssh $SSH_OPTS "$HOST" "touch /workspace/.heartbeat; set -a; . /etc/rp_environment; set +a; cd /workspace/recurrence && $*" ;;
  bg)  # bg <logfile> <cmd...>: start a detached job (survives the ssh session) in /workspace/recurrence
    log=${2:?usage: $0 <pod> bg <logfile> <cmd...>}; shift 2
    ssh -n $SSH_OPTS "$HOST" "touch /workspace/.heartbeat; set -a; . /etc/rp_environment; set +a; cd /workspace/recurrence && setsid -f $* > $log 2>&1 < /dev/null; echo launched: $*" ;;
  stop)  # kill pipeline jobs only (anchored patterns, so this ssh shell itself never matches)
    ssh -n $SSH_OPTS "$HOST" "pkill -9 -f '^bash run_(round2|round3|pod3)'; sleep 1; pkill -9 -f '^python -u'; sleep 4; echo left:; pgrep -af '^(bash run_(round2|round3|pod3)|python -u)' || echo none" ;;
  ssh)
    exec ssh -t ${SSH_OPTS/BatchMode=yes/BatchMode=no} "$HOST" ;;
  *) echo "usage: $0 <pod> push|pull|run <cmd...>|bg <log> <cmd...>|ssh" >&2; exit 1 ;;
esac
