#!/usr/bin/env bash
# Helpers for the current Runpod pod. Update HOST/PORT when a new pod is deployed.
#   ./pod.sh push            copy code to the pod
#   ./pod.sh pull            copy results back to ./results
#   ./pod.sh run <cmd...>    run a command in /workspace/recurrence with the pod env
set -euo pipefail
cd "$(dirname "$0")"

HOST=root@47.47.180.127
PORT=13842
KEY=~/.ssh/id_ed25519
SSH_OPTS="-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -i $KEY -p $PORT"

case "${1:-}" in
  push) rsync -az --exclude __pycache__ -e "ssh $SSH_OPTS" recurrence setup_pod.sh download_assets.py watchdog.sh "$HOST:/workspace/" ;;
  pull) mkdir -p results && rsync -az --exclude "*.pt" -e "ssh $SSH_OPTS" "$HOST:/workspace/results/" results/ \
          && ssh $SSH_OPTS "$HOST" "touch /workspace/.pulled /workspace/.heartbeat" ;;
  run)  shift; ssh $SSH_OPTS "$HOST" "touch /workspace/.heartbeat; set -a; . /etc/rp_environment; set +a; cd /workspace/recurrence && $*" ;;
  *)    echo "usage: $0 push|pull|run <cmd>" >&2; exit 1 ;;
esac
