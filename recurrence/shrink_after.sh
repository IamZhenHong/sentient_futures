#!/usr/bin/env bash
# Wait for a model's Mini 4 to finish on this pod, then run the damping check on it.
L=/workspace/results/round3/$(echo "${1#*/}" | tr '[:upper:]' '[:lower:]')/logs
until [ -f "$L/mini4.done" ] || [ -f "$L/mini4.failed" ]; do sleep 20; done
bash /workspace/recurrence/shrink_round3.sh "$1"
