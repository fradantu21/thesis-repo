#!/usr/bin/env bash
set -euo pipefail

# One capture per job. Slurm partition time and memory defaults still apply.
project_root="$1"
payload="$2"
cd "$project_root"

printf 'Job %s: %s on %s\nStarted: %s\n' \
  "$SLURM_JOB_ID" "$SLURM_JOB_NAME" "$(hostname)" "$(date --iso-8601=seconds)"
export PYTHONUNBUFFERED=1
if srun --ntasks=1 python3 "$project_root/profile_heat.py" run-case "$payload"; then
  printf 'Profiling case completed: %s\n' "$SLURM_JOB_NAME"
else
  status=$?
  printf 'FAILED: %s (exit %s)\n' "$SLURM_JOB_NAME" "$status" >&2
  exit "$status"
fi
