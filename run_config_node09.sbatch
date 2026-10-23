#!/usr/bin/env bash
set -euo pipefail

# Resource requests and log destinations are set by submit_node09.sh.
# No time or memory limit is requested; partition defaults still apply.
project_root="$1"
config="$2"
cd "$project_root"
source "$project_root/setup_env.sh"
# bench selects mandatory offload only for GPU OpenMP executables, and clears
# it for CPU runs. CPU jobs receive their configured worker allocation.
unset OMP_TARGET_OFFLOAD
export PYTHONUNBUFFERED=1

requeue_before_timeout() {
  trap '' USR1
  printf '\nTime limit approaching: requeueing job %s with --skip-existing.\n' "$SLURM_JOB_ID"
  # Requeue the same job before it reaches TIMEOUT, preserving dependencies.
  # Slurm terminates the current allocation and restarts this batch script.
  if scontrol requeue "$SLURM_JOB_ID"; then
    exit 0
  else
    printf 'ERROR: Slurm rejected requeue for job %s; automatic resume failed.\n' "$SLURM_JOB_ID" >&2
    exit 1
  fi
}
trap requeue_before_timeout USR1

printf 'Job %s (restart %s) on %s\nConfig: %s\nStarted: %s\n' \
  "$SLURM_JOB_ID" "${SLURM_RESTART_COUNT:-0}" "$(hostname)" "$config" "$(date --iso-8601=seconds)"

# A failed sweep fails this job; afterany still releases the next config.
# Background + wait lets Bash process the warning signal while the sweep runs.
srun --ntasks=1 python3 -u -m bench sweep --config "$config" --skip-existing &
sweep_pid=$!
if wait "$sweep_pid"; then
  printf 'Config completed: %s\n' "$config"
else
  status=$?
  printf 'Config failed with exit status %s: %s\n' "$status" "$config" >&2
  exit "$status"
fi
