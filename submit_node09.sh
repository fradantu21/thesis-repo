#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_root"

if [[ "${1:-}" == "--help" ]]; then
  printf 'Usage: %s [configs/config_a30.yaml ...]\n' "$0"
  printf 'Queues one job per config on node09, sequentially, using existing builds.\n'
  printf 'Without arguments, selects configs/*_a30.yaml. Existing CSVs are skipped.\n'
  exit 0
fi

command -v sbatch >/dev/null || { printf 'Error: sbatch is not available. Run on the cluster.\n' >&2; exit 1; }
configs=("$@")
if (( ${#configs[@]} == 0 )); then
  shopt -s nullglob
  configs=(configs/*_a30.yaml)
fi
if (( ${#configs[@]} == 0 )); then
  printf 'Error: no configs selected.\n' >&2
  exit 1
fi
# Validate all paths before submitting any jobs.
for config in "${configs[@]}"; do
  if [[ ! -f "$config" ]]; then
    printf 'Error: config does not exist: %s\n' "$config" >&2
    exit 1
  fi
done

log_dir="$project_root/results/slurm"
mkdir -p "$log_dir"
previous_job=""
for config in "${configs[@]}"; do
  config_path="$(cd -- "$(dirname -- "$config")" && pwd)/$(basename -- "$config")"
  config_name="$(basename -- "$config")"
  config_name="${config_name%.*}"
  dependency=()
  if [[ -n "$previous_job" ]]; then
    dependency=("--dependency=afterany:$previous_job")
  fi
  submitted="$(sbatch --parsable \
    --partition=gpu-excl --nodelist=node09 --nodes=1 --ntasks=1 \
    --cpus-per-task=1 --exclusive --requeue --signal=B:USR1@60 --open-mode=append \
    --job-name="bench_$config_name" --chdir="$project_root" \
    --output="$log_dir/${config_name}_%j.out" \
    --error="$log_dir/${config_name}_%j.err" \
    "${dependency[@]}" \
    "$project_root/run_config_node09.sbatch" "$project_root" "$config_path")"
  job_id="${submitted%%;*}"
  printf 'Queued job %s: %s' "$job_id" "$config"
  if [[ -n "$previous_job" ]]; then
    printf ' (after job %s ends)' "$previous_job"
  fi
  printf '\n'
  previous_job="$job_id"
done
