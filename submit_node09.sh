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
# Request actual CPU workers for CPU configurations. The GPU-only default stays
# at one host CPU; CPU configs are selected explicitly by their file paths.
config_cpus=()
for config in "${configs[@]}"; do
  cpus="$(python3 -c '
import sys, yaml
with open(sys.argv[1]) as stream:
    config = yaml.safe_load(stream)
backends = config.get("backends", [])
if isinstance(backends, str):
    backends = [backends]
workers = config.get("threads", 256)
if not isinstance(workers, list):
    workers = [workers]
if not workers or any(int(value) <= 0 for value in workers):
    raise SystemExit("threads must contain positive integers")
cpus = max(int(value) for value in workers) if "openmp-cpu" in backends else 1
host_workers = config.get("parameters", {}).get("host_threads", [1])
if not isinstance(host_workers, list):
    host_workers = [host_workers]
if not host_workers or any(int(value) <= 0 for value in host_workers):
    raise SystemExit("host_threads must contain positive integers")
print(max(cpus, *(int(value) for value in host_workers)))
' "$config")"
  config_cpus+=("$cpus")
done
previous_job=""
config_index=0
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
    --cpus-per-task="${config_cpus[$config_index]}" --exclusive --requeue --signal=B:USR1@60 --open-mode=append \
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
  config_index=$((config_index + 1))
done
