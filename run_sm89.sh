#!/usr/bin/env bash
set -uo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_root" || exit 1
export CUDA_VISIBLE_DEVICES=1
export OMP_DEFAULT_DEVICE=0
export PYTHONUNBUFFERED=1

if [[ "${1:-}" == "--help" ]]; then
  printf 'Usage: %s [configs/NAME_l40s.yaml ...]\n' "$0"
  printf 'Run existing L40S executables sequentially on GPU 1 with --skip-existing.\n'
  printf 'Without arguments, run every configs/*_l40s.yaml. PYTHON defaults to python3.\n'
  exit 0
fi
configs=("$@")
if ((${#configs[@]} == 0)); then
  shopt -s nullglob
  configs=("$project_root"/configs/*_l40s.yaml)
fi
if ((${#configs[@]} == 0)); then
  printf 'Error: no L40S configs found.\n' >&2
  exit 1
fi
for config in "${configs[@]}"; do
  if [[ ! -f "$config" ]]; then
    printf 'Error: config does not exist: %s\n' "$config" >&2
    exit 1
  fi
done
failed=()
printf 'Running sequentially with CUDA_VISIBLE_DEVICES=%s and OMP_DEFAULT_DEVICE=%s\n' \
  "$CUDA_VISIBLE_DEVICES" "$OMP_DEFAULT_DEVICE"
for config in "${configs[@]}"; do
  printf '\nRunning config: %s\n' "$config"
  if ! "${PYTHON:-python3}" -m bench sweep --config "$config" --skip-existing; then
    printf 'FAILED: %s; continuing with the next config.\n' "$config" >&2
    failed+=("$config")
  fi
done
if ((${#failed[@]} > 0)); then
  printf '\nConfig failures\n'
  printf '  FAILED: %s\n' "${failed[@]}"
  exit 1
fi
