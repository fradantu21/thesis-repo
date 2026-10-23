#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_root"
if [[ "${1:-}" == "--help" ]]; then
  printf 'Usage: %s [openmp-cpu-gcc16]\n' "$0"
  printf 'Build CPU OpenMP kernels with GCC 16; JOBS defaults to 4.\n'
  exit 0
fi
presets=("$@")
if (( ${#presets[@]} == 0 )); then
  source "$project_root/setup_env.sh"
  presets=(openmp-cpu-gcc16)
fi
failures=()
for preset in "${presets[@]}"; do
  if [[ "$preset" != openmp-cpu-gcc16 ]]; then
    printf 'Error: expected openmp-cpu-gcc16, received %s\n' "$preset" >&2
    exit 1
  fi
  printf '\nConfiguring %s\n' "$preset"
  if ! cmake --preset "$preset"; then
    failures+=("$preset (configure)")
    continue
  fi
  while IFS= read -r target; do
    [[ -n "$target" ]] || continue
    printf '\nBuilding %s / %s\n' "$preset" "$target"
    if ! cmake --build --preset "$preset" --target "$target" --parallel "${JOBS:-4}"; then
      failures+=("$preset / $target")
    fi
  done < "build/$preset/benchmark-targets.txt"
done
if (( ${#failures[@]} > 0 )); then
  printf '\nBuild failures\n'
  printf '  FAILED: %s\n' "${failures[@]}"
  exit 1
fi
