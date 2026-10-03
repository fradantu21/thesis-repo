#!/usr/bin/env bash
set -uo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_root" || exit 1

jobs="${BUILD_JOBS:-4}"
if [[ ! "$jobs" =~ ^[1-9][0-9]*$ ]]; then
  printf 'Error: BUILD_JOBS must be a positive integer.\n' >&2
  exit 1
fi

# Explicit version presets avoid rebuilding the PATH-dependent GCC preset.
presets=(
  cuda-sm80
  openmp-gcc14-sm80
  openmp-gcc16-sm80
  openmp-clang-sm80
  openmp-clang22-sm80
  openmp-nvhpc-sm80
)
failed=()

for preset in "${presets[@]}"; do
  if [[ "$preset" == "openmp-gcc14-sm80" ]]; then
    printf '\nLoading setup_env.sh for OpenMP builds\n'
    source "$project_root/setup_env.sh"
  fi
  printf '\nConfiguring %s\n' "$preset"
  configure_options=()
  if [[ "$preset" == "cuda-sm80" ]]; then
    if ! cuda_compiler_path="$(command -v nvcc)"; then
      printf 'FAILED: nvcc is not available before loading setup_env.sh.\n' >&2
      failed+=("$preset (compiler lookup)")
      continue
    fi
    printf 'Using CUDA compiler: %s\n' "$cuda_compiler_path"
    configure_options+=("-DCMAKE_CUDA_COMPILER=$cuda_compiler_path")
  fi
  configured=false
  if cmake --preset "$preset" "${configure_options[@]}"; then
    configured=true
  elif [[ "$preset" == "cuda-sm80" ]]; then
    printf '\nRetrying CUDA configuration with preset settings after possible cache reset\n'
    if cmake --preset "$preset" "${configure_options[@]}"; then
      configured=true
    fi
  fi
  if [[ "$configured" == false ]]; then
    printf 'FAILED to configure %s; continuing with the next preset.\n' "$preset" >&2
    failed+=("$preset (configure)")
    continue
  fi

  target_list="$project_root/build/$preset/benchmark-targets.txt"
  if [[ ! -s "$target_list" ]]; then
    printf 'FAILED: no benchmark target list for %s.\n' "$preset" >&2
    failed+=("$preset (missing benchmark target list)")
    continue
  fi
  while IFS= read -r target; do
    [[ -n "$target" ]] || continue
    printf '\nBuilding %s / %s with %s jobs\n' "$preset" "$target" "$jobs"
    if ! cmake --build --preset "$preset" --target "$target" --parallel "$jobs"; then
      printf 'FAILED: %s / %s; continuing with the next kernel.\n' "$preset" "$target" >&2
      failed+=("$preset / $target")
    fi
  done < "$target_list"
done

if ((${#failed[@]} > 0)); then
  printf '\nBuild failures\n'
  for failure in "${failed[@]}"; do
    printf '  FAILED: %s\n' "$failure"
  done
  exit 1
fi
