#!/usr/bin/env bash
set -uo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_root" || exit 1
export CUDA_VISIBLE_DEVICES=1
export OMP_DEFAULT_DEVICE=0

jobs="${BUILD_JOBS:-4}"
if [[ ! "$jobs" =~ ^[1-9][0-9]*$ ]]; then
  printf 'Error: BUILD_JOBS must be a positive integer.\n' >&2
  exit 1
fi
if [[ "${1:-}" == "--help" ]]; then
  printf 'Usage: %s [cuda-sm89|openmp-nvhpc-sm89 ...]\n' "$0"
  printf 'Build L40S kernels using the incoming PATH; BUILD_JOBS defaults to 4.\n'
  printf 'Optional compiler overrides: NVCC, CUDAHOSTCXX, NVCXX.\n'
  exit 0
fi
if ! command -v make >/dev/null 2>&1; then
  printf 'Error: make is not on PATH; sm89 presets use Unix Makefiles.\n' >&2
  exit 1
fi
presets=("$@")
if ((${#presets[@]} == 0)); then
  presets=(cuda-sm89 openmp-nvhpc-sm89)
fi
for preset in "${presets[@]}"; do
  case "$preset" in
    cuda-sm89|openmp-nvhpc-sm89) ;;
    *) printf 'Error: unsupported sm89 preset: %s\n' "$preset" >&2; exit 1 ;;
  esac
done
failed=()
for preset in "${presets[@]}"; do
  printf '\nConfiguring %s\n' "$preset"
  configure_options=()
  if [[ "$preset" == cuda-sm89 ]]; then
    if ! compiler_path="$(command -v "${NVCC:-nvcc}")" ||
       ! host_compiler_path="$(command -v "${CUDAHOSTCXX:-g++}")"; then
      printf 'FAILED: nvcc or its host C++ compiler is unavailable.\n' >&2
      failed+=("$preset (compiler lookup)")
      continue
    fi
    printf 'Using CUDA compiler: %s\nUsing CUDA host compiler: %s\n' "$compiler_path" "$host_compiler_path"
    configure_options+=("-DCMAKE_CUDA_COMPILER=$compiler_path"
      "-DCMAKE_CXX_COMPILER=$host_compiler_path"
      "-DCMAKE_CUDA_HOST_COMPILER=$host_compiler_path")
  else
    if ! compiler_path="$(command -v "${NVCXX:-nvc++}")"; then
      printf 'FAILED: nvc++ is unavailable.\n' >&2
      failed+=("$preset (compiler lookup)")
      continue
    fi
    printf 'Using OpenMP compiler: %s\n' "$compiler_path"
    configure_options+=("-DCMAKE_CXX_COMPILER=$compiler_path")
  fi
  configured=false
  if cmake --preset "$preset" "${configure_options[@]}"; then
    configured=true
  elif [[ "$preset" == cuda-sm89 ]]; then
    printf '\nRetrying CUDA configuration after possible compiler cache reset\n'
    if cmake --preset "$preset" "${configure_options[@]}"; then
      configured=true
    fi
  fi
  if [[ "$configured" == false ]]; then
    failed+=("$preset (configure)")
    continue
  fi
  target_list="$project_root/build/$preset/benchmark-targets.txt"
  if [[ ! -s "$target_list" ]]; then
    failed+=("$preset (missing benchmark target list)")
    continue
  fi
  while IFS= read -r target; do
    [[ -n "$target" ]] || continue
    printf '\nBuilding %s / %s with %s jobs\n' "$preset" "$target" "$jobs"
    if ! cmake --build --preset "$preset" --target "$target" --parallel "$jobs"; then
      failed+=("$preset / $target")
    fi
  done < "$target_list"
done
if ((${#failed[@]} > 0)); then
  printf '\nBuild failures\n'
  printf '  FAILED: %s\n' "${failed[@]}"
  exit 1
fi
