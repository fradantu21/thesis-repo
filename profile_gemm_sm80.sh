#!/usr/bin/env bash
set -uo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_root" || exit 1

if ! command -v ncu >/dev/null 2>&1; then
  printf 'ERROR: ncu is not available in PATH.\n' >&2
  exit 1
fi

output_dir="$project_root/results/nsight/gemm_toolchains"
mkdir -p "$output_dir/naive_gemm" "$output_dir/tiled_gemm_shared" || exit 1
export OMP_TARGET_OFFLOAD=MANDATORY
failed=()

for comparison in naive_gemm tiled_gemm_shared; do
  for toolchain in cuda gcc16 clang22 nvhpc; do
    kernel="$comparison"
    threads=256
    case "$toolchain" in
      cuda)
        preset=cuda-sm80
        tag=cuda__nvcc-13.3.73
        if [[ "$comparison" == naive_gemm ]]; then
          kernel_regex='regex:naive_gemm'
        else
          kernel_regex='regex:tiled_gemm'
        fi
        ;;
      gcc16)
        preset=openmp-gcc16-sm80
        tag=openmp__gcc-16.2.0
        if [[ "$comparison" == naive_gemm ]]; then
          kernel=gemm_simd
          threads=8
        fi
        ;;
      clang22)
        preset=openmp-clang22-sm80
        tag=openmp__clang-22.1.8
        ;;
      nvhpc)
        preset=openmp-nvhpc-sm80
        tag=openmp__nvhpc-26.5.0
        ;;
    esac

    if [[ "$toolchain" != cuda ]]; then
      if [[ "$comparison" == naive_gemm ]]; then
        kernel_regex='regex:run_sample'
      else
        kernel_regex='regex:multiply'
      fi
    fi

    executable="$project_root/build/$preset/bin/${kernel}__${tag}__sm80"
    report="$output_dir/$comparison/${kernel}__${tag}__n2048_b128_t${threads}"
    printf '\nProfiling %s / %s: N=2048, blocks/teams=128, threads=%s\n' \
      "$toolchain" "$kernel" "$threads"
    printf 'Export: %s.ncu-rep\n' "$report"

    if [[ ! -x "$executable" ]]; then
      printf 'FAILED: executable missing or not executable: %s\n' "$executable" >&2
      failed+=("$comparison / $toolchain (missing executable)")
      continue
    fi

    if ! ncu --target-processes all --set full \
      --kernel-name-base demangled --kernel-name "$kernel_regex" \
      --launch-count 1 --force-overwrite --export "$report" \
      "$executable" \
      --size 2048 --blocks 128 --threads "$threads" --samples 1 --warmups 0; then
      failed+=("$comparison / $toolchain (profiling)")
    fi
  done
done

if ((${#failed[@]} > 0)); then
  printf '\nProfiling failures\n' >&2
  printf '  FAILED: %s\n' "${failed[@]}" >&2
  exit 1
fi
