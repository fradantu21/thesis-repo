set(tiled_openmp_source "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cpp")
if(BENCH_ENABLE_OPENMP AND CMAKE_CXX_COMPILER_ID STREQUAL "NVHPC"
    AND CMAKE_CXX_COMPILER_VERSION VERSION_EQUAL "26.5")
  set(tiled_openmp_source "")
  message(WARNING
    "tiled_gemm OpenMP target NOT BUILT: NVHPC 26.5 rejects requires "
    "dynamic_allocators, which this shared-memory allocator implementation "
    "requires. No ordinary-memory replacement is used. Other kernels can build; "
    "a sweep requesting this target will report a missing executable.")
endif()

add_benchmark_kernel(
  NAME tiled_gemm
  CUDA_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cu"
  OPENMP_SOURCE "${tiled_openmp_source}")

# Unsupported allocator directives must be reported, not silently ignored.
if(TARGET tiled_gemm_openmp)
  target_compile_options(tiled_gemm_openmp PRIVATE -Werror)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(tiled_gemm_openmp PRIVATE
      -Wno-error=unknown-cuda-version -Wno-error=pass-failed)
  endif()
endif()
