set(gcc_tiled_openmp_source "")
if(BENCH_ENABLE_OPENMP)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(gcc_tiled_openmp_source "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cpp")
  else()
    message(WARNING
      "tiled_gemm_gcc OpenMP target NOT BUILT: this kernel requires GCC's "
      "NVPTX parallel-worker/warp mapping. No replacement is used for "
      "${CMAKE_CXX_COMPILER_ID}; a sweep requesting it will report a missing executable.")
  endif()
endif()

add_benchmark_kernel(
  NAME tiled_gemm_gcc
  CUDA_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cu"
  OPENMP_SOURCE "${gcc_tiled_openmp_source}")

if(TARGET tiled_gemm_gcc_openmp)
  target_compile_options(tiled_gemm_gcc_openmp PRIVATE -Werror)
endif()
