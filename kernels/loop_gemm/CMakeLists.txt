set(loop_openmp_source "")
if(BENCH_ENABLE_OPENMP)
  benchmark_check_openmp_loop(loop_supported)
  if(loop_supported)
    set(loop_openmp_source "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cpp")
  endif()
endif()

add_benchmark_kernel(
  NAME loop_gemm
  CUDA_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cu"
  OPENMP_SOURCE "${loop_openmp_source}")

if(TARGET loop_gemm_openmp)
  target_compile_options(loop_gemm_openmp PRIVATE -Werror)
endif()
