add_benchmark_kernel(
  NAME gemm_simd
  CUDA_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cu"
  OPENMP_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cpp")
