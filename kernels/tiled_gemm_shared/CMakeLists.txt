add_benchmark_kernel(
  NAME tiled_gemm_shared
  CUDA_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cu"
  OPENMP_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cpp")
