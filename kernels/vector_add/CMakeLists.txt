add_benchmark_kernel(
  NAME vector_add
  CUDA_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cu"
  OPENMP_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cpp")
