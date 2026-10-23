add_benchmark_kernel(
  NAME naive_gemm
  CPU_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel_cpu.cpp"
  CUDA_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cu"
  OPENMP_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cpp")
