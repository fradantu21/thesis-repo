add_benchmark_kernel(
  NAME heat_diffusion_task
  CUDA_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cu"
  OPENMP_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cpp")

if(TARGET heat_diffusion_task_openmp)
  # Unsupported directives must fail rather than silently becoming CPU work.
  target_compile_options(heat_diffusion_task_openmp PRIVATE -Werror)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(heat_diffusion_task_openmp PRIVATE
      -Wno-error=unknown-cuda-version)
  endif()
endif()
