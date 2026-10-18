set(gcc_vector_openmp_source "")
if(BENCH_ENABLE_OPENMP)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(gcc_vector_openmp_source "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cpp")
  else()
    message(WARNING
      "vector_add_gcc OpenMP target NOT BUILT: this variant is restricted "
      "to GCC. No substitute is used for ${CMAKE_CXX_COMPILER_ID}; a sweep "
      "requesting it will report a missing executable.")
  endif()
endif()

add_benchmark_kernel(
  NAME vector_add_gcc
  CUDA_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cu"
  OPENMP_SOURCE "${gcc_vector_openmp_source}")

if(TARGET vector_add_gcc_openmp)
  target_compile_options(vector_add_gcc_openmp PRIVATE -Werror)
endif()
