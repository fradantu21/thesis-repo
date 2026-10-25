set(nvhcp_transfer_openmp_source "")
if(BENCH_ENABLE_OPENMP)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "NVHPC")
    set(nvhcp_transfer_openmp_source "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cpp")
  else()
    message(WARNING
      "transfer_kernel_nvhcp OpenMP target NOT BUILT: this flag-based variant "
      "requires NVHPC. No substitute is used for ${CMAKE_CXX_COMPILER_ID}; "
      "a sweep requesting it will report a missing executable.")
  endif()
endif()

add_benchmark_kernel(
  NAME transfer_kernel_nvhcp
  OPENMP_SOURCE "${nvhcp_transfer_openmp_source}")

if(TARGET transfer_kernel_nvhcp_openmp)
  target_compile_options(transfer_kernel_nvhcp_openmp PRIVATE
    -gpu=mem:separate:pinnedalloc)
  target_link_options(transfer_kernel_nvhcp_openmp PRIVATE
    -gpu=mem:separate:pinnedalloc)
endif()
