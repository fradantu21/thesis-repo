include_guard(GLOBAL)

include(CheckCXXSourceCompiles)

function(benchmark_check_openmp_offload)
  string(JOIN " " required_flags ${BENCH_FLAGS})
  set(CMAKE_REQUIRED_FLAGS "${required_flags}")
  set(CMAKE_REQUIRED_LINK_OPTIONS ${BENCH_FLAGS})
  unset(BENCH_OPENMP_OFFLOAD_COMPILES CACHE)
  check_cxx_source_compiles([=[
    #include <omp.h>
    int main() {
      const int device = omp_get_default_device();
      void *allocation = omp_target_alloc(4, device);
      if (allocation)
        omp_target_free(allocation, device);

      #pragma omp target
      {}
      return 0;
    }
  ]=] BENCH_OPENMP_OFFLOAD_COMPILES)

  if(NOT BENCH_OPENMP_OFFLOAD_COMPILES)
    message(FATAL_ERROR
      "${CMAKE_CXX_COMPILER} cannot compile and link NVIDIA OpenMP target "
      "offload for sm_${BENCH_GPU_ARCH}. Install the compiler's NVPTX "
      "offload runtime or select another preset.")
  endif()

endfunction()
