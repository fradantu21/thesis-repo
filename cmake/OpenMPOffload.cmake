include_guard(GLOBAL)

include(CheckCXXSourceCompiles)

function(_benchmark_openmp_flags out_var)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(flags
      -fopenmp
      -fopenmp-targets=nvptx64-nvidia-cuda
      -Xopenmp-target=nvptx64-nvidia-cuda
      -march=sm_${BENCH_GPU_ARCH})
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(flags -fopenmp -foffload=nvptx-none
      -foffload-options=nvptx-none=-misa=sm_${BENCH_GPU_ARCH})
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "NVHPC")
    set(flags -mp=gpu -gpu=cc${BENCH_GPU_ARCH})
  else()
    message(FATAL_ERROR
      "Unsupported OpenMP offload compiler: ${CMAKE_CXX_COMPILER_ID}. "
      "Supported compiler families are Clang, GNU, and NVHPC.")
  endif()
  set(${out_var} "${flags}" PARENT_SCOPE)
endfunction()

function(benchmark_check_openmp_offload)
  _benchmark_openmp_flags(flags)
  string(JOIN " " required_flags ${flags})
  set(CMAKE_REQUIRED_FLAGS "${required_flags}")
  set(CMAKE_REQUIRED_LINK_OPTIONS ${flags})
  unset(BENCH_OPENMP_OFFLOAD_COMPILES CACHE)
  check_cxx_source_compiles([=[
    #include <omp.h>
    int main() {
      const int device = omp_get_default_device();
      void *allocation = omp_target_alloc(4, device);
      if (allocation)
        omp_target_free(allocation, device);

      int initial = 1;
      #pragma omp target map(from: initial)
      initial = omp_is_initial_device();
      return initial;
    }
  ]=] BENCH_OPENMP_OFFLOAD_COMPILES)

  if(NOT BENCH_OPENMP_OFFLOAD_COMPILES)
    message(FATAL_ERROR
      "${CMAKE_CXX_COMPILER} cannot compile and link NVIDIA OpenMP target "
      "offload for sm_${BENCH_GPU_ARCH}. Install the compiler's NVPTX "
      "offload runtime or select another preset.")
  endif()

  set(BENCH_OPENMP_FLAGS "${flags}" PARENT_SCOPE)
endfunction()

function(benchmark_configure_openmp_target target)
  target_compile_options(${target} PRIVATE ${BENCH_OPENMP_FLAGS})
  target_link_options(${target} PRIVATE ${BENCH_OPENMP_FLAGS})
endfunction()
