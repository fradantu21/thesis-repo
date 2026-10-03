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

function(benchmark_check_openmp_loop out_var)
  # Linker-only options trigger unused-argument warnings during compilation.
  set(compile_flags ${BENCH_FLAGS})
  list(FILTER compile_flags EXCLUDE REGEX "^(-L|-Wl,)")
  list(APPEND compile_flags -Werror)
  string(JOIN " " CMAKE_REQUIRED_FLAGS ${compile_flags})
  set(CMAKE_REQUIRED_LINK_OPTIONS ${BENCH_FLAGS})
  list(FILTER CMAKE_REQUIRED_LINK_OPTIONS INCLUDE REGEX "^(-L|-Wl,)")
  unset(BENCH_OPENMP_LOOP_COMPILES CACHE)
  check_cxx_source_compiles([=[
    #include <omp.h>
    int main() {
      float *a = static_cast<float *>(omp_target_alloc(64 * sizeof(float), omp_get_default_device()));
      const int team_count = 2;
      const int thread_count = 32;
      #pragma omp target teams loop is_device_ptr(a) num_teams(team_count) thread_limit(thread_count)
      for (int i = 0; i < 64; ++i)
        a[i] = static_cast<float>(i);
      omp_target_free(a, omp_get_default_device());
      return 0;
    }
  ]=] BENCH_OPENMP_LOOP_COMPILES)
  if(BENCH_OPENMP_LOOP_COMPILES)
    message(STATUS "loop_gemm: target teams loop accepted by ${CMAKE_CXX_COMPILER}")
  else()
    message(WARNING
      "loop_gemm OpenMP target NOT BUILT: ${CMAKE_CXX_COMPILER} failed the "
      "target teams loop compile/link probe with warnings treated as errors. "
      "No replacement implementation is used. See CMakeFiles/CMakeError.log "
      "or CMakeFiles/CMakeConfigureLog.yaml in ${CMAKE_BINARY_DIR}. "
      "A sweep requesting this compiler will report a missing executable.")
  endif()
  set(${out_var} ${BENCH_OPENMP_LOOP_COMPILES} PARENT_SCOPE)
endfunction()
