set(pinned_openmp_source "")
if(BENCH_ENABLE_OPENMP)
  include(CheckCXXSourceCompiles)
  function(check_pinned_host_allocator out_var)
    set(compile_flags ${BENCH_FLAGS})
    list(FILTER compile_flags EXCLUDE REGEX "^(-L|-Wl,)")
    list(APPEND compile_flags -Werror)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      list(APPEND compile_flags -Wno-error=unknown-cuda-version)
    endif()
    string(JOIN " " CMAKE_REQUIRED_FLAGS ${compile_flags})
    set(CMAKE_REQUIRED_LINK_OPTIONS ${BENCH_FLAGS})
    list(FILTER CMAKE_REQUIRED_LINK_OPTIONS INCLUDE REGEX "^(-L|-Wl,)")
    unset(BENCH_PINNED_HOST_ALLOCATOR_COMPILES CACHE)
    check_cxx_source_compiles([=[
      #include <omp.h>
      int main() {
        omp_alloctrait_t traits[] = {
          {omp_atk_pinned, omp_atv_true},
          {omp_atk_fallback, omp_atv_null_fb}
        };
        omp_allocator_handle_t allocator =
          omp_init_allocator(omp_default_mem_space, 2, traits);
        if (allocator == omp_null_allocator) return 1;
        void *data = omp_alloc(64, allocator);
        if (!data) {
          omp_destroy_allocator(allocator);
          return 1;
        }
        omp_free(data, allocator);
        omp_destroy_allocator(allocator);
        return 0;
      }
    ]=] BENCH_PINNED_HOST_ALLOCATOR_COMPILES)
    set(${out_var} ${BENCH_PINNED_HOST_ALLOCATOR_COMPILES} PARENT_SCOPE)
  endfunction()
  check_pinned_host_allocator(pinned_allocator_supported)
  if(pinned_allocator_supported)
    set(pinned_openmp_source "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cpp")
  else()
    message(WARNING
      "transfer_kernel_pinned OpenMP target NOT BUILT: ${CMAKE_CXX_COMPILER} "
      "cannot compile/link the pinned host allocator API. No pageable-memory "
      "replacement is used. Other kernels can build; a sweep requesting this "
      "compiler will report a missing executable. See CMakeFiles/CMakeError.log "
      "or CMakeFiles/CMakeConfigureLog.yaml in ${CMAKE_BINARY_DIR}.")
  endif()
endif()

add_benchmark_kernel(
  NAME transfer_kernel_pinned
  CUDA_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cu"
  OPENMP_SOURCE "${pinned_openmp_source}")

if(TARGET transfer_kernel_pinned_openmp)
  target_compile_options(transfer_kernel_pinned_openmp PRIVATE -Werror)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(transfer_kernel_pinned_openmp PRIVATE
      -Wno-error=unknown-cuda-version)
  endif()
endif()
