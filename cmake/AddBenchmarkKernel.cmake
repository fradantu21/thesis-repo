include_guard(GLOBAL)

function(_benchmark_compiler_slug out_var compiler_id)
  if(compiler_id STREQUAL "Clang")
    set(slug "clang")
  elseif(compiler_id STREQUAL "GNU")
    set(slug "gcc")
  elseif(compiler_id STREQUAL "NVHPC")
    set(slug "nvhpc")
  elseif(compiler_id STREQUAL "NVIDIA")
    set(slug "nvcc")
  else()
    string(TOLOWER "${compiler_id}" slug)
  endif()
  set(${out_var} "${slug}" PARENT_SCOPE)
endfunction()

function(_benchmark_common_target target kernel backend compiler_id compiler_version compiler_path)
  _benchmark_compiler_slug(compiler_slug "${compiler_id}")
  set(compiler_tag "${compiler_slug}-${compiler_version}")

  target_include_directories(${target} PRIVATE
    "${PROJECT_SOURCE_DIR}/common"
    "${PROJECT_SOURCE_DIR}/runner")
  target_compile_options(${target} PRIVATE ${BENCH_COMPILE_OPTIONS})
  target_compile_definitions(${target} PRIVATE
    ${BENCH_COMPILE_DEFINITIONS}
    BENCH_KERNEL_NAME="${kernel}"
    BENCH_BACKEND="${backend}"
    BENCH_COMPILER_ID="${compiler_id}"
    BENCH_COMPILER_VERSION="${compiler_version}"
    BENCH_COMPILER_PATH="${compiler_path}"
    BENCH_GPU_ARCH="sm_${BENCH_GPU_ARCH}")
  set_target_properties(${target} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    OUTPUT_NAME "${kernel}__${backend}__${compiler_tag}__sm${BENCH_GPU_ARCH}")
endfunction()

function(add_benchmark_kernel)
  set(options)
  set(one_value_args NAME CUDA_SOURCE OPENMP_SOURCE)
  cmake_parse_arguments(ARG "${options}" "${one_value_args}" "" ${ARGN})

  if(NOT ARG_NAME)
    message(FATAL_ERROR "add_benchmark_kernel requires NAME")
  endif()

  set(common_sources
    "${PROJECT_SOURCE_DIR}/common/cli.cpp"
    "${PROJECT_SOURCE_DIR}/runner/run_benchmark.cpp")

  if(BENCH_ENABLE_CUDA AND ARG_CUDA_SOURCE)
    set(target "${ARG_NAME}_cuda")
    add_executable(${target}
      "${PROJECT_SOURCE_DIR}/runner/main_cuda.cu"
      "${ARG_CUDA_SOURCE}"
      ${common_sources})
    _benchmark_common_target(${target} "${ARG_NAME}" "cuda"
      "${CMAKE_CUDA_COMPILER_ID}" "${CMAKE_CUDA_COMPILER_VERSION}" "${CMAKE_CUDA_COMPILER}")
    set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES "${BENCH_GPU_ARCH}")
    if(BUILD_TESTING)
      add_test(NAME "${target}_smoke" COMMAND $<TARGET_FILE:${target}>
        --size 1024 --blocks 2 --threads 128 --samples 1 --warmups 0)
      set_tests_properties("${target}_smoke" PROPERTIES LABELS "gpu;cuda")
    endif()
  endif()

  if(BENCH_ENABLE_OPENMP AND ARG_OPENMP_SOURCE)
    set(target "${ARG_NAME}_openmp")
    add_executable(${target}
      "${PROJECT_SOURCE_DIR}/runner/main_openmp.cpp"
      "${ARG_OPENMP_SOURCE}"
      ${common_sources})
    _benchmark_common_target(${target} "${ARG_NAME}" "openmp"
      "${CMAKE_CXX_COMPILER_ID}" "${CMAKE_CXX_COMPILER_VERSION}" "${CMAKE_CXX_COMPILER}")
    benchmark_configure_openmp_target(${target})
    if(BUILD_TESTING)
      add_test(NAME "${target}_smoke" COMMAND $<TARGET_FILE:${target}>
        --size 1024 --blocks 2 --threads 128 --samples 1 --warmups 0)
      set_tests_properties("${target}_smoke" PROPERTIES
        LABELS "gpu;openmp"
        ENVIRONMENT "OMP_TARGET_OFFLOAD=MANDATORY")
    endif()
  endif()
endfunction()
