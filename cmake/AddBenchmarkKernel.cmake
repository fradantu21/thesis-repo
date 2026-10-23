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
  file(APPEND "${CMAKE_BINARY_DIR}/benchmark-targets.txt" "${target}\n")
  _benchmark_compiler_slug(compiler_slug "${compiler_id}")
  set(compiler_tag "${compiler_slug}-${compiler_version}")

  target_include_directories(${target} PRIVATE
    "${PROJECT_SOURCE_DIR}/common"
    "${PROJECT_SOURCE_DIR}/runner")
  set(compile_flags ${BENCH_FLAGS})
  list(FILTER compile_flags EXCLUDE REGEX "^(-L|-Wl,)")
  target_compile_options(${target} PRIVATE ${compile_flags})
  target_link_options(${target} PRIVATE ${BENCH_FLAGS})
  if(backend STREQUAL "openmp-cpu")
    set(architecture "cpu")
    set(architecture_suffix "cpu")
  else()
    set(architecture "sm_${BENCH_GPU_ARCH}")
    set(architecture_suffix "sm${BENCH_GPU_ARCH}")
  endif()
  target_compile_definitions(${target} PRIVATE
    BENCH_KERNEL_NAME="${kernel}"
    BENCH_BACKEND="${backend}"
    BENCH_COMPILER_ID="${compiler_id}"
    BENCH_COMPILER_VERSION="${compiler_version}"
    BENCH_COMPILER_PATH="${compiler_path}"
    BENCH_GPU_ARCH="${architecture}")
  set_target_properties(${target} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    OUTPUT_NAME "${kernel}__${backend}__${compiler_tag}__${architecture_suffix}")

  if(backend MATCHES "^openmp" AND compiler_id STREQUAL "GNU")
    set(runtime_compiler "${compiler_path}")
    set(runtime_libraries libstdc++.so libgomp.so libgcc_s.so.1)
    if(backend STREQUAL "openmp")
      list(APPEND runtime_libraries libgomp-plugin-nvptx.so)
    endif()
  elseif(backend STREQUAL "cuda" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(runtime_compiler "${CMAKE_CXX_COMPILER}")
    set(runtime_libraries libstdc++.so libgcc_s.so.1)
  endif()
  if(runtime_libraries)
    set(runtime_dirs)
    foreach(library IN LISTS runtime_libraries)
      execute_process(
        COMMAND "${runtime_compiler}" "-print-file-name=${library}"
        RESULT_VARIABLE lookup_status
        OUTPUT_VARIABLE library_path
        OUTPUT_STRIP_TRAILING_WHITESPACE)
      if(NOT lookup_status EQUAL 0 OR NOT IS_ABSOLUTE "${library_path}"
          OR NOT EXISTS "${library_path}")
        message(FATAL_ERROR
          "Could not locate ${library} for ${target} using ${runtime_compiler}: ${library_path}")
      endif()
      get_filename_component(runtime_dir "${library_path}" DIRECTORY)
      get_filename_component(runtime_dir "${runtime_dir}" REALPATH)
      list(APPEND runtime_dirs "${runtime_dir}")
    endforeach()
    list(REMOVE_DUPLICATES runtime_dirs)
    set_target_properties(${target} PROPERTIES BUILD_RPATH "${runtime_dirs}")
    # libgomp loads its NVPTX plugin with dlopen. DT_RPATH also applies to that
    # indirect lookup and takes precedence over a conflicting LD_LIBRARY_PATH.
    target_link_options(${target} PRIVATE
      "$<$<LINK_LANGUAGE:CUDA>:-Xlinker=--disable-new-dtags>"
      "$<$<NOT:$<LINK_LANGUAGE:CUDA>>:-Wl,--disable-new-dtags>")
  endif()
endfunction()

function(add_benchmark_kernel)
  set(options)
  set(one_value_args NAME CUDA_SOURCE OPENMP_SOURCE CPU_SOURCE)
  cmake_parse_arguments(ARG "${options}" "${one_value_args}" "" ${ARGN})

  if(NOT ARG_NAME)
    message(FATAL_ERROR "add_benchmark_kernel requires NAME")
  endif()

  set(common_sources
    "${PROJECT_SOURCE_DIR}/common/cli.cpp"
    "${PROJECT_SOURCE_DIR}/runner/run_benchmark.cpp")

  if(BENCH_ENABLE_OPENMP_CPU AND ARG_CPU_SOURCE)
    set(target "${ARG_NAME}_openmp_cpu")
    add_executable(${target}
      "${PROJECT_SOURCE_DIR}/runner/main_openmp.cpp"
      "${ARG_CPU_SOURCE}"
      ${common_sources})
    _benchmark_common_target(${target} "${ARG_NAME}" "openmp-cpu"
      "${CMAKE_CXX_COMPILER_ID}" "${CMAKE_CXX_COMPILER_VERSION}" "${CMAKE_CXX_COMPILER}")
  endif()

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
    if(BUILD_TESTING)
      add_test(NAME "${target}_smoke" COMMAND $<TARGET_FILE:${target}>
        --size 1024 --blocks 2 --threads 128 --samples 1 --warmups 0)
      set_tests_properties("${target}_smoke" PROPERTIES
        LABELS "gpu;openmp"
        ENVIRONMENT "OMP_TARGET_OFFLOAD=MANDATORY")
    endif()
  endif()
endfunction()
