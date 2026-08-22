cmake_minimum_required(VERSION 3.22)

project(thesis_benchmarks LANGUAGES CXX)

option(BENCH_ENABLE_CUDA "Build CUDA benchmark executables" OFF)
option(BENCH_ENABLE_OPENMP "Build OpenMP target-offload executables" OFF)
option(BENCH_REQUIRE_GPU "Reject OpenMP host fallback at runtime" ON)
set(BENCH_GPU_ARCH "75" CACHE STRING "NVIDIA compute capability without punctuation (75, 80, ...)" )

if(NOT BENCH_ENABLE_CUDA AND NOT BENCH_ENABLE_OPENMP)
  message(FATAL_ERROR "Enable at least one backend with BENCH_ENABLE_CUDA or BENCH_ENABLE_OPENMP")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Benchmark flags are ordinary variables so they never depend on cached
# CMAKE_<LANG>_FLAGS_<CONFIG> defaults.
set(BENCH_COMPILE_OPTIONS -O3)
set(BENCH_COMPILE_DEFINITIONS NDEBUG)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(AddBenchmarkKernel)

if(BENCH_ENABLE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

if(BENCH_ENABLE_OPENMP)
  include(OpenMPOffload)
  benchmark_check_openmp_offload()
endif()

include(CTest)
add_subdirectory(kernels)
