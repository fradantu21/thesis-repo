cmake_minimum_required(VERSION 3.22)

project(thesis_benchmarks LANGUAGES CXX)

option(BENCH_ENABLE_CUDA "Build CUDA benchmark executables" OFF)
option(BENCH_ENABLE_OPENMP "Build OpenMP target-offload executables" OFF)
set(BENCH_GPU_ARCH "75" CACHE STRING "NVIDIA compute capability without punctuation (75, 80, ...)" )

if(NOT BENCH_ENABLE_CUDA AND NOT BENCH_ENABLE_OPENMP)
  message(FATAL_ERROR "Enable at least one backend with BENCH_ENABLE_CUDA or BENCH_ENABLE_OPENMP")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT DEFINED ENV{BENCH_FLAGS} OR "$ENV{BENCH_FLAGS}" STREQUAL "")
  message(FATAL_ERROR "The selected preset must define BENCH_FLAGS")
endif()

# Keep benchmark flags out of CMake's cache so each preset is self-contained.
set(BENCH_FLAGS "$ENV{BENCH_FLAGS}")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(AddBenchmarkKernel)

if(BENCH_ENABLE_CUDA)
  # Compiler detection also builds CUDA targets, before kernel targets exist.
  set(CMAKE_CUDA_ARCHITECTURES "${BENCH_GPU_ARCH}")
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

if(BENCH_ENABLE_OPENMP)
  include(OpenMPOffload)
  benchmark_check_openmp_offload()
endif()

include(CTest)
file(WRITE "${CMAKE_BINARY_DIR}/benchmark-targets.txt" "")
add_subdirectory(kernels)
