#include "kernel_interface.hpp"

#include <omp.h>

#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <string>

static std::size_t size;
static int threads;

static int device;

static float *h_a = nullptr;
static float *h_b = nullptr;
static float *h_c = nullptr;

static float *d_a = nullptr;
static float *d_b = nullptr;
static float *d_c = nullptr;

static float elapsed_ms(
    const std::chrono::high_resolution_clock::time_point &start,
    const std::chrono::high_resolution_clock::time_point &end) {
  return std::chrono::duration<float, std::milli>(
             end - start)
      .count();
}

void initialize(
    const BenchmarkArgs &benchmark_args,
    const KernelArgs &kernel_args) {
  threads = benchmark_args.thread_count;

  auto it = kernel_args.values.find("size");

  if (it == kernel_args.values.end())
    throw std::runtime_error("Missing --size");

  size = std::stoull(it->second);

  device = omp_get_default_device();

  h_a = new float[size];
  h_b = new float[size];
  h_c = new float[size];

  for (std::size_t i = 0; i < size; ++i) {
    h_a[i] = 1.0f;
    h_b[i] = 2.0f;
    h_c[i] = 0.0f;
  }
}

void run_warmup() {
  const std::size_t bytes = size * sizeof(float);

  d_a = static_cast<float *>(
      omp_target_alloc(bytes, device));

  d_b = static_cast<float *>(
      omp_target_alloc(bytes, device));

  d_c = static_cast<float *>(
      omp_target_alloc(bytes, device));

  omp_target_memcpy(
      d_a, h_a,
      bytes,
      0, 0,
      device,
      omp_get_initial_device());

  omp_target_memcpy(
      d_b, h_b,
      bytes,
      0, 0,
      device,
      omp_get_initial_device());

#pragma omp target teams distribute parallel for is_device_ptr(d_a, d_b, d_c) \
    thread_limit(threads)

  for (std::size_t i = 0; i < size; ++i)
    d_c[i] = d_a[i] + d_b[i];

  omp_target_free(d_a, device);
  omp_target_free(d_b, device);
  omp_target_free(d_c, device);
}

void run_sample(BenchmarkResult &result) {
  using clock = std::chrono::high_resolution_clock;

  const std::size_t bytes = size * sizeof(float);

  // auto total_start = clock::now();

  // Device allocation
  auto start = clock::now();

  d_a = static_cast<float *>(
      omp_target_alloc(bytes, device));

  d_b = static_cast<float *>(
      omp_target_alloc(bytes, device));

  d_c = static_cast<float *>(
      omp_target_alloc(bytes, device));

  auto end = clock::now();

  result.alloc_times.push_back(
      elapsed_ms(start, end));

  // Host -> Device
  start = clock::now();

  omp_target_memcpy(
      d_a, h_a,
      bytes,
      0, 0,
      device,
      omp_get_initial_device());

  omp_target_memcpy(
      d_b, h_b,
      bytes,
      0, 0,
      device,
      omp_get_initial_device());

  end = clock::now();

  result.kernel_HtoD.push_back(
      elapsed_ms(start, end));

  // Kernel
  start = clock::now();

#pragma omp target teams distribute parallel for is_device_ptr(d_a, d_b, d_c) \
    thread_limit(threads)

  for (std::size_t i = 0; i < size; ++i)
    d_c[i] = d_a[i] + d_b[i];

  end = clock::now();

  result.kernel_timings.push_back(
      elapsed_ms(start, end));

  // Device -> Host
  start = clock::now();

  omp_target_memcpy(
      h_c, d_c,
      bytes,
      0, 0,
      omp_get_initial_device(),
      device);

  end = clock::now();

  result.kernel_DtoH.push_back(
      elapsed_ms(start, end));

  omp_target_free(d_a, device);
  omp_target_free(d_b, device);
  omp_target_free(d_c, device);

  d_a = nullptr;
  d_b = nullptr;
  d_c = nullptr;

  // auto total_end = clock::now();

  // result.t.push_back(
  //   elapsed_ms(total_start, total_end));
}

bool validate() {
  for (std::size_t i = 0; i < size; ++i) {
    if (h_c[i] != 3.0f)
      return false;
  }

  return true;
}

void cleanup() {
  delete[] h_a;
  delete[] h_b;
  delete[] h_c;
}

const char *kernel_name() {
  return "test_kernel";
}
