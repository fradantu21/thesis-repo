#include "kernel_interface.hpp"
#include "parse.hpp"

#include <omp.h>

#include <chrono>
#include <cstddef>
#include <stdexcept>

class TestKernelOpenMP : public Kernel {
private:
  std::size_t size = 0;
  int threads = 0;
  int blocks = 0;
  int device = 0;

  float *h_a = nullptr;
  float *h_b = nullptr;
  float *h_c = nullptr;

  float *d_a = nullptr;
  float *d_b = nullptr;
  float *d_c = nullptr;

  static float elapsed_ms(
      const std::chrono::high_resolution_clock::time_point &start,
      const std::chrono::high_resolution_clock::time_point &end) {
    return std::chrono::duration<float, std::milli>(
               end - start)
        .count();
  }

  void free_device() {
    if (d_a)
      omp_target_free(d_a, device);
    if (d_b)
      omp_target_free(d_b, device);
    if (d_c)
      omp_target_free(d_c, device);

    d_a = nullptr;
    d_b = nullptr;
    d_c = nullptr;
  }

public:
  void initialize(
      const BenchmarkArgs &benchmark_args,
      const KernelArgs &kernel_args) override {
    threads = benchmark_args.thread_count;
    blocks = benchmark_args.block_count;

    auto it = kernel_args.values.find("size");

    if (it == kernel_args.values.end())
      throw std::invalid_argument("Missing --size");

    size = parse_positive_size(it->second, "--size");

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

  void run_warmup() override {
    const std::size_t bytes =
        size * sizeof(float);

    d_a = static_cast<float *>(
        omp_target_alloc(bytes, device));

    d_b = static_cast<float *>(
        omp_target_alloc(bytes, device));

    d_c = static_cast<float *>(
        omp_target_alloc(bytes, device));
    if (!d_a || !d_b || !d_c)
      throw std::bad_alloc();

    if (omp_target_memcpy(
        d_a, h_a,
        bytes,
        0, 0,
        device,
        omp_get_initial_device()) != 0)
      throw std::runtime_error("OpenMP host-to-device copy for a failed");

    if (omp_target_memcpy(
        d_b, h_b,
        bytes,
        0, 0,
        device,
        omp_get_initial_device()) != 0)
      throw std::runtime_error("OpenMP host-to-device copy for b failed");

    // #pragma omp target teams distribute parallel for is_device_ptr(d_a, d_b, d_c) \

    float *a = d_a;
    float *b = d_b;
    float *c = d_c;

    const std::size_t n = size;
    const int thread_count = threads;
    const int team_count = blocks;
    int ran_on_initial_device = 0;
#pragma omp target teams distribute parallel for is_device_ptr(a, b, c) \
    map(from: ran_on_initial_device) num_teams(team_count) \
    thread_limit(thread_count)

    for (std::size_t i = 0; i < n; ++i) {
      if (i == 0)
        ran_on_initial_device = omp_is_initial_device();
      c[i] = a[i] + b[i];
    }

    if (BENCH_REQUIRE_GPU && ran_on_initial_device)
      throw std::runtime_error("OpenMP target region fell back to the host");

    free_device();
  }

  void run_sample(BenchmarkResult &result) override {

    using clock = std::chrono::high_resolution_clock;
    const std::size_t bytes = size * sizeof(float);

    // Allocation
    auto start = clock::now();
    d_a = static_cast<float *>(omp_target_alloc(bytes, device));
    d_b = static_cast<float *>(omp_target_alloc(bytes, device));
    d_c = static_cast<float *>(omp_target_alloc(bytes, device));
    if (!d_a || !d_b || !d_c)
      throw std::bad_alloc();

    auto end = clock::now();

    result.alloc_times.push_back(
        elapsed_ms(start, end));

    // Host -> Device
    start = clock::now();

    if (omp_target_memcpy(
        d_a, h_a,
        bytes,
        0, 0,
        device,
        omp_get_initial_device()) != 0)
      throw std::runtime_error("OpenMP host-to-device copy for a failed");

    if (omp_target_memcpy(
        d_b, h_b,
        bytes,
        0, 0,
        device,
        omp_get_initial_device()) != 0)
      throw std::runtime_error("OpenMP host-to-device copy for b failed");

    end = clock::now();

    result.kernel_HtoD.push_back(
        elapsed_ms(start, end));

    // Kernel
    start = clock::now();

    float *a = d_a;
    float *b = d_b;
    float *c = d_c;

    const std::size_t n = size;
    const int thread_count = threads;
    const int team_count = blocks;
    int ran_on_initial_device = 0;
#pragma omp target teams distribute parallel for is_device_ptr(a, b, c) \
    map(from: ran_on_initial_device) num_teams(team_count) \
    thread_limit(thread_count)

    for (std::size_t i = 0; i < n; ++i) {
      if (i == 0)
        ran_on_initial_device = omp_is_initial_device();
      c[i] = a[i] + b[i];
    }

    if (BENCH_REQUIRE_GPU && ran_on_initial_device)
      throw std::runtime_error("OpenMP target region fell back to the host");

    end = clock::now();

    result.kernel_timings.push_back(
        elapsed_ms(start, end));

    // Device -> Host
    start = clock::now();

    if (omp_target_memcpy(
        h_c, d_c,
        bytes,
        0, 0,
        omp_get_initial_device(),
        device) != 0)
      throw std::runtime_error("OpenMP device-to-host copy for c failed");

    end = clock::now();

    result.kernel_DtoH.push_back(
        elapsed_ms(start, end));

    free_device();
  }

  bool validate() override {
    for (std::size_t i = 0; i < size; ++i) {
      if (h_c[i] != 3.0f)
        return false;
    }

    return true;
  }

  const char *name() const override {
    return "test_kernel";
  }

  ~TestKernelOpenMP() override {
    free_device();

    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
  }
};

Kernel *create_kernel() {
  return new TestKernelOpenMP();
}
