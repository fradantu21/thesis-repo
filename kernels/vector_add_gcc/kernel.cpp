// GCC SIMD vector-add variant; matching varied inputs across backends.
#include "kernel_interface.hpp"
#include "parse.hpp"

#include <omp.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

class VectorAddGccOpenMP : public Kernel {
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
    if (size > std::numeric_limits<std::size_t>::max() / sizeof(float))
      throw std::invalid_argument("--size is too large");

    device = omp_get_default_device();
    if (device < 0 || device >= omp_get_num_devices())
      throw std::runtime_error("vector_add_gcc requires an OpenMP target device");
    int on_device = 0;
#pragma omp target device(device) map(from: on_device)
    { on_device = !omp_is_initial_device(); }
    if (!on_device)
      throw std::runtime_error("vector_add_gcc rejects OpenMP host fallback");

    h_a = new float[size];
    h_b = new float[size];
    h_c = new float[size];

    for (std::size_t i = 0; i < size; ++i) {
      // Varied dyadic inputs and their sums are exactly representable in FP32.
      h_a[i] = static_cast<float>(static_cast<int>(i % 257) - 128) / 16.0f;
      h_b[i] = static_cast<float>(static_cast<int>(i % 31) - 15) / 8.0f;
      h_c[i] = std::numeric_limits<float>::quiet_NaN();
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


    float *a = d_a;
    float *b = d_b;
    float *c = d_c;

    const std::size_t n = size;
    const int thread_count = threads;
    const int team_count = blocks;
#pragma omp target teams distribute parallel for simd device(device) is_device_ptr(a, b, c) \
    num_teams(team_count) thread_limit(thread_count)

    for (std::size_t i = 0; i < n; ++i)
      c[i] = a[i] + b[i];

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
#pragma omp target teams distribute parallel for simd device(device) is_device_ptr(a, b, c) \
    num_teams(team_count) thread_limit(thread_count)

    for (std::size_t i = 0; i < n; ++i)
      c[i] = a[i] + b[i];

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
      const double expected = static_cast<double>(h_a[i]) + h_b[i];
      if (!std::isfinite(h_c[i]) || static_cast<double>(h_c[i]) != expected)
        return false;
    }

    return true;
  }

  const char *name() const override {
    return "vector_add_gcc";
  }

  ~VectorAddGccOpenMP() override {
    free_device();

    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
  }
};

Kernel *create_kernel() {
  return new VectorAddGccOpenMP();
}
