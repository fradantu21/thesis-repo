#include "kernel_interface.hpp"
#include "parse.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

class RegisterGemmOpenMP : public Kernel {
private:
  std::size_t size = 0;
  std::size_t element_count = 0;
  int threads = 0;
  int blocks = 0;
  int device = 0;

  float *h_A = nullptr;
  float *h_B = nullptr;
  float *h_C = nullptr;

  float *d_A = nullptr;
  float *d_B = nullptr;
  float *d_C = nullptr;

  static float
  elapsed_ms(const std::chrono::high_resolution_clock::time_point &start,
             const std::chrono::high_resolution_clock::time_point &end) {
    return std::chrono::duration<float, std::milli>(end - start).count();
  }

  void free_device() {
    if (d_A)
      omp_target_free(d_A, device);
    if (d_B)
      omp_target_free(d_B, device);
    if (d_C)
      omp_target_free(d_C, device);

    d_A = nullptr;
    d_B = nullptr;
    d_C = nullptr;
  }

public:
  void initialize(const BenchmarkArgs &benchmark_args,
                  const KernelArgs &kernel_args) override {
    threads = benchmark_args.thread_count;
    blocks = benchmark_args.block_count;

    const auto it = kernel_args.values.find("size");
    if (it == kernel_args.values.end())
      throw std::invalid_argument("Missing --size");

    size = parse_positive_size(it->second, "--size");
    if (size > std::numeric_limits<std::size_t>::max() / size)
      throw std::invalid_argument("--size is too large");

    element_count = size * size;
    if (element_count >
        std::numeric_limits<std::size_t>::max() / sizeof(float))
      throw std::invalid_argument("--size is too large");

    device = omp_get_default_device();
    // Check placement outside timed work, without calls in the SIMD loop.
    int ran_on_device = 0;
#pragma omp target device(device) map(from: ran_on_device)
    {
      ran_on_device = !omp_is_initial_device();
    }
    if (!ran_on_device)
      throw std::runtime_error("register_gemm requires device offload; host fallback rejected");

    h_A = new float[element_count];
    h_B = new float[element_count];
    h_C = new float[element_count];

    for (std::size_t i = 0; i < element_count; ++i) {
      const std::size_t row = i / size;
      const std::size_t column = i % size;
      h_A[i] = static_cast<float>((row % 7 + 1) * (column % 5 + 1)) / 16.0f;
      h_B[i] = static_cast<float>((row % 11 + 1) * (column % 13 + 1)) / 16.0f;
      h_C[i] = std::numeric_limits<float>::quiet_NaN();
    }
  }

  void run_warmup() override {
    const std::size_t bytes = element_count * sizeof(float);

    d_A = static_cast<float *>(omp_target_alloc(bytes, device));
    d_B = static_cast<float *>(omp_target_alloc(bytes, device));
    d_C = static_cast<float *>(omp_target_alloc(bytes, device));
    if (!d_A || !d_B || !d_C)
      throw std::bad_alloc();

    if (omp_target_memcpy(d_A, h_A, bytes, 0, 0, device,
                          omp_get_initial_device()) != 0)
      throw std::runtime_error("OpenMP host-to-device copy for A failed");
    if (omp_target_memcpy(d_B, h_B, bytes, 0, 0, device,
                          omp_get_initial_device()) != 0)
      throw std::runtime_error("OpenMP host-to-device copy for B failed");

    float *A = d_A;
    float *B = d_B;
    float *C = d_C;
    const std::size_t N = size;
    const std::size_t column_pairs = N / 2 + (N % 2 != 0);
    const std::size_t count = N * column_pairs;
    const int thread_count = threads;
    const int team_count = blocks;
#pragma omp target teams distribute parallel for simd is_device_ptr(A, B, C) \
    num_teams(team_count) thread_limit(thread_count) device(device)
    for (std::size_t index = 0; index < count; ++index) {
      const std::size_t row = index / column_pairs;
      const std::size_t column = (index % column_pairs) * 2;
      const bool has_second = column + 1 < N;
      float sum0 = 0.0f;
      float sum1 = 0.0f;
      for (std::size_t k = 0; k < N; ++k) {
        const float a = A[row * N + k];
        sum0 += a * B[k * N + column];
        if (has_second)
          sum1 += a * B[k * N + column + 1];
      }
      C[row * N + column] = sum0;
      if (has_second)
        C[row * N + column + 1] = sum1;
    }

    free_device();
  }

  void run_sample(BenchmarkResult &result) override {
    using clock = std::chrono::high_resolution_clock;
    const std::size_t bytes = element_count * sizeof(float);

    auto start = clock::now();
    d_A = static_cast<float *>(omp_target_alloc(bytes, device));
    d_B = static_cast<float *>(omp_target_alloc(bytes, device));
    d_C = static_cast<float *>(omp_target_alloc(bytes, device));
    if (!d_A || !d_B || !d_C)
      throw std::bad_alloc();
    auto end = clock::now();
    result.alloc_times.push_back(elapsed_ms(start, end));

    start = clock::now();
    if (omp_target_memcpy(d_A, h_A, bytes, 0, 0, device,
                          omp_get_initial_device()) != 0)
      throw std::runtime_error("OpenMP host-to-device copy for A failed");
    if (omp_target_memcpy(d_B, h_B, bytes, 0, 0, device,
                          omp_get_initial_device()) != 0)
      throw std::runtime_error("OpenMP host-to-device copy for B failed");
    end = clock::now();
    result.kernel_HtoD.push_back(elapsed_ms(start, end));

    float *A = d_A;
    float *B = d_B;
    float *C = d_C;
    const std::size_t N = size;
    const std::size_t column_pairs = N / 2 + (N % 2 != 0);
    const std::size_t count = N * column_pairs;
    const int thread_count = threads;
    const int team_count = blocks;

    start = clock::now();
#pragma omp target teams distribute parallel for simd             \
    is_device_ptr(A, B, C)                                   \
    num_teams(team_count) thread_limit(thread_count) device(device)
    for (std::size_t index = 0; index < count; ++index) {
      const std::size_t row = index / column_pairs;
      const std::size_t column = (index % column_pairs) * 2;
      const bool has_second = column + 1 < N;
      float sum0 = 0.0f;
      float sum1 = 0.0f;
      for (std::size_t k = 0; k < N; ++k) {
        const float a = A[row * N + k];
        sum0 += a * B[k * N + column];
        if (has_second)
          sum1 += a * B[k * N + column + 1];
      }
      C[row * N + column] = sum0;
      if (has_second)
        C[row * N + column + 1] = sum1;
    }
    end = clock::now();
    result.kernel_timings.push_back(elapsed_ms(start, end));

    start = clock::now();
    if (omp_target_memcpy(h_C, d_C, bytes, 0, 0,
                          omp_get_initial_device(), device) != 0)
      throw std::runtime_error("OpenMP device-to-host copy for C failed");
    end = clock::now();
    result.kernel_DtoH.push_back(elapsed_ms(start, end));

    free_device();
  }

  bool validate() override {
    // These input patterns factor into row/column terms and a shared inner sum.
    double inner_sum = 0.0;
    for (std::size_t k = 0; k < size; ++k)
      inner_sum += static_cast<double>((k % 5 + 1) * (k % 11 + 1));

    for (std::size_t i = 0; i < element_count; ++i) {
      const std::size_t row = i / size;
      const std::size_t column = i % size;
      const double expected =
          static_cast<double>((row % 7 + 1) * (column % 13 + 1)) * inner_sum / 256.0;
      const double actual = h_C[i];
      const double tolerance = 1e-5 * std::max(1.0, std::abs(expected));
      if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
        return false;
    }
    return true;
  }

  const char *name() const override { return "register_gemm"; }

  ~RegisterGemmOpenMP() override {
    free_device();
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
  }
};

Kernel *create_kernel() { return new RegisterGemmOpenMP(); }
