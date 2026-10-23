#include "kernel_interface.hpp"
#include "parse.hpp"

#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>

// CPU reference uses i-k-j order so the innermost loop traverses B and C rows.
class NaiveGemmCPU : public Kernel {
private:
  std::size_t size = 0;
  std::size_t element_count = 0;
  int threads = 0;
  float *h_A = nullptr;
  float *h_B = nullptr;
  std::unique_ptr<float[]> h_C;

  void execute(BenchmarkResult *result) {
    using clock = std::chrono::high_resolution_clock;
    h_C.reset();
    const auto allocation_start = clock::now();
    h_C.reset(new float[element_count]);
    const auto allocation_end = clock::now();
    // Start every multiplication from zero, outside the timed multiplication.
    // Explicit initialization also keeps its cost outside allocation_ms.
    float *C = h_C.get();
    const std::size_t N = size;
    const int workers = threads;
#pragma omp parallel for num_threads(workers)
    for (std::size_t i = 0; i < N; ++i) {
#pragma omp simd
      for (std::size_t j = 0; j < N; ++j)
        C[i * N + j] = 0.0f;
    }
    const float *A = h_A;
    const float *B = h_B;
    const auto start = clock::now();
#pragma omp parallel for num_threads(workers)
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t k = 0; k < N; ++k) {
        const float a = A[i * N + k];
#pragma omp simd
        for (std::size_t j = 0; j < N; ++j)
          C[i * N + j] += a * B[k * N + j];
      }
    }
    const auto end = clock::now();
    if (result) {
      result->alloc_times.push_back(
          std::chrono::duration<float, std::milli>(allocation_end - allocation_start).count());
      result->kernel_timings.push_back(
          std::chrono::duration<float, std::milli>(end - start).count());
      result->kernel_HtoD.push_back(0.0f);
      result->kernel_DtoH.push_back(0.0f);
    }
  }

public:
  void initialize(const BenchmarkArgs &benchmark_args,
                  const KernelArgs &kernel_args) override {
    threads = benchmark_args.thread_count;
    if (benchmark_args.block_count != 1)
      throw std::invalid_argument("CPU naive_gemm requires --blocks 1");
    if (threads <= 0)
      throw std::invalid_argument("CPU worker count must be positive");
    // Check the actual team outside measurement, including direct executable runs.
    omp_set_dynamic(0);
    const int requested_workers = threads;
    int actual_workers = 0;
#pragma omp parallel num_threads(requested_workers) shared(actual_workers)
    {
#pragma omp single
      actual_workers = omp_get_num_threads();
    }
    if (actual_workers != requested_workers)
      throw std::runtime_error("OpenMP created fewer CPU workers than requested; check runtime thread limits");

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

    h_A = new float[element_count];
    h_B = new float[element_count];

    for (std::size_t i = 0; i < element_count; ++i) {
      const std::size_t row = i / size;
      const std::size_t column = i % size;
      h_A[i] = static_cast<float>((row % 7 + 1) * (column % 5 + 1)) / 16.0f;
      h_B[i] = static_cast<float>((row % 11 + 1) * (column % 13 + 1)) / 16.0f;
    }
  }

  void run_warmup() override { execute(nullptr); }
  void run_sample(BenchmarkResult &result) override { execute(&result); }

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

  const char *name() const override { return "naive_gemm"; }

  ~NaiveGemmCPU() override {
    delete[] h_A;
    delete[] h_B;
  }
};

Kernel *create_kernel() { return new NaiveGemmCPU(); }
