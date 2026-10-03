#include "cuda_check.hpp"
#include "kernel_interface.hpp"
#include "parse.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

__global__ void naive_gemm(const float *A, const float *B, float *C,
                           std::size_t size, std::size_t element_count) {
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * gridDim.x;

  for (std::size_t index =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < element_count; index += stride) {
    const std::size_t row = index / size;
    const std::size_t column = index % size;
    float sum = 0.0f;

    for (std::size_t k = 0; k < size; ++k)
      sum += A[row * size + k] * B[k * size + column];

    C[index] = sum;
  }
}

class NaiveGemmCuda : public Kernel {
private:
  std::size_t size = 0;
  std::size_t element_count = 0;
  int threads = 0;
  int blocks = 0;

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
      cudaFree(d_A);
    if (d_B)
      cudaFree(d_B);
    if (d_C)
      cudaFree(d_C);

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

    check_cuda(cudaMalloc(&d_A, bytes), "cudaMalloc(A)");
    check_cuda(cudaMalloc(&d_B, bytes), "cudaMalloc(B)");
    check_cuda(cudaMalloc(&d_C, bytes), "cudaMalloc(C)");

    check_cuda(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy(A, host-to-device)");
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(A host-to-device)");
    check_cuda(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy(B, host-to-device)");
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(B host-to-device)");

    naive_gemm<<<blocks, threads>>>(d_A, d_B, d_C, size, element_count);
    check_cuda(cudaGetLastError(), "naive_gemm launch");
    check_cuda(cudaDeviceSynchronize(), "naive_gemm warmup");

    free_device();
  }

  void run_sample(BenchmarkResult &result) override {
    using clock = std::chrono::high_resolution_clock;
    const std::size_t bytes = element_count * sizeof(float);

    auto start = clock::now();
    check_cuda(cudaMalloc(&d_A, bytes), "cudaMalloc(A)");
    check_cuda(cudaMalloc(&d_B, bytes), "cudaMalloc(B)");
    check_cuda(cudaMalloc(&d_C, bytes), "cudaMalloc(C)");
    auto end = clock::now();
    result.alloc_times.push_back(elapsed_ms(start, end));

    start = clock::now();
    check_cuda(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy(A, host-to-device)");
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(A host-to-device)");
    check_cuda(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy(B, host-to-device)");
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(B host-to-device)");
    end = clock::now();
    result.kernel_HtoD.push_back(elapsed_ms(start, end));

    start = clock::now();
    naive_gemm<<<blocks, threads>>>(d_A, d_B, d_C, size, element_count);
    check_cuda(cudaGetLastError(), "naive_gemm launch");
    check_cuda(cudaDeviceSynchronize(), "naive_gemm sample");
    end = clock::now();
    result.kernel_timings.push_back(elapsed_ms(start, end));

    start = clock::now();
    check_cuda(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost),
               "cudaMemcpy(C, device-to-host)");
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(C device-to-host)");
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

#ifndef NAIVE_GEMM_NAME
#define NAIVE_GEMM_NAME "naive_gemm"
#endif
  const char *name() const override { return NAIVE_GEMM_NAME; }

  ~NaiveGemmCuda() override {
    free_device();
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
  }
};

Kernel *create_kernel() { return new NaiveGemmCuda(); }
