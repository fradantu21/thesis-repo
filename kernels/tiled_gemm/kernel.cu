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

__global__ void tiled_gemm(const float *A, const float *B, float *C,
                           std::size_t N) {
  // All block threads participate, including threads with no output element.
  __shared__ float tile_A[256];
  __shared__ float tile_B[256];
  __shared__ float sums[256];
  const int tid = static_cast<int>(threadIdx.x);
  const int thread_stride = static_cast<int>(blockDim.x);
  const std::size_t team_id = blockIdx.x;
  const std::size_t team_stride = gridDim.x;
  const std::size_t tiles_per_side = N / 16 + (N % 16 != 0);
  const std::size_t tile_count = tiles_per_side * tiles_per_side;
  for (std::size_t tile = team_id; tile < tile_count; tile += team_stride) {
    const std::size_t row_base = (tile / tiles_per_side) * 16;
    const std::size_t column_base = (tile % tiles_per_side) * 16;
    for (int element = tid; element < 256; element += thread_stride)
      sums[element] = 0.0f;

    for (std::size_t inner_tile = 0; inner_tile < tiles_per_side; ++inner_tile) {
      const std::size_t inner_base = inner_tile * 16;
      for (int element = tid; element < 256; element += thread_stride) {
        const std::size_t local_row = element / 16;
        const std::size_t local_column = element % 16;
        const std::size_t row = row_base + local_row;
        const std::size_t column = column_base + local_column;
        const std::size_t a_column = inner_base + local_column;
        const std::size_t b_row = inner_base + local_row;
        tile_A[element] = row < N && a_column < N ? A[row * N + a_column] : 0.0f;
        tile_B[element] = b_row < N && column < N ? B[b_row * N + column] : 0.0f;
      }
      __syncthreads();
      for (int element = tid; element < 256; element += thread_stride) {
        const int local_row = element / 16;
        const int local_column = element % 16;
        float sum = sums[element];
        for (int k = 0; k < 16; ++k)
          sum += tile_A[local_row * 16 + k] * tile_B[k * 16 + local_column];
        sums[element] = sum;
      }
      __syncthreads();
    }

    for (int element = tid; element < 256; element += thread_stride) {
      const std::size_t row = row_base + element / 16;
      const std::size_t column = column_base + element % 16;
      if (row < N && column < N)
        C[row * N + column] = sums[element];
    }
    __syncthreads();
  }
}

class TiledGemmCuda : public Kernel {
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

    tiled_gemm<<<blocks, threads>>>(d_A, d_B, d_C, size);
    check_cuda(cudaGetLastError(), "tiled_gemm launch");
    check_cuda(cudaDeviceSynchronize(), "tiled_gemm warmup");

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
    tiled_gemm<<<blocks, threads>>>(d_A, d_B, d_C, size);
    check_cuda(cudaGetLastError(), "tiled_gemm launch");
    check_cuda(cudaDeviceSynchronize(), "tiled_gemm sample");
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

#ifndef TILED_GEMM_NAME
#define TILED_GEMM_NAME "tiled_gemm"
#endif
  const char *name() const override { return TILED_GEMM_NAME; }

  ~TiledGemmCuda() override {
    free_device();
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
  }
};

Kernel *create_kernel() { return new TiledGemmCuda(); }
