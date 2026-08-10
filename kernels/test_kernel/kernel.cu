#include "kernel_interface.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <string>

static std::size_t size;
static int threads;

static float *h_a = nullptr;
static float *h_b = nullptr;
static float *h_c = nullptr;

static float *d_a = nullptr;
static float *d_b = nullptr;
static float *d_c = nullptr;

__global__ void vector_add(const float *a, const float *b, float *c,
                           std::size_t n) {
  std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i < n)
    c[i] = a[i] + b[i];
}

static float
elapsed_ms(const std::chrono::high_resolution_clock::time_point &start,
           const std::chrono::high_resolution_clock::time_point &end) {
  return std::chrono::duration<float, std::milli>(end - start).count();
}

void initialize(const BenchmarkArgs &benchmark_args,
                const KernelArgs &kernel_args) {
  threads = benchmark_args.thread_count;

  auto it = kernel_args.values.find("size");

  if (it == kernel_args.values.end())
    throw std::runtime_error("Missing --size");

  size = std::stoull(it->second);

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

  cudaMalloc(&d_a, bytes);
  cudaMalloc(&d_b, bytes);
  cudaMalloc(&d_c, bytes);

  cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

  const int blocks = (size + threads - 1) / threads;

  vector_add<<<blocks, threads>>>(d_a, d_b, d_c, size);

  cudaDeviceSynchronize();

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
}

void run_sample(BenchmarkResult &result) {
  using clock = std::chrono::high_resolution_clock;

  const std::size_t bytes = size * sizeof(float);

  // auto total_start = clock::now();

  // Device allocation
  auto start = clock::now();

  cudaMalloc(&d_a, bytes);
  cudaMalloc(&d_b, bytes);
  cudaMalloc(&d_c, bytes);

  auto end = clock::now();

  result.alloc_times.push_back(elapsed_ms(start, end));

  // Host -> Device
  start = clock::now();

  cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

  end = clock::now();

  result.kernel_HtoD.push_back(elapsed_ms(start, end));

  // Kernel
  const int blocks = (size + threads - 1) / threads;

  start = clock::now();

  vector_add<<<blocks, threads>>>(d_a, d_b, d_c, size);

  cudaDeviceSynchronize();

  end = clock::now();

  result.kernel_timings.push_back(elapsed_ms(start, end));

  // Device -> Host
  start = clock::now();

  cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);

  end = clock::now();

  result.kernel_DtoH.push_back(elapsed_ms(start, end));

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);

  d_a = nullptr;
  d_b = nullptr;
  d_c = nullptr;

  // auto total_end = clock::now();

  // result.total_ms.push_back(elapsed_ms(total_start, total_end));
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

const char *kernel_name() { return "test_kernel"; }
