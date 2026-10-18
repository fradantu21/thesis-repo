// GCC SIMD vector-add variant; matching varied inputs across backends.
#include "cuda_check.hpp"
#include "kernel_interface.hpp"
#include "parse.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

__global__ void vector_add_gcc(const float *a, const float *b, float *c,
                           std::size_t n) {
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                       threadIdx.x;
       i < n; i += stride)
    c[i] = a[i] + b[i];
}

class VectorAddGccCuda : public Kernel {
private:
  std::size_t size = 0;
  int threads = 0;
  int blocks = 0;

  float *h_a = nullptr;
  float *h_b = nullptr;
  float *h_c = nullptr;

  float *d_a = nullptr;
  float *d_b = nullptr;
  float *d_c = nullptr;

  static float
  elapsed_ms(const std::chrono::high_resolution_clock::time_point &start,
             const std::chrono::high_resolution_clock::time_point &end) {
    return std::chrono::duration<float, std::milli>(end - start).count();
  }

  void free_device(bool checked = true) {
    const cudaError_t status_a = d_a ? cudaFree(d_a) : cudaSuccess;
    const cudaError_t status_b = d_b ? cudaFree(d_b) : cudaSuccess;
    const cudaError_t status_c = d_c ? cudaFree(d_c) : cudaSuccess;
    d_a = nullptr;
    d_b = nullptr;
    d_c = nullptr;
    if (checked) {
      check_cuda(status_a, "vector_add_gcc cudaFree(a)");
      check_cuda(status_b, "vector_add_gcc cudaFree(b)");
      check_cuda(status_c, "vector_add_gcc cudaFree(c)");
    }
  }

public:
  void initialize(const BenchmarkArgs &benchmark_args,
                  const KernelArgs &kernel_args) override {

    threads = benchmark_args.thread_count;
    blocks = benchmark_args.block_count;

    auto it = kernel_args.values.find("size");

    if (it == kernel_args.values.end())
      throw std::invalid_argument("Missing --size");

    size = parse_positive_size(it->second, "--size");
    if (size > std::numeric_limits<std::size_t>::max() / sizeof(float))
      throw std::invalid_argument("--size is too large");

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
    const std::size_t bytes = size * sizeof(float);

    check_cuda(cudaMalloc(&d_a, bytes), "cudaMalloc(a)");
    check_cuda(cudaMalloc(&d_b, bytes), "cudaMalloc(b)");
    check_cuda(cudaMalloc(&d_c, bytes), "cudaMalloc(c)");

    check_cuda(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy(a, host-to-device)");
    check_cuda(cudaDeviceSynchronize(), "vector_add_gcc warmup a-copy completion");

    check_cuda(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy(b, host-to-device)");
    check_cuda(cudaDeviceSynchronize(), "vector_add_gcc warmup b-copy completion");

    vector_add_gcc<<<blocks, threads>>>(d_a, d_b, d_c, size);
    check_cuda(cudaGetLastError(), "vector_add_gcc launch");
    check_cuda(cudaDeviceSynchronize(), "vector_add_gcc warmup");

    free_device();
  }

  void run_sample(BenchmarkResult &result) override {
    using clock = std::chrono::high_resolution_clock;

    const std::size_t bytes = size * sizeof(float);

    // Allocation
    auto start = clock::now();

    check_cuda(cudaMalloc(&d_a, bytes), "cudaMalloc(a)");
    check_cuda(cudaMalloc(&d_b, bytes), "cudaMalloc(b)");
    check_cuda(cudaMalloc(&d_c, bytes), "cudaMalloc(c)");

    auto end = clock::now();

    result.alloc_times.push_back(elapsed_ms(start, end));

    // Host -> Device
    start = clock::now();

    check_cuda(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy(a, host-to-device)");
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(a host-to-device)");
    check_cuda(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy(b, host-to-device)");
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(b host-to-device)");

    end = clock::now();

    result.kernel_HtoD.push_back(elapsed_ms(start, end));

    // Kernel
    start = clock::now();

    vector_add_gcc<<<blocks, threads>>>(d_a, d_b, d_c, size);
    check_cuda(cudaGetLastError(), "vector_add_gcc launch");
    check_cuda(cudaDeviceSynchronize(), "vector_add_gcc sample");

    end = clock::now();

    result.kernel_timings.push_back(elapsed_ms(start, end));

    // Device -> Host
    start = clock::now();

    check_cuda(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost),
               "cudaMemcpy(c, device-to-host)");
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(c device-to-host)");

    end = clock::now();

    result.kernel_DtoH.push_back(elapsed_ms(start, end));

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

  const char *name() const override { return "vector_add_gcc"; }

  ~VectorAddGccCuda() override {
    free_device(false);

    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
  }
};

Kernel *create_kernel() { return new VectorAddGccCuda(); }
