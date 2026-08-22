#include "kernel_interface.hpp"
#include "parse.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace {
void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
}
} // namespace

class TransferKernelCuda : public Kernel {
private:
  std::size_t size = 0;
  float *h_data = nullptr;
  float *d_data = nullptr;

  static float
  elapsed_ms(const std::chrono::high_resolution_clock::time_point &start,
             const std::chrono::high_resolution_clock::time_point &end) {
    return std::chrono::duration<float, std::milli>(end - start).count();
  }

  void free_device() {
    if (d_data)
      cudaFree(d_data);
    d_data = nullptr;
  }

  void run_round_trip() {
    const std::size_t bytes = size * sizeof(float);
    check_cuda(cudaMalloc(&d_data, bytes), "cudaMalloc(data)");
    check_cuda(cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy(data, host-to-device)");
    check_cuda(cudaMemcpy(h_data, d_data, bytes, cudaMemcpyDeviceToHost),
               "cudaMemcpy(data, device-to-host)");
    free_device();
  }

public:
  void initialize(const BenchmarkArgs &,
                  const KernelArgs &kernel_args) override {
    const auto it = kernel_args.values.find("size");
    if (it == kernel_args.values.end())
      throw std::invalid_argument("Missing --size");

    size = parse_positive_size(it->second, "--size");
    h_data = new float[size];
    for (std::size_t i = 0; i < size; ++i)
      h_data[i] = 1.0f;
  }

  void run_warmup() override { run_round_trip(); }

  void run_sample(BenchmarkResult &result) override {
    using clock = std::chrono::high_resolution_clock;
    const std::size_t bytes = size * sizeof(float);

    auto start = clock::now();
    check_cuda(cudaMalloc(&d_data, bytes), "cudaMalloc(data)");
    auto end = clock::now();
    result.alloc_times.push_back(elapsed_ms(start, end));

    start = clock::now();
    check_cuda(cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy(data, host-to-device)");
    end = clock::now();
    result.kernel_HtoD.push_back(elapsed_ms(start, end));

    result.kernel_timings.push_back(0.0f);

    start = clock::now();
    check_cuda(cudaMemcpy(h_data, d_data, bytes, cudaMemcpyDeviceToHost),
               "cudaMemcpy(data, device-to-host)");
    end = clock::now();
    result.kernel_DtoH.push_back(elapsed_ms(start, end));

    free_device();
  }

  bool validate() override {
    for (std::size_t i = 0; i < size; ++i) {
      if (h_data[i] != 1.0f)
        return false;
    }
    return true;
  }

  const char *name() const override { return "transfer_kernel"; }

  ~TransferKernelCuda() override {
    free_device();
    delete[] h_data;
  }
};

Kernel *create_kernel() { return new TransferKernelCuda(); }
