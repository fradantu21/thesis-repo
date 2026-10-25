#include "cuda_check.hpp"
#include "kernel_interface.hpp"
#include "parse.hpp"

#include <chrono>
#include <cmath>
#include <limits>
#include <cstddef>
#include <stdexcept>

class TransferKernelPinnedCuda : public Kernel {
private:
  std::size_t size = 0;
  float *h_data = nullptr;
  float *d_data = nullptr;

  static float
  elapsed_ms(const std::chrono::high_resolution_clock::time_point &start,
             const std::chrono::high_resolution_clock::time_point &end) {
    return std::chrono::duration<float, std::milli>(end - start).count();
  }

  void free_device(bool checked = true) {
    const cudaError_t status = d_data ? cudaFree(d_data) : cudaSuccess;
    d_data = nullptr;
    if (checked)
      check_cuda(status, "transfer_kernel_pinned cudaFree(data)");
  }

  void run_round_trip() {
    const std::size_t bytes = size * sizeof(float);
    check_cuda(cudaMalloc(&d_data, bytes), "cudaMalloc(data)");
    check_cuda(cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy(data, host-to-device)");
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(data host-to-device)");
    check_cuda(cudaMemcpy(h_data, d_data, bytes, cudaMemcpyDeviceToHost),
               "cudaMemcpy(data, device-to-host)");
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(data device-to-host)");
    free_device();
  }

public:
  void initialize(const BenchmarkArgs &,
                  const KernelArgs &kernel_args) override {
    const auto it = kernel_args.values.find("size");
    if (it == kernel_args.values.end())
      throw std::invalid_argument("Missing --size");

    size = parse_positive_size(it->second, "--size");
    if (size > std::numeric_limits<std::size_t>::max() / sizeof(float))
      throw std::invalid_argument("--size is too large (counts float elements)");
    // Pin once outside all measured stages, matching the OpenMP host allocator.
    check_cuda(cudaMallocHost(&h_data, size * sizeof(float)),
               "transfer_kernel_pinned cudaMallocHost(data)");
    for (std::size_t i = 0; i < size; ++i)
      h_data[i] = static_cast<float>(static_cast<int>(i % 251) - 125) / 128.0f;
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
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(data host-to-device)");
    end = clock::now();
    result.kernel_HtoD.push_back(elapsed_ms(start, end));

    result.kernel_timings.push_back(0.0f);

    start = clock::now();
    check_cuda(cudaMemcpy(h_data, d_data, bytes, cudaMemcpyDeviceToHost),
               "cudaMemcpy(data, device-to-host)");
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(data device-to-host)");
    end = clock::now();
    result.kernel_DtoH.push_back(elapsed_ms(start, end));

    free_device();
  }

  bool validate() override {
    for (std::size_t i = 0; i < size; ++i) {
      const float expected =
          static_cast<float>(static_cast<int>(i % 251) - 125) / 128.0f;
      if (!std::isfinite(h_data[i]) || h_data[i] != expected)
        return false;
    }
    return true;
  }

  const char *name() const override { return "transfer_kernel_pinned"; }

  ~TransferKernelPinnedCuda() override {
    // Cleanup after partial initialization must not throw.
    free_device(false);
    if (h_data)
      cudaFreeHost(h_data);
  }
};

Kernel *create_kernel() { return new TransferKernelPinnedCuda(); }
