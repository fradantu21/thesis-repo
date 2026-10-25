#include "kernel_interface.hpp"
#include "parse.hpp"

#include <omp.h>

#include <chrono>
#include <cmath>
#include <limits>
#include <cstddef>
#include <stdexcept>

class TransferKernelOpenMP : public Kernel {
private:
  std::size_t size = 0;
  int device = 0;
  float *h_data = nullptr;
  float *d_data = nullptr;

  static float
  elapsed_ms(const std::chrono::high_resolution_clock::time_point &start,
             const std::chrono::high_resolution_clock::time_point &end) {
    return std::chrono::duration<float, std::milli>(end - start).count();
  }

  void allocate_device(std::size_t bytes) {
    d_data = static_cast<float *>(omp_target_alloc(bytes, device));
    if (!d_data)
      throw std::bad_alloc();
  }

  void copy_to_device(std::size_t bytes) {
    if (omp_target_memcpy(d_data, h_data, bytes, 0, 0, device,
                          omp_get_initial_device()) != 0)
      throw std::runtime_error("OpenMP host-to-device copy failed");
  }

  void copy_to_host(std::size_t bytes) {
    if (omp_target_memcpy(h_data, d_data, bytes, 0, 0,
                          omp_get_initial_device(), device) != 0)
      throw std::runtime_error("OpenMP device-to-host copy failed");
  }

  void free_device() {
    if (d_data)
      omp_target_free(d_data, device);
    d_data = nullptr;
  }

  void run_round_trip() {
    const std::size_t bytes = size * sizeof(float);
    allocate_device(bytes);
    copy_to_device(bytes);
    copy_to_host(bytes);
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
    device = omp_get_default_device();
    h_data = new float[size];
    for (std::size_t i = 0; i < size; ++i)
      h_data[i] = static_cast<float>(static_cast<int>(i % 251) - 125) / 128.0f;
  }

  void run_warmup() override { run_round_trip(); }

  void run_sample(BenchmarkResult &result) override {
    using clock = std::chrono::high_resolution_clock;
    const std::size_t bytes = size * sizeof(float);

    auto start = clock::now();
    allocate_device(bytes);
    auto end = clock::now();
    result.alloc_times.push_back(elapsed_ms(start, end));

    start = clock::now();
    copy_to_device(bytes);
    end = clock::now();
    result.kernel_HtoD.push_back(elapsed_ms(start, end));

    result.kernel_timings.push_back(0.0f);

    start = clock::now();
    copy_to_host(bytes);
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

  const char *name() const override { return "transfer_kernel_nvhcp"; }

  ~TransferKernelOpenMP() override {
    free_device();
    delete[] h_data;
  }
};

Kernel *create_kernel() { return new TransferKernelOpenMP(); }
