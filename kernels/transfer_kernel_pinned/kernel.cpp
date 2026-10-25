#include "kernel_interface.hpp"
#include "parse.hpp"

#include <omp.h>

#include <chrono>
#include <cmath>
#include <limits>
#include <cstddef>
#include <stdexcept>

class TransferKernelPinnedOpenMP : public Kernel {
private:
  std::size_t size = 0;
  int device = 0;
  float *h_data = nullptr;
  float *d_data = nullptr;
  omp_allocator_handle_t host_allocator = omp_null_allocator;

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
    if (device < 0 || device >= omp_get_num_devices())
      throw std::runtime_error("transfer_kernel_pinned requires an OpenMP target device");

    // Host page locking is requested through the OpenMP allocator itself.
    // A null fallback forbids substituting an ordinary host allocator.
    omp_alloctrait_t traits[] = {
        {omp_atk_pinned, omp_atv_true},
        {omp_atk_fallback, omp_atv_null_fb},
    };
    host_allocator = omp_init_allocator(omp_default_mem_space, 2, traits);
    if (host_allocator == omp_null_allocator)
      throw std::runtime_error("OpenMP pinned host allocator is unsupported");
    h_data = static_cast<float *>(omp_alloc(size * sizeof(float), host_allocator));
    if (!h_data)
      throw std::runtime_error(
          "OpenMP pinned host allocation failed: pinning unsupported, insufficient "
          "capacity, or locked-memory limit; no ordinary-memory fallback is used");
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
    // All elements must survive the transfer round trip exactly.
    for (std::size_t i = 0; i < size; ++i) {
      const float expected =
          static_cast<float>(static_cast<int>(i % 251) - 125) / 128.0f;
      if (!std::isfinite(h_data[i]) || h_data[i] != expected)
        return false;
    }
    return true;
  }

  const char *name() const override { return "transfer_kernel_pinned"; }

  ~TransferKernelPinnedOpenMP() override {
    free_device();
    if (h_data)
      omp_free(h_data, host_allocator);
    if (host_allocator != omp_null_allocator)
      omp_destroy_allocator(host_allocator);
  }
};

Kernel *create_kernel() { return new TransferKernelPinnedOpenMP(); }
