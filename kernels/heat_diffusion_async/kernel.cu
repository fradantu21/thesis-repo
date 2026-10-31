#include "kernel_interface.hpp"
#include "parse.hpp"
#include "cuda_check.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

// Fixed-step, single-precision heat diffusion inspired by the ENCCS mini-app.
// The grids include a fixed one-cell halo. No image generation is included.
__global__ void heat_step(const float *previous, float *next,
                          std::size_t size, std::size_t pitch,
                          float dx2, float dy2, float alpha_dt) {
  const std::size_t count = size * size;
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t cell = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       cell < count; cell += stride) {
    const std::size_t row = cell / size + 1;
    const std::size_t column = cell % size + 1;
    const std::size_t index = row * pitch + column;
    const float center = previous[index];
    next[index] = center + alpha_dt *
        ((previous[index + pitch] - 2.0f * center + previous[index - pitch]) / dx2 +
         (previous[index + 1] - 2.0f * center + previous[index - 1]) / dy2);
  }
}

class HeatDiffusionAsyncCuda : public Kernel {
private:
  std::size_t size = 0;
  std::size_t steps = 1000;
  std::size_t pitch = 0;
  std::size_t element_count = 0;
  int threads = 0;
  int blocks = 0;
  float *initial = nullptr;
  float *output = nullptr;
  float *d_a = nullptr;
  float *d_b = nullptr;

  static float elapsed_ms(const std::chrono::high_resolution_clock::time_point &start,
                          const std::chrono::high_resolution_clock::time_point &end) {
    return std::chrono::duration<float, std::milli>(end - start).count();
  }

  void free_device(bool checked = true) {
    const cudaError_t status_a = d_a ? cudaFree(d_a) : cudaSuccess;
    const cudaError_t status_b = d_b ? cudaFree(d_b) : cudaSuccess;
    d_a = nullptr;
    d_b = nullptr;
    if (checked) {
      check_cuda(status_a, "heat_diffusion_async cudaFree(a)");
      check_cuda(status_b, "heat_diffusion_async cudaFree(b)");
    }
  }

  float *evolve(float &enqueue_ms) {
    using clock = std::chrono::high_resolution_clock;
    float *previous = d_a;
    float *next = d_b;
    const std::size_t N = size;
    const std::size_t row_pitch = pitch;
    const float alpha = 0.5f;
    const float dx2 = 0.01f * 0.01f;
    const float dy2 = dx2;
    const float dt = dx2 * dy2 / (2.0f * alpha * (dx2 + dy2));
    const float alpha_dt = alpha * dt;
    const auto enqueue_start = clock::now();
    for (std::size_t step = 0; step < steps; ++step) {
      // The default stream executes these dependent steps in submission order.
      heat_step<<<blocks, threads>>>(previous, next, N, row_pitch, dx2, dy2, alpha_dt);
      check_cuda(cudaGetLastError(), "heat_diffusion_async step launch");
      // Fields stay on the GPU; only their pointer roles change on the host.
      std::swap(previous, next);
    }
    enqueue_ms = elapsed_ms(enqueue_start, clock::now());
    check_cuda(cudaDeviceSynchronize(), "heat_diffusion_async all steps completion");
    return previous;
  }

  void execute(BenchmarkResult *result) {
    using clock = std::chrono::high_resolution_clock;
    const std::size_t bytes = element_count * sizeof(float);
    auto start = clock::now();
    check_cuda(cudaMalloc(&d_a, bytes), "heat_diffusion_async cudaMalloc(a)");
    check_cuda(cudaMalloc(&d_b, bytes), "heat_diffusion_async cudaMalloc(b)");
    auto end = clock::now();
    if (result) result->alloc_times.push_back(elapsed_ms(start, end));
    start = clock::now();
    check_cuda(cudaMemcpy(d_a, initial, bytes, cudaMemcpyHostToDevice),
               "heat_diffusion_async copy initial to a");
    check_cuda(cudaDeviceSynchronize(), "heat_diffusion_async initial-to-a completion");
    check_cuda(cudaMemcpy(d_b, initial, bytes, cudaMemcpyHostToDevice),
               "heat_diffusion_async copy initial to b");
    check_cuda(cudaDeviceSynchronize(), "heat_diffusion_async initial-to-b completion");
    end = clock::now();
    if (result) result->kernel_HtoD.push_back(elapsed_ms(start, end));

    start = clock::now();
    float enqueue_ms = 0.0f;
    float *final_field = evolve(enqueue_ms);
    end = clock::now();
    if (result) {
      // Submission is part of the complete evolution measured by kernel_ms.
      result->enqueue_times.push_back(enqueue_ms);
      result->kernel_timings.push_back(elapsed_ms(start, end));
    }

    start = clock::now();
    check_cuda(cudaMemcpy(output, final_field, bytes, cudaMemcpyDeviceToHost),
               "heat_diffusion_async final field copy");
    check_cuda(cudaDeviceSynchronize(), "heat_diffusion_async final-field completion");
    end = clock::now();
    if (result) result->kernel_DtoH.push_back(elapsed_ms(start, end));
    free_device();
  }

public:
  void initialize(const BenchmarkArgs &benchmark_args,
                  const KernelArgs &kernel_args) override {
    threads = benchmark_args.thread_count;
    blocks = benchmark_args.block_count;
    const auto size_arg = kernel_args.values.find("size");
    if (size_arg == kernel_args.values.end())
      throw std::invalid_argument("Missing --size");
    size = parse_positive_size(size_arg->second, "--size");
    const auto steps_arg = kernel_args.values.find("steps");
    if (steps_arg != kernel_args.values.end())
      steps = parse_positive_size(steps_arg->second, "--steps");
    if (size > std::numeric_limits<std::size_t>::max() - 2)
      throw std::invalid_argument("--size is too large");
    pitch = size + 2;
    if (pitch > std::numeric_limits<std::size_t>::max() / pitch)
      throw std::invalid_argument("--size is too large");
    element_count = pitch * pitch;
    if (element_count > std::numeric_limits<std::size_t>::max() / sizeof(float))
      throw std::invalid_argument("--size is too large");

    initial = new float[element_count];
    output = new float[element_count];
    // ENCCS-inspired cold disk in a warm field and four fixed boundaries.
    // These side assignments and the radius define this project's initial data.
    const double center = (static_cast<double>(size) + 1.0) / 2.0;
    const double radius = static_cast<double>(size) / 6.0;
    for (std::size_t row = 0; row < pitch; ++row) {
      for (std::size_t column = 0; column < pitch; ++column) {
        double temperature;
        if (row == 0)
          temperature = 85.0;
        else if (row == pitch - 1)
          temperature = 5.0;
        else if (column == 0)
          temperature = 70.0;
        else if (column == pitch - 1)
          temperature = 20.0;
        else {
          const double x = static_cast<double>(row) - center;
          const double y = static_cast<double>(column) - center;
          temperature = x * x + y * y < radius * radius ? 5.0 : 65.0;
        }
        initial[row * pitch + column] = temperature;
        output[row * pitch + column] = std::numeric_limits<float>::quiet_NaN();
      }
    }
  }

  void run_warmup() override { execute(nullptr); }
  void run_sample(BenchmarkResult &result) override { execute(&result); }

  bool validate() override {
    // Independently evolve the full initial field in FP64 on the CPU, outside timing.
    // FP32 evolution is compared with a 1e-4 relative / absolute floor tolerance.
    // Keep the halo fixed and check every output element, including the halo.
    std::vector<double> previous(initial, initial + element_count);
    std::vector<double> next(previous);
    const double alpha = 0.5;
    const double dx2 = 0.01 * 0.01;
    const double dy2 = dx2;
    const double dt = dx2 * dy2 / (2.0 * alpha * (dx2 + dy2));
    for (std::size_t step = 0; step < steps; ++step) {
      for (std::size_t row = 1; row <= size; ++row) {
        for (std::size_t column = 1; column <= size; ++column) {
          const std::size_t index = row * pitch + column;
          const double center = previous[index];
          const double vertical =
              (previous[index - pitch] - 2.0 * center + previous[index + pitch]) / dx2;
          const double horizontal =
              (previous[index - 1] - 2.0 * center + previous[index + 1]) / dy2;
          next[index] = center + alpha * dt * (vertical + horizontal);
        }
      }
      previous.swap(next);
    }
    for (std::size_t index = 0; index < element_count; ++index) {
      const double expected = previous[index];
      const double actual = output[index];
      const bool halo = index / pitch == 0 || index / pitch == pitch - 1 ||
                        index % pitch == 0 || index % pitch == pitch - 1;
      if (!std::isfinite(actual) || !std::isfinite(expected))
        return false;
      if (halo ? actual != expected
               : std::abs(actual - expected) > 1e-4 * std::max(1.0, std::abs(expected)))
        return false;
    }
    return true;
  }

#ifndef HEAT_DIFFUSION_NAME
#define HEAT_DIFFUSION_NAME "heat_diffusion_async"
#endif
  const char *name() const override { return HEAT_DIFFUSION_NAME; }

  ~HeatDiffusionAsyncCuda() override {
    // Destruction must not throw while cleaning up a failed initialization/run.
    free_device(false);
    delete[] initial;
    delete[] output;
  }
};

Kernel *create_kernel() { return new HeatDiffusionAsyncCuda(); }
