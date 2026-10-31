#include "kernel_interface.hpp"
#include "parse.hpp"
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
// A host function owns the target region, avoiding a target region lexically
// nested in a task's captured environment when the compiler outlines both.
void launch_heat_step(float *previous, float *next, std::size_t N,
                      std::size_t row_pitch, float dx2, float dy2,
                      float alpha_dt, int target_device, int team_count,
                      int thread_count) {
#pragma omp target teams distribute parallel for collapse(2) device(target_device) \
    is_device_ptr(previous, next) num_teams(team_count) thread_limit(thread_count)
  for (std::size_t row = 1; row <= N; ++row) {
    for (std::size_t column = 1; column <= N; ++column) {
      const std::size_t index = row * row_pitch + column;
      const float center = previous[index];
      next[index] = center + alpha_dt *
          ((previous[index + row_pitch] - 2.0f * center + previous[index - row_pitch]) / dx2 +
           (previous[index + 1] - 2.0f * center + previous[index - 1]) / dy2);
    }
  }
}
} // namespace

// Fixed-step, single-precision heat diffusion inspired by the ENCCS mini-app.
// The grids include a fixed one-cell halo. No image generation is included.
class HeatDiffusionTaskOpenMP : public Kernel {
private:
  std::size_t size = 0;
  std::size_t steps = 1000;
  std::size_t pitch = 0;
  std::size_t element_count = 0;
  int threads = 0;
  int blocks = 0;
  int device = 0;
  int host_threads = 0;
  float *initial = nullptr;
  float *output = nullptr;
  float *d_a = nullptr;
  float *d_b = nullptr;

  static float elapsed_ms(const std::chrono::high_resolution_clock::time_point &start,
                          const std::chrono::high_resolution_clock::time_point &end) {
    return std::chrono::duration<float, std::milli>(end - start).count();
  }

  void free_device() {
    if (d_a) omp_target_free(d_a, device);
    if (d_b) omp_target_free(d_b, device);
    d_a = nullptr;
    d_b = nullptr;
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
    const int thread_count = threads;
    const int team_count = blocks;
    const int target_device = device;
    int dependency_token = 0;
    (void)dependency_token;
    const int host_workers = host_threads;
    // One producer creates sibling host tasks; dependencies serialize GPU steps.
#pragma omp parallel num_threads(host_workers) shared(dependency_token, enqueue_ms, previous, next)
    {
#pragma omp single nowait
      {
        const auto enqueue_start = clock::now();
        for (std::size_t step = 0; step < steps; ++step) {
#pragma omp task depend(inout: dependency_token) \
    firstprivate(previous, next, N, row_pitch, dx2, dy2, alpha_dt, target_device, team_count, thread_count)
          {
            // Keep the target synchronous: this host task completes only after
            // its GPU step, so the next dependent host task cannot start early.
            launch_heat_step(previous, next, N, row_pitch, dx2, dy2,
                             alpha_dt, target_device, team_count, thread_count);
          }
          // The host task has already captured its own pointer pair.
          std::swap(previous, next);
        }
        enqueue_ms = elapsed_ms(enqueue_start, clock::now());
#pragma omp taskwait
      }
    }
    return previous;
  }

  void execute(BenchmarkResult *result) {
    using clock = std::chrono::high_resolution_clock;
    const std::size_t bytes = element_count * sizeof(float);
    auto start = clock::now();
    d_a = static_cast<float *>(omp_target_alloc(bytes, device));
    d_b = static_cast<float *>(omp_target_alloc(bytes, device));
    if (!d_a || !d_b) throw std::bad_alloc();
    auto end = clock::now();
    if (result) result->alloc_times.push_back(elapsed_ms(start, end));
    start = clock::now();
    const int host = omp_get_initial_device();
    if (omp_target_memcpy(d_a, initial, bytes, 0, 0, device, host) != 0)
      throw std::runtime_error("heat_diffusion_task initial-to-a copy failed");
    if (omp_target_memcpy(d_b, initial, bytes, 0, 0, device, host) != 0)
      throw std::runtime_error("heat_diffusion_task initial-to-b copy failed");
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
    if (omp_target_memcpy(output, final_field, bytes, 0, 0, host, device) != 0)
      throw std::runtime_error("heat_diffusion_task final-field copy failed");
    end = clock::now();
    if (result) result->kernel_DtoH.push_back(elapsed_ms(start, end));
    free_device();
  }

public:
  void initialize(const BenchmarkArgs &benchmark_args,
                  const KernelArgs &kernel_args) override {
    device = omp_get_default_device();
    if (device < 0 || device >= omp_get_num_devices())
      throw std::runtime_error("heat_diffusion_task requires an OpenMP target device");
    int on_device = 0;
#pragma omp target device(device) map(from: on_device)
    { on_device = !omp_is_initial_device(); }
    if (!on_device)
      throw std::runtime_error("heat_diffusion_task rejects OpenMP host fallback");
    threads = benchmark_args.thread_count;
    blocks = benchmark_args.block_count;
    const auto host_threads_arg = kernel_args.values.find("host_threads");
    if (host_threads_arg == kernel_args.values.end())
      throw std::invalid_argument("Missing --host_threads (CPU task workers)");
    const auto host_workers = parse_positive_size(host_threads_arg->second, "--host_threads");
    if (host_workers > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::invalid_argument("--host_threads is too large");
    host_threads = static_cast<int>(host_workers);
    omp_set_dynamic(0);
    int actual_host_workers = 0;
#pragma omp parallel num_threads(host_threads) shared(actual_host_workers)
    {
#pragma omp single
      actual_host_workers = omp_get_num_threads();
    }
    if (actual_host_workers != host_threads)
      throw std::runtime_error("heat_diffusion_task could not create the requested CPU task workers");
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

  const char *name() const override { return "heat_diffusion_task"; }

  ~HeatDiffusionTaskOpenMP() override {
    free_device();
    delete[] initial;
    delete[] output;
  }
};

Kernel *create_kernel() { return new HeatDiffusionTaskOpenMP(); }
