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

// Fixed-step, single-precision heat diffusion inspired by the ENCCS mini-app.
// CPU grids include a fixed one-cell halo; one parallel region spans all steps.
class HeatDiffusionFloatCPU : public Kernel {
private:
  std::size_t size = 0;
  std::size_t steps = 1000;
  std::size_t pitch = 0;
  std::size_t element_count = 0;
  int threads = 0;
  float *initial = nullptr;
  float *output = nullptr;
  float *field_a = nullptr;
  float *field_b = nullptr;

  static float elapsed_ms(const std::chrono::high_resolution_clock::time_point &start,
                          const std::chrono::high_resolution_clock::time_point &end) {
    return std::chrono::duration<float, std::milli>(end - start).count();
  }

  void free_buffers() {
    delete[] field_a;
    delete[] field_b;
    field_a = nullptr;
    field_b = nullptr;
    output = nullptr;
  }

  float *evolve() {
    const std::size_t N = size;
    const std::size_t row_pitch = pitch;
    const float alpha = 0.5f;
    const float dx2 = 0.01f * 0.01f;
    const float dy2 = dx2;
    const float dt = dx2 * dy2 / (2.0f * alpha * (dx2 + dy2));
    const float alpha_dt = alpha * dt;
    const int workers = threads;
    float *a = field_a;
    float *b = field_b;
    const std::size_t step_count = steps;
    // Each worker has the same private pointer pair. The omp-for end barrier
    // completes every stencil step before any worker starts its next step.
#pragma omp parallel num_threads(workers) firstprivate(a, b)
    {
      for (std::size_t step = 0; step < step_count; ++step) {
#pragma omp for
        for (std::size_t row = 1; row <= N; ++row) {
#pragma omp simd
          for (std::size_t column = 1; column <= N; ++column) {
            const std::size_t index = row * row_pitch + column;
            const float center = a[index];
            b[index] = center + alpha_dt *
                ((a[index + row_pitch] - 2.0f * center + a[index - row_pitch]) / dx2 +
                 (a[index + 1] - 2.0f * center + a[index - 1]) / dy2);
          }
        }
        std::swap(a, b);
      }
    }
    return steps % 2 == 0 ? field_a : field_b;
  }

  void execute(BenchmarkResult *result) {
    using clock = std::chrono::high_resolution_clock;
    free_buffers();
    auto start = clock::now();
    field_a = new float[element_count];
    field_b = new float[element_count];
    auto end = clock::now();
    if (result) result->alloc_times.push_back(elapsed_ms(start, end));

    // Restore both fields including their fixed halos outside kernel timing.
    const int workers = threads;
#pragma omp parallel for num_threads(workers)
    for (std::size_t index = 0; index < element_count; ++index) {
      field_a[index] = initial[index];
      field_b[index] = initial[index];
    }
    start = clock::now();
    output = evolve();
    end = clock::now();
    if (result) {
      result->kernel_timings.push_back(elapsed_ms(start, end));
      result->kernel_HtoD.push_back(0.0f);
      result->kernel_DtoH.push_back(0.0f);
    }
  }

public:
  void initialize(const BenchmarkArgs &benchmark_args,
                  const KernelArgs &kernel_args) override {
    threads = benchmark_args.thread_count;
    if (benchmark_args.block_count != 1)
      throw std::invalid_argument("CPU heat_diffusion_float requires --blocks 1");
    if (threads <= 0)
      throw std::invalid_argument("CPU worker count must be positive");
    // Check the actual team outside measurement, including direct executable runs.
    omp_set_dynamic(0);
    const int requested_workers = threads;
    int actual_workers = 0;
#pragma omp parallel num_threads(requested_workers) shared(actual_workers)
    {
#pragma omp single
      actual_workers = omp_get_num_threads();
    }
    if (actual_workers != requested_workers)
      throw std::runtime_error("OpenMP created fewer CPU workers than requested; check runtime thread limits");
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

  const char *name() const override { return "heat_diffusion_float"; }

  ~HeatDiffusionFloatCPU() override {
    free_buffers();
    delete[] initial;
  }
};

Kernel *create_kernel() { return new HeatDiffusionFloatCPU(); }
