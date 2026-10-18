#include "kernel_interface.hpp"
#include "parse.hpp"

#include <omp.h>

#pragma omp requires dynamic_allocators

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

class TiledGemmGccOpenMP : public Kernel {
private:
  std::size_t size = 0;
  std::size_t element_count = 0;
  int threads = 0;
  int blocks = 0;
  int device = 0;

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
      omp_target_free(d_A, device);
    if (d_B)
      omp_target_free(d_B, device);
    if (d_C)
      omp_target_free(d_C, device);

    d_A = nullptr;
    d_B = nullptr;
    d_C = nullptr;
  }

  void multiply() {
    float *A = d_A;
    float *B = d_B;
    float *C = d_C;
    const std::size_t N = size;
    const int thread_count = threads;
    const int team_count = blocks;
    int ran_on_device = 0;
    int allocation_failed = 0;
#pragma omp target teams device(device) is_device_ptr(A, B, C)                                                 \
    num_teams(team_count) thread_limit(thread_count) map(from : ran_on_device) map(tofrom : allocation_failed) \
    shared(ran_on_device, allocation_failed)
    {
      // One low-latency allocation per team, shared by all its threads.
      // No fallback to default/global memory if the requested pool is exhausted.
      float *tile_storage = nullptr;
      omp_allocator_handle_t tile_allocator = omp_null_allocator;
#pragma omp parallel num_threads(thread_count) shared(tile_storage, tile_allocator)
      {
        if (omp_get_team_num() == 0 && omp_get_thread_num() == 0)
          ran_on_device = !omp_is_initial_device();
        if (!omp_is_initial_device()) {
#pragma omp single
          {
            omp_alloctrait_t traits[] = {
                {omp_atk_access, omp_atv_cgroup},
                {omp_atk_fallback, omp_atv_null_fb}};
            tile_allocator = omp_init_allocator(omp_low_lat_mem_space, 2, traits);
            if (tile_allocator != omp_null_allocator)
              tile_storage = static_cast<float *>(
                  /* 3: 16x16 tiles */
                  omp_alloc(3 * 256 * sizeof(float), tile_allocator));
            if (!tile_storage) {
#pragma omp atomic write
              allocation_failed = 1;
            }
          }
          // The single region's implicit barrier publishes the shared pointer.
          if (tile_storage) {
            float *tile_A = tile_storage;
            float *tile_B = tile_storage + 256;
            float *sums = tile_storage + 512;
            const int tid = omp_get_thread_num();
            const int worker_count = omp_get_num_threads();
            const std::size_t team_id = omp_get_team_num();
            const std::size_t team_stride = omp_get_num_teams();
            const std::size_t tiles_per_side = N / 16 + (N % 16 != 0); // ceil(N/16)
            const std::size_t tile_count = tiles_per_side * tiles_per_side;
            for (std::size_t tile = team_id; tile < tile_count; tile += team_stride) {
              const std::size_t row_base = (tile / tiles_per_side) * 16;
              const std::size_t column_base = (tile % tiles_per_side) * 16;
              // Eight contiguous 32-element groups per 16x16 tile. Use the
              // actual worker count so all elements are owned exactly once.
              for (int group = tid; group < 8; group += worker_count) {
#pragma omp simd
                for (int lane = 0; lane < 32; ++lane) {
                  const int element = group * 32 + lane;
                  sums[element] = 0.0f;
                }
              }

              for (std::size_t inner_tile = 0; inner_tile < tiles_per_side; ++inner_tile) {
                const std::size_t inner_base = inner_tile * 16;
                for (int group = tid; group < 8; group += worker_count) {
#pragma omp simd
                  for (int lane = 0; lane < 32; ++lane) {
                    const int element = group * 32 + lane;
                    const std::size_t local_row = element / 16;
                    const std::size_t local_column = element % 16;
                    const std::size_t row = row_base + local_row;
                    const std::size_t column = column_base + local_column;
                    const std::size_t a_column = inner_base + local_column;
                    const std::size_t b_row = inner_base + local_row;
                    tile_A[element] = row < N && a_column < N ? A[row * N + a_column] : 0.0f;
                    tile_B[element] = b_row < N && column < N ? B[b_row * N + column] : 0.0f;
                  }
                }
#pragma omp barrier
                // Neighboring SIMD iterations now own neighboring outputs.
                // Each output still has one owner; the k loop stays serial.
                for (int group = tid; group < 8; group += worker_count) {
#pragma omp simd
                  for (int lane = 0; lane < 32; ++lane) {
                    const int element = group * 32 + lane;
                    const int local_row = element / 16;
                    const int local_column = element % 16;
                    float sum = sums[element];
                    for (int k = 0; k < 16; ++k)
                      sum += tile_A[local_row * 16 + k] * tile_B[k * 16 + local_column];
                    sums[element] = sum;
                  }
                }
#pragma omp barrier
              }

              for (int group = tid; group < 8; group += worker_count) {
#pragma omp simd
                for (int lane = 0; lane < 32; ++lane) {
                  const int element = group * 32 + lane;
                  const std::size_t row = row_base + element / 16;
                  const std::size_t column = column_base + element % 16;
                  if (row < N && column < N)
                    C[row * N + column] = sums[element];
                }
              }
#pragma omp barrier
            }
          }
#pragma omp single
          {
            if (tile_storage)
              omp_free(tile_storage, tile_allocator);
            if (tile_allocator != omp_null_allocator)
              omp_destroy_allocator(tile_allocator);
          }
        }
      }
    }
    if (allocation_failed)
      throw std::runtime_error(
          "tiled_gemm_gcc requires 3 KiB of team-accessible low-latency memory; "
          "device allocator unavailable or exhausted; global-memory fallback disabled");
    if (!ran_on_device)
      throw std::runtime_error("tiled_gemm_gcc requires OpenMP device offload; host fallback rejected");
  }

public:
  void initialize(const BenchmarkArgs &benchmark_args,
                  const KernelArgs &kernel_args) override {
    // GCC NVPTX maps each OpenMP parallel worker to one 32-lane warp.
    // Keep the requested physical thread count in runner metadata; only the
    // OpenMP launch uses the converted worker count.
    if (benchmark_args.thread_count < 32 || benchmark_args.thread_count % 32 != 0)
      throw std::invalid_argument(
          "tiled_gemm_gcc requires --threads to be a positive multiple of 32");
    threads = benchmark_args.thread_count / 32;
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

    device = omp_get_default_device();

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

    d_A = static_cast<float *>(omp_target_alloc(bytes, device));
    d_B = static_cast<float *>(omp_target_alloc(bytes, device));
    d_C = static_cast<float *>(omp_target_alloc(bytes, device));
    if (!d_A || !d_B || !d_C)
      throw std::bad_alloc();

    if (omp_target_memcpy(d_A, h_A, bytes, 0, 0, device,
                          omp_get_initial_device()) != 0)
      throw std::runtime_error("OpenMP host-to-device copy for A failed");
    if (omp_target_memcpy(d_B, h_B, bytes, 0, 0, device,
                          omp_get_initial_device()) != 0)
      throw std::runtime_error("OpenMP host-to-device copy for B failed");

    multiply();

    free_device();
  }

  void run_sample(BenchmarkResult &result) override {
    using clock = std::chrono::high_resolution_clock;
    const std::size_t bytes = element_count * sizeof(float);

    auto start = clock::now();
    d_A = static_cast<float *>(omp_target_alloc(bytes, device));
    d_B = static_cast<float *>(omp_target_alloc(bytes, device));
    d_C = static_cast<float *>(omp_target_alloc(bytes, device));
    if (!d_A || !d_B || !d_C)
      throw std::bad_alloc();
    auto end = clock::now();
    result.alloc_times.push_back(elapsed_ms(start, end));

    start = clock::now();
    if (omp_target_memcpy(d_A, h_A, bytes, 0, 0, device,
                          omp_get_initial_device()) != 0)
      throw std::runtime_error("OpenMP host-to-device copy for A failed");
    if (omp_target_memcpy(d_B, h_B, bytes, 0, 0, device,
                          omp_get_initial_device()) != 0)
      throw std::runtime_error("OpenMP host-to-device copy for B failed");
    end = clock::now();
    result.kernel_HtoD.push_back(elapsed_ms(start, end));

    start = clock::now();
    multiply();
    end = clock::now();
    result.kernel_timings.push_back(elapsed_ms(start, end));

    start = clock::now();
    if (omp_target_memcpy(h_C, d_C, bytes, 0, 0,
                          omp_get_initial_device(), device) != 0)
      throw std::runtime_error("OpenMP device-to-host copy for C failed");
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

  const char *name() const override { return "tiled_gemm_gcc"; }

  ~TiledGemmGccOpenMP() override {
    free_device();
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
  }
};

Kernel *create_kernel() { return new TiledGemmGccOpenMP(); }
