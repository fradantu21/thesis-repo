#include "backend.hpp"

#include <omp.h>

#include <stdexcept>

namespace {
void verify_openmp_device() {
  if (!BENCH_REQUIRE_GPU)
    return;
  if (omp_get_num_devices() <= 0)
    throw std::runtime_error("No OpenMP target device is available");

  int ran_on_initial_device = 1;
#pragma omp target map(from: ran_on_initial_device)
  ran_on_initial_device = omp_is_initial_device();

  if (ran_on_initial_device)
    throw std::runtime_error("OpenMP target region fell back to the host");
}

void synchronize_openmp() {
  // Target regions used by the kernels are synchronous at their boundaries.
}
} // namespace

int main(int argc, char **argv) {
  const BackendHooks backend{verify_openmp_device, synchronize_openmp};
  return run_benchmark(argc, argv, backend);
}
