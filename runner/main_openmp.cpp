#include "backend.hpp"

#include <omp.h>

#include <stdexcept>

namespace {
void verify_openmp_device() {
  if (!BENCH_REQUIRE_GPU)
    return;

  const int device_count = omp_get_num_devices();
  if (device_count <= 0)
    throw std::runtime_error("No OpenMP target device is available");

  const int device = omp_get_default_device();
  if (device < 0 || device >= device_count)
    throw std::runtime_error("OpenMP default target device is invalid");
}

void synchronize_openmp() {
  // Target regions used by the kernels are synchronous at their boundaries.
}
} // namespace

int main(int argc, char **argv) {
  const BackendHooks backend{verify_openmp_device, synchronize_openmp};
  return run_benchmark(argc, argv, backend);
}
