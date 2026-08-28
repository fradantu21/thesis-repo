#include "backend.hpp"

namespace {
void synchronize_openmp() {
  // Target regions used by the kernels are synchronous at their boundaries.
}
} // namespace

int main(int argc, char **argv) {
  const BackendHooks backend{nullptr, synchronize_openmp};
  return run_benchmark(argc, argv, backend);
}
