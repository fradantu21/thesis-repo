#include "backend.hpp"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace {
void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
}

void verify_cuda_device() {
  int count = 0;
  check_cuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
  if (count <= 0)
    throw std::runtime_error("No CUDA device is available");
  check_cuda(cudaSetDevice(0), "cudaSetDevice");
}

void synchronize_cuda() {
  check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}
} // namespace

int main(int argc, char **argv) {
  const BackendHooks backend{verify_cuda_device, synchronize_cuda};
  return run_benchmark(argc, argv, backend);
}
