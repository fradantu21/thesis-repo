#include "benchmark.hpp"
#include "cli.hpp"
#include "exit_codes.hpp"
#include "kernel_interface.hpp"

#include <cuda_runtime.h>
#include <exception>
#include <memory>

int main(int argc, char **argv) {
  ParsedArgs args;
  // when it goes out of scope the data gets cleaned up
  std::unique_ptr<Kernel> kernel(create_kernel());

  try {
    args = parse_arguments(argc, argv);
  } catch (const std::exception &) {
    return to_int(ExitCode::InvalidArgument);
  }

  kernel->initialize(args.benchmark, args.kernel);

  // Warm-up
  for (int i = 0; i < args.benchmark.warmups; ++i)
    kernel->run_warmup();

  cudaDeviceSynchronize();

  BenchmarkResult result(args.benchmark);

  result.benchmark = kernel->name();
  result.backend = "cuda";

  result.alloc_times.reserve(args.benchmark.samples);
  result.kernel_HtoD.reserve(args.benchmark.samples);
  result.kernel_timings.reserve(args.benchmark.samples);
  result.kernel_DtoH.reserve(args.benchmark.samples);
  // result.total_times.reserve(args.benchmark.samples);

  // Measurements
  for (int i = 0; i < args.benchmark.samples; ++i)
    kernel->run_sample(result);

  result.correct = kernel->validate();

  print_result(result);

  if (!result.correct)
    return to_int(ExitCode::IncorrectResult);

  return to_int(ExitCode::Success);
}
