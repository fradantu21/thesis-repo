#include "backend.hpp"

#include "benchmark.hpp"
#include "build_info.hpp"
#include "cli.hpp"
#include "exit_codes.hpp"
#include "kernel_interface.hpp"

#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>

int run_benchmark(int argc, char **argv, const BackendHooks &backend) {
  ParsedArgs args;
  try {
    args = parse_arguments(argc, argv);
  } catch (const std::exception &error) {
    std::cerr << "Argument error: " << error.what() << "\n";
    return to_int(ExitCode::InvalidArgument);
  }

  if (args.help) {
    print_help(argv[0]);
    return to_int(ExitCode::Success);
  }
  if (args.describe) {
    print_build_description();
    return to_int(ExitCode::Success);
  }

  try {
    if (backend.verify_device)
      backend.verify_device();
    std::unique_ptr<Kernel> kernel(create_kernel());
    kernel->initialize(args.benchmark, args.kernel);

    for (int i = 0; i < args.benchmark.warmups; ++i)
      kernel->run_warmup();
    backend.synchronize();

    BenchmarkResult result(args.benchmark);
    result.benchmark = kernel->name();
    result.backend = BENCH_BACKEND;
    result.alloc_times.reserve(args.benchmark.samples);
    result.enqueue_times.reserve(args.benchmark.samples);
    result.kernel_HtoD.reserve(args.benchmark.samples);
    result.kernel_timings.reserve(args.benchmark.samples);
    result.kernel_DtoH.reserve(args.benchmark.samples);

    for (int i = 0; i < args.benchmark.samples; ++i)
      kernel->run_sample(result);

    result.correct = kernel->validate();
    print_result(result);
    if (!result.correct)
      std::cerr << "Validation failed for " << kernel->name() << "\n";
    return result.correct ? to_int(ExitCode::Success)
                          : to_int(ExitCode::IncorrectResult);
  } catch (const std::invalid_argument &error) {
    std::cerr << "Argument error: " << error.what() << "\n";
    return to_int(ExitCode::InvalidArgument);
  } catch (const std::bad_alloc &error) {
    std::cerr << "Allocation error: " << error.what() << "\n";
    return to_int(ExitCode::AllocationError);
  } catch (const std::exception &error) {
    std::cerr << "Runtime error: " << error.what() << "\n";
    return to_int(ExitCode::RuntimeError);
  }
}
